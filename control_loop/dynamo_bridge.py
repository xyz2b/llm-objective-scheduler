"""将持续的同卡容量缺口交给 Planner，接受已完成的资源分配。"""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import ceil, isfinite
from pathlib import Path

from .applier import locked
from .hot_reload import _append
from .interfaces import ScaleOutSignal, ScalerSignalSink, ValueObject
from .regime import WindowStats
from .topology import DeployedTopology


@dataclass(frozen=True)
class PlannerAllocationEvent(ValueObject):
    """Planner 已完成的同机型、单卡副本资源分配。"""
    event_id: str
    timestamp: str
    topology_id: str
    gpu_count: int
    deployment_mode: str
    prefill_replicas: int | None
    decode_replicas: int | None
    reason: str

    def __post_init__(self):
        super().__post_init__()
        if datetime.fromisoformat(self.timestamp).tzinfo is None:
            raise ValueError("Planner 事件时间须带时区")
        if self.gpu_count < 1 or self.deployment_mode not in ("cluster_aggregated", "cluster_disaggregated"):
            raise ValueError("卡数或集群部署模式无效")
        p, d = self.prefill_replicas, self.decode_replicas
        if self.deployment_mode == "cluster_aggregated":
            if p is not None or d is not None:
                raise ValueError("聚合部署不应指定 P/D 副本")
        elif p is None or d is None or min(p, d) < 1 or p + d != self.gpu_count:
            raise ValueError("P/D 副本数须为正且总和等于卡数")


class JsonlScalerSignalSink:
    """将定量扩容信号按到达顺序刷入本地 JSONL。"""
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def emit(self, signal: ScaleOutSignal) -> None:
        with locked(self.directory):
            _append(self.directory / "scale_signals.jsonl", signal.to_dict())


class DynamoBridge:
    """单部署容量控制器。窗口与 Planner 时间使用同一时钟。"""
    def __init__(self, sink: ScalerSignalSink, *, confirm_windows: int = 2, cooldown_s: float = 60.,
                 max_tolerable_shed_rate: float = .4, ttft_slo_ms: float = 1000., tbt_slo_ms: float = 180.):
        if type(confirm_windows) is not int or confirm_windows < 1 or not 0 <= max_tolerable_shed_rate < 1:
            raise ValueError("确认数或抛弃门槛无效")
        if (not all(isfinite(v) for v in (cooldown_s, ttft_slo_ms, tbt_slo_ms))
                or cooldown_s < 0 or min(ttft_slo_ms, tbt_slo_ms) <= 0):
            raise ValueError("冷却或 SLO 无效")
        self.sink, self.confirm_windows, self.cooldown_s = sink, confirm_windows, cooldown_s
        self.max_tolerable_shed_rate = max_tolerable_shed_rate
        self.ttft_slo_ms, self.tbt_slo_ms = ttft_slo_ms, tbt_slo_ms
        self.count = 0
        self.last_window = self.last_signal = float("-inf")
        self.topology_id = None
        self.allocation: PlannerAllocationEvent | None = None

    def evaluate_capacity(self, stats: WindowStats, current_topology: DeployedTopology, *,
                          protected: bool, low_priority_shed_rate: float | None,
                          kv_usage: float | None = None, advisory: dict | None = None,
                          max_gpu_count: int | None = None) -> ScaleOutSignal | None:
        """延迟取高优类窗口，抛弃率由低优类单独计数。缺口按最紧约束线性估算。"""
        top = current_topology.flat()
        if max_gpu_count is not None and (type(max_gpu_count) is not int or max_gpu_count < top.gpu_count):
            raise ValueError("可分配卡数上限低于现役规模")
        if self.topology_id not in (None, top.topology_id):
            raise ValueError("容量快环不能混用拓扑")
        if self.allocation and (top.gpu_count, top.deployment_mode, top.prefill_replicas, top.decode_replicas) != (
                self.allocation.gpu_count, self.allocation.deployment_mode,
                self.allocation.prefill_replicas, self.allocation.decode_replicas):
            raise ValueError("容量窗口引用旧拓扑")
        now = stats.window_end_s
        if now <= self.last_window:
            return None
        for rate in (kv_usage, low_priority_shed_rate):
            if rate is not None and not 0 <= rate <= 1:
                raise ValueError("利用率或抛弃率须在 [0,1] 内")
        self.topology_id = top.topology_id
        deficits = []
        for kind, value, limit in (("prefill", stats.observed_ttft_p99_ms, self.ttft_slo_ms),
                                   ("decode", stats.observed_tbt_p99_ms, self.tbt_slo_ms)):
            if value is not None and value > limit:
                deficits.append((value / limit - 1, kind, f"{kind} 延迟 {value:.2f} > {limit:g} ms"))
        if low_priority_shed_rate is not None and low_priority_shed_rate > self.max_tolerable_shed_rate:
            # 全部抛弃时无法除以零，只请求一次翻倍探测。
            admitted = 1 - low_priority_shed_rate
            gap = (1 - self.max_tolerable_shed_rate) / admitted - 1 if admitted else 1.
            kind = "kv" if kv_usage is not None and kv_usage >= .9 else "concurrency"
            deficits.append((gap, kind, f"低优抛弃 {low_priority_shed_rate:.2%}，容忍 {self.max_tolerable_shed_rate:.2%}"))
        hint = (advisory is not None and advisory.get("action") == "infeasible_in_scope"
                and advisory.get("next_scope") == "scale_out_hint" and advisory.get("topology_id") == top.topology_id)
        if hint:
            diagnosis = advisory.get("diagnosis", {})
            checks = diagnosis.get("extrema", [])
            if all(c["passed"] for c in checks) and diagnosis.get("closest"):
                checks = diagnosis["closest"][0]["constraints"]
            for check in checks:
                value, limit = check.get("value"), check.get("limit")
                if value is None or limit is None or check["passed"]:
                    continue
                if check["op"].startswith("<"):
                    gap = value / limit - 1 if limit > 0 else 1.
                else:
                    gap = limit / value - 1 if value > 0 else 1.
                metric = check["metric"]
                kind = "concurrency"
                if "ttft" in metric or "prefill" in metric:
                    kind = "prefill"
                elif any(k in metric for k in ("tbt", "itl", "tpot", "decode")):
                    kind = "decode"
                elif "kv" in metric:
                    kind = "kv"
                if gap > 0:
                    deficits.append((gap, kind, f"离线容量诊断 {metric}={value:g}，门槛 {limit:g}"))
        consecutive = self.count + 1 if deficits and (protected or hint) else 0
        signal = None
        if consecutive >= self.confirm_windows and now - self.last_signal >= self.cooldown_s and max_gpu_count != top.gpu_count:
            gap, kind, reason = max(deficits)
            delta = max(1, ceil(top.gpu_count * gap))
            if max_gpu_count is not None:
                delta = min(delta, max_gpu_count - top.gpu_count)
            signal = ScaleOutSignal(top.topology_id, kind, 100 * gap, top.gpu_count,
                                    delta, reason,
                                    datetime.fromtimestamp(now, timezone.utc).isoformat())
            self.sink.emit(signal)
            self.last_signal, consecutive = now, 0
        self.last_window, self.count = now, consecutive
        return signal

    def on_planner_allocation(self, event: PlannerAllocationEvent, current_topology: DeployedTopology) -> DeployedTopology:
        top = current_topology.flat()
        if event.topology_id != top.topology_id or self.topology_id not in (None, top.topology_id):
            raise ValueError("Planner 拓扑 ID 不匹配")
        if not top.deployment_mode.startswith("cluster_"):
            raise ValueError("分配事件只描述独立集群副本")
        stamp = datetime.fromisoformat(event.timestamp).timestamp()
        duplicate = event == self.allocation
        if self.allocation and not duplicate and (event.event_id == self.allocation.event_id
                or stamp <= datetime.fromisoformat(self.allocation.timestamp).timestamp()):
            raise ValueError("拒绝冲突或过期的 Planner 事件")
        new = replace(top, gpu_count=event.gpu_count, replicas=event.gpu_count, deployment_mode=event.deployment_mode,
                      prefill_replicas=event.prefill_replicas, decode_replicas=event.decode_replicas,
                      epp_template=None, endpoint_template=())
        if not duplicate:
            self.allocation, self.topology_id = event, top.topology_id
            self.last_signal = self.last_window = max(self.last_window, stamp)
            self.count = 0
        return new
