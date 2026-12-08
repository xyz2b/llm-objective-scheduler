"""平台适配契约。时间以秒计，配置和回执可直接往返 JSON。"""
from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime
from math import isfinite
from pathlib import Path
import re
from types import UnionType
from typing import Protocol, Self, TYPE_CHECKING, get_args, get_origin, runtime_checkable

if TYPE_CHECKING:
    from .topology import DeployedTopology

SCOPES = ("epp_routing_only", "epp_full", "engine_and_epp", "full_topology")
ROUTING_DIFF = {"current_epp." + k for k in ("w_prefix", "w_queue", "w_kv", "w_running", "match_length_weight")}
ADMISSION_DIFF = {"current_epp." + k for k in ("max_concurrency", "shed_enabled", "shed_rules")}
ACTIONS = ("observing_only", "skip_dirty_data", "infeasible_in_scope", "keep_current", "recommend_change")


def choice(key: str, value: str, options: tuple[str, ...]) -> None:
    if value not in options:
        raise ValueError(f"{key} 须为 {', '.join(options)}，收到 {value!r}")


def minimum(key: str, value: int | float, lower: int | float) -> None:
    if value < lower:
        raise ValueError(f"{key} 须大于等于 {lower}")


def _matches(value, annotation) -> bool:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is UnionType:
        return any(_matches(value, item) for item in args)
    if origin is tuple:
        return isinstance(value, tuple) and all(_matches(v, args[0]) for v in value)
    if origin is dict:
        return isinstance(value, dict) and all(
            _matches(k, args[0]) and _matches(v, args[1]) for k, v in value.items())
    if annotation is float:
        return type(value) in (float, int) and isfinite(value)
    if annotation is int:
        return type(value) is int
    return isinstance(value, annotation)


class ValueObject:
    """字段类型在构造和反序列化时接受相同校验。"""

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if not _matches(v, f.type):
                raise ValueError(f"{f.name} 类型或数值无效，期望 {f.type}")
            if isinstance(v, str) and f.name != "req_class" and not v.strip():
                raise ValueError(f"{f.name} 不能为空")
        if hasattr(self, "mutable_scope"):
            choice("mutable_scope", self.mutable_scope, SCOPES)
        for key in ("timestamp", "created_at", "applied_at"):
            if hasattr(self, key):
                try:
                    datetime.fromisoformat(getattr(self, key))
                except ValueError as exc:
                    raise ValueError(f"{key} 需要 ISO 8601 时间") from exc

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        if not isinstance(data, dict):
            raise ValueError(f"{cls.__name__} 需要 JSON 对象")
        values = dict(data)
        for f in fields(cls):
            v = values.get(f.name)
            if v is None:
                continue
            types = get_args(f.type) if get_origin(f.type) is UnionType else (f.type,)
            for t in types:
                if get_origin(t) is tuple and isinstance(v, (tuple, list)):
                    inner = get_args(t)[0]
                    if issubclass(inner, ValueObject):
                        v = [inner.from_dict(item) for item in v]
                    values[f.name] = tuple(v)
                elif isinstance(t, type) and issubclass(t, ValueObject) and isinstance(v, dict):
                    values[f.name] = t.from_dict(v)
        try:
            return cls(**values)
        except TypeError as exc:
            raise ValueError(f"{cls.__name__} 字段无效：{exc}") from exc


@dataclass(frozen=True)
class EngineParams(ValueObject):
    """已部署或拟下发的引擎参数。"""
    max_num_batched_tokens: int
    max_num_seqs: int
    policy: str = "fcfs"
    kv_cache_dtype: str = "auto"

    def __post_init__(self) -> None:
        super().__post_init__()
        minimum("max_num_seqs", self.max_num_seqs, 1)
        minimum("max_num_batched_tokens", self.max_num_batched_tokens, self.max_num_seqs)
        choice("policy", self.policy, ("fcfs", "priority"))


def _demand(record) -> None:
    for key in ("input_tokens", "output_tokens"):
        value = getattr(record, key)
        if value is not None:
            minimum(key, value, 1)
    minimum("prefix_tokens", record.prefix_tokens, 0)
    if record.input_tokens is not None and record.prefix_tokens > record.input_tokens:
        raise ValueError("prefix_tokens 超过 input_tokens")
    if any(not h for h in record.block_hashes):
        raise ValueError("block_hashes 不能包含空哈希")


@dataclass(frozen=True)
class RawRequestRecord(ValueObject):
    """网关请求；失败记录允许缺失 token 用量和首 token 时间。"""
    req_id: str
    arrival_s: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    first_token_s: float | None = None
    end_s: float | None = None
    http_status: int | None = None
    req_class: str = ""
    error: str | None = None
    prefix_tokens: int = 0
    block_hashes: tuple[str, ...] = ()
    tenant_id: str = "default"
    priority: int = 0
    slo_ttft_ms: float | None = None
    slo_e2e_ms: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _demand(self)
        minimum("arrival_s", self.arrival_s, 0)
        previous = self.arrival_s
        for key in ("first_token_s", "end_s"):
            value = getattr(self, key)
            if value is not None:
                minimum(key, value, previous)
                previous = value
        if self.http_status is not None and not 100 <= self.http_status <= 599:
            raise ValueError("http_status 须在 100 到 599 之间")
        for key in ("slo_ttft_ms", "slo_e2e_ms"):
            if getattr(self, key) is not None and getattr(self, key) <= 0:
                raise ValueError(f"{key} 须为正数")


@dataclass(frozen=True)
class RequestMetadata(ValueObject):
    """按请求 ID 提供的原始需求画像。"""
    req_id: str
    input_tokens: int
    output_tokens: int
    req_class: str = ""
    prefix_tokens: int = 0
    block_hashes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        _demand(self)


@dataclass(frozen=True)
class GpuSample(ValueObject):
    """单张 GPU 在一个时刻的温度、SM 时钟与利用率。"""
    timestamp_s: float
    gpu_index: int
    temp_c: float
    sm_mhz: float
    util_pct: float
    throttle_mask: int | None = None

    def to_dict(self):
        data = super().to_dict()
        if self.throttle_mask is None:
            del data["throttle_mask"]
        return data

    def __post_init__(self) -> None:
        super().__post_init__()
        for key in ("timestamp_s", "gpu_index", "temp_c", "sm_mhz", "util_pct"):
            minimum(key, getattr(self, key), 0)
        if self.throttle_mask is not None:
            minimum("throttle_mask", self.throttle_mask, 0)
        if self.util_pct > 100:
            raise ValueError("util_pct 超过 100")


@dataclass(frozen=True)
class ApplyPlan(ValueObject):
    """待审批的具体配置内容与逐字段变更。"""
    plan_id: str
    topology_id: str
    mutable_scope: str
    risk_tier: str
    created_at: str
    target_engine: EngineParams | None = None
    rendered_epp_yaml: str | None = None
    rendered_endpoints_yaml: str | None = None
    launch_plan: dict | None = None
    diff: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mutable_scope in SCOPES[:2] and (self.launch_plan is not None or self.target_engine is not None):
            raise ValueError("mutable_scope 网关权限不能包含 launch_plan 或 target_engine")
        if self.mutable_scope != "full_topology" and self.rendered_endpoints_yaml is not None:
            raise ValueError("rendered_endpoints_yaml 需要 full_topology 权限")
        for key in self.diff:
            if not isinstance(key, str):
                raise ValueError("diff 的键须为字段名")
            if self.mutable_scope == "epp_routing_only" and key not in ROUTING_DIFF:
                raise ValueError(f"mutable_scope 仅路由权限不能变更 {key}")
            if self.mutable_scope == "epp_full" and key not in ROUTING_DIFF | ADMISSION_DIFF:
                raise ValueError(f"mutable_scope 网关权限不能变更 {key}")
            if self.mutable_scope == "engine_and_epp" and key not in ROUTING_DIFF | ADMISSION_DIFF and not (
                    key.startswith("current_engine.") or key == "current_epp.propagate_priority"):
                raise ValueError(f"mutable_scope 固定拓扑权限不能变更 {key}")
        if self.rendered_epp_yaml is None and self.launch_plan is None:
            raise ValueError("rendered_epp_yaml 或 launch_plan 至少需要一项")


@dataclass(frozen=True)
class ApplyReceipt(ValueObject):
    """导出或回滚后可校验的版本回执。"""
    revision_id: str
    plan_id: str
    mutable_scope: str
    target_dir: str
    files_sha256: dict[str, str]
    applied_at: str
    rollback_from: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(not re.fullmatch("[a-f0-9]{64}", v) for v in self.files_sha256.values()):
            raise ValueError("files_sha256 含无效 SHA-256")


@dataclass(frozen=True)
class AdvisoryNotice(ValueObject):
    """发给运维的每日建议摘要。"""
    advisory_id: str
    date: str
    topology_id: str
    action: str
    risk_tier: str
    summary: str
    markdown_path: str
    json_path: str

    def __post_init__(self) -> None:
        super().__post_init__()
        choice("action", self.action, ACTIONS)
        try:
            date.fromisoformat(self.date)
        except ValueError as exc:
            raise ValueError("date 须为 ISO 日期") from exc


@dataclass(frozen=True)
class SwitchAuditEvent(ValueObject):
    """实时切换前后状态、版本与触发指标。"""
    event_id: str
    timestamp: str
    topology_id: str
    event_type: str
    from_state: str
    to_state: str
    from_revision: str
    to_revision: str
    reason: str
    window_metrics: dict[str, float]


@dataclass(frozen=True)
class ScaleOutSignal(ValueObject):
    """物理能力不足时给容量平台的扩容信号。"""
    topology_id: str
    bottleneck: str
    deficit_pct: float
    current_gpu_count: int
    suggested_delta_gpus: int
    reason: str
    timestamp: str

    def __post_init__(self) -> None:
        super().__post_init__()
        minimum("deficit_pct", self.deficit_pct, 0)
        minimum("current_gpu_count", self.current_gpu_count, 1)
        minimum("suggested_delta_gpus", self.suggested_delta_gpus, 1)


@runtime_checkable
class TopologyProvider(Protocol):
    """读取平台当前已部署资源与放权边界。"""
    def snapshot(self) -> "DeployedTopology": ...


@runtime_checkable
class TraceSource(Protocol):
    """按天读取请求及可选的补充观测。"""
    def read_requests(self) -> list[RawRequestRecord]: ...
    def read_request_metadata(self) -> dict[str, RequestMetadata] | None: ...
    def read_iterations(self) -> list[dict] | None: ...
    def read_gpu_samples(self) -> list[GpuSample] | None: ...


class BaseTraceSource:
    """只须实现请求读取，即可接入归档。"""
    def read_requests(self) -> list[RawRequestRecord]:
        raise NotImplementedError("需要实现 read_requests")

    def read_request_metadata(self) -> dict[str, RequestMetadata] | None:
        return None

    def read_iterations(self) -> list[dict] | None:
        return None

    def read_gpu_samples(self) -> list[GpuSample] | None:
        return None


@runtime_checkable
class ApplyAdapter(Protocol):
    """消费已批准的配置包并按版本回滚。"""
    def apply(self, plan: ApplyPlan, *, target_dir: Path | None = None) -> ApplyReceipt: ...
    def rollback(self, previous: ApplyReceipt) -> ApplyReceipt: ...


@runtime_checkable
class NotificationSink(Protocol):
    """向外部运维系统交付建议与切换审计。"""
    def notify_advisory(self, notice: AdvisoryNotice) -> None: ...
    def notify_switch(self, event: SwitchAuditEvent) -> None: ...


@runtime_checkable
class ScalerSignalSink(Protocol):
    """向外部扩缩容系统发送容量缺口。"""
    def emit(self, signal: ScaleOutSignal) -> None: ...
