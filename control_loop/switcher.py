"""以窗口结束时刻驱动确认、发布、验收及回滚。"""
from dataclasses import dataclass
from datetime import datetime, timezone

from .interfaces import ApplyAdapter, ApplyPlan, ApplyReceipt, NotificationSink, SwitchAuditEvent, ValueObject
from .regime import RegimeDetector, WindowStats


@dataclass(frozen=True)
class SwitcherPolicy(ValueObject):
    """时间单位为秒，退化阈值以相对基线的百分比表示。"""
    confirm_windows: int = 2
    cooldown_s: float = 60.
    observe_windows: int = 2
    blacklist_ttl_s: float = 300.
    rollback_ttft_p99_ms: float | None = None
    rollback_tbt_p99_ms: float | None = None
    rollback_error_rate: float = .05
    rollback_degradation_pct: float = 20.
    min_observe_samples: int = 5

    def to_dict(self):
        data = super().to_dict()
        if self.min_observe_samples == 5:
            del data["min_observe_samples"]
        return data

    def __post_init__(self):
        super().__post_init__()
        if min(self.confirm_windows, self.observe_windows, self.min_observe_samples) < 1:
            raise ValueError("确认与观察窗口数须为正整数")
        if min(self.cooldown_s, self.blacklist_ttl_s, self.rollback_degradation_pct) < 0:
            raise ValueError("冷却时间和退化容忍度不能为负")
        if not 0 <= self.rollback_error_rate <= 1:
            raise ValueError("错误率须在 [0,1] 内")
        for limit in (self.rollback_ttft_p99_ms, self.rollback_tbt_p99_ms):
            if limit is not None and limit <= 0:
                raise ValueError("延迟 SLO 须为正数")


class OnlineSwitcher:
    """每个部署由一个写者拥有，计划和首个现役回执在启动时绑定。"""
    def __init__(self, detector: RegimeDetector, policy: SwitcherPolicy, regime_plans: dict[str, ApplyPlan],
                 applier: ApplyAdapter, sink: NotificationSink, *, active_receipt: ApplyReceipt,
                 current_regime: str = "light", plan_evidence: dict[str, str] | None = None):
        initial = regime_plans[current_regime]
        if active_receipt.plan_id != initial.plan_id or active_receipt.rollback_from:
            raise ValueError("初始回执须属于现役计划")
        for plan in regime_plans.values():
            if plan.topology_id != initial.topology_id or plan.mutable_scope != "epp_routing_only":
                raise ValueError("热切计划须绑定同一拓扑与热重载权限")
        self.detector, self.policy, self.regime_plans = detector, policy, dict(regime_plans)
        self.applier, self.sink = applier, sink
        self.plan_evidence = dict(plan_evidence or {})
        self.current_regime = self.previous_regime = current_regime
        self.active_plan_id = self.previous_plan_id = initial.plan_id
        self.active_receipt = active_receipt
        self.previous_receipt: ApplyReceipt | None = None
        self.pending_regime: str | None = None
        self.pending_count = self.observing_remaining = 0
        self.last_switch_s = self.last_window_s = float("-inf")
        self.baseline_metrics: dict[str, float] = {}
        self.blacklist: dict[str, float] = {}
        self._unsent: SwitchAuditEvent | None = None

    def _emit(self, stats, event_type, old, new, before, after, reason):
        metrics = {k: v for k, v in stats.to_dict().items() if isinstance(v, (int, float))}
        metrics.update({"share_" + k: v for k, v in stats.class_shares.items()})
        now = stats.window_end_s
        topology = self.regime_plans[old].topology_id
        event = SwitchAuditEvent(f"{topology}/{now}/{event_type}", datetime.fromtimestamp(now, timezone.utc).isoformat(),
                                 topology, event_type, old, new, before, after, reason, metrics)
        self._unsent = event
        self.last_window_s = now
        self.sink.notify_switch(event)
        self._unsent = None
        return event

    def _unhealthy(self, stats):
        if stats.error_rate > self.policy.rollback_error_rate:
            return f"错误率 {stats.error_rate:.2%} 超过 {self.policy.rollback_error_rate:.2%}"
        for key, limit in (("observed_ttft_p99_ms", self.policy.rollback_ttft_p99_ms),
                           ("observed_tbt_p99_ms", self.policy.rollback_tbt_p99_ms),
                           ("error_rate", None)):
            value = getattr(stats, key)
            if value is None:
                continue
            if limit is not None and value > limit:
                return f"{key}={value:.3f} 超过 SLO {limit:g}"
            base = self.baseline_metrics.get(key)
            if base and value > base * (1 + self.policy.rollback_degradation_pct / 100):
                return f"{key} 从 {base:.3f} 升至 {value:.3f}，退化 {(value / base - 1) * 100:.1f}%"
        return None

    def _observe(self, stats, global_stats):
        now = stats.window_end_s
        if stats.window_start_s < self.last_switch_s:
            return None
        old, before = self.current_regime, self.active_receipt.revision_id
        if global_stats is not None and global_stats.error_rate > self.policy.rollback_error_rate:
            reason = f"全局错误率 {global_stats.error_rate:.2%} 超过 {self.policy.rollback_error_rate:.2%}"
        elif ((global_stats is not None or hasattr(stats, "valid_samples"))
              and getattr(stats, "valid_samples", stats.request_count) < self.policy.min_observe_samples):
            return None
        else:
            reason = self._unhealthy(stats)
        if reason:
            restored = self.applier.rollback(self.active_receipt)
            failed = self.active_plan_id
            self.blacklist[failed] = now + self.policy.blacklist_ttl_s
            self.current_regime, self.active_plan_id = self.previous_regime, self.previous_plan_id
            self.active_receipt, self.previous_receipt = restored, self.active_receipt
            self.last_switch_s, self.observing_remaining = now, 0
            return self._emit(stats, "rollback", old, self.current_regime, before, restored.revision_id,
                              f"{failed} 回滚并拉黑至 {self.blacklist[failed]:g}，{reason}")
        ttft, tbt = stats.observed_ttft_p99_ms, stats.observed_tbt_p99_ms
        if (ttft is None and tbt is None or ttft is None and self.policy.rollback_ttft_p99_ms is not None
                or tbt is None and self.policy.rollback_tbt_p99_ms is not None):
            return None
        self.observing_remaining -= 1
        if self.observing_remaining == 0:
            return self._emit(stats, "verified", old, old, before, before, "观察窗通过健康验收")
        return None

    def _consider(self, stats):
        now = stats.window_end_s
        old, before = self.current_regime, self.active_receipt.revision_id
        new, reason = self.detector.classify(stats, old)
        if new == old or new not in self.regime_plans:
            self.pending_regime, self.pending_count = None, 0
            return None
        if new != self.pending_regime:
            self.pending_regime, self.pending_count = new, 0
        self.pending_count += 1
        if self.pending_count < self.policy.confirm_windows:
            return None
        plan = self.regime_plans[new]
        if plan.plan_id == self.active_plan_id:
            self.current_regime = new
            self.pending_regime, self.pending_count = None, 0
            return self._emit(stats, "regime_change", old, new, before, before,
                              f"{reason}，两态共用现役计划 {plan.plan_id}")
        if plan.plan_id in self.blacklist:
            return self._emit(stats, "blocked_blacklist", old, new, before, before,
                              f"{plan.plan_id} 禁用至 {self.blacklist[plan.plan_id]:g}")
        if now - self.last_switch_s < self.policy.cooldown_s:
            return self._emit(stats, "blocked_cooldown", old, new, before, before,
                              f"距离上次切换 {now - self.last_switch_s:g} 秒")
        receipt = self.applier.apply(plan)
        self.previous_receipt, self.active_receipt = self.active_receipt, receipt
        self.previous_regime, self.current_regime = old, new
        self.previous_plan_id, self.active_plan_id = self.active_plan_id, plan.plan_id
        self.last_switch_s = now
        self.pending_regime, self.pending_count = None, 0
        self.observing_remaining = self.policy.observe_windows
        self.baseline_metrics = {k: v for k, v in stats.to_dict().items()
                                 if (k.startswith("observed_") or k == "error_rate") and v is not None}
        basis = self.plan_evidence.get(plan.plan_id, "预先绑定的路由计划")
        return self._emit(stats, "switch", old, new, before, receipt.revision_id,
                          f"{reason}，连续确认 {self.policy.confirm_windows} 窗，计划 {plan.plan_id}，{basis}")

    def step(self, stats: WindowStats, global_stats: WindowStats | None = None) -> SwitchAuditEvent | None:
        now = stats.window_end_s
        if global_stats and (global_stats.window_start_s, global_stats.window_end_s) != (stats.window_start_s, now):
            raise ValueError("两种统计须来自同一窗口")
        if self._unsent:
            self.sink.notify_switch(self._unsent)
            self._unsent = None
        if now == self.last_window_s:
            return None
        if now < self.last_window_s:
            raise ValueError("窗口结束时刻逆序")
        self.blacklist = {k: expiry for k, expiry in self.blacklist.items() if expiry > now}
        event = self._observe(stats, global_stats) if self.observing_remaining else self._consider(stats)
        self.last_window_s = now
        return event
