"""排序仅作用于 waiting。每次回放独立构造策略实例。"""
from abc import ABC, abstractmethod
from collections import Counter
from itertools import chain
from math import isfinite


class SchedulingPolicy(ABC):
    def __init__(self, **params):
        if params:
            raise ValueError(f"未知策略参数 {list(params)}")

    @abstractmethod
    def select_next(self, waiting, now_s, context): ...

    def on_arrival(self, request, context):
        """新请求追加到 waiting 前调用。"""

    def on_step_finished(self, step_allocations):
        """(Request, 实算 prefill token, 实算 decode token) 序列。"""


class FCFS(SchedulingPolicy):
    def select_next(self, waiting, now_s, context):
        return waiting[0]


class PriorityPolicy(SchedulingPolicy):
    def select_next(self, waiting, now_s, context):
        return min(waiting, key=lambda r: (r.spec.priority, r.spec.arrival_s, r.spec.req_id))


class SJF(SchedulingPolicy):
    def select_next(self, waiting, now_s, context):
        return min(waiting, key=lambda r: r.spec.input_tokens)


def positive(value):
    if not isfinite(value) or value <= 0:
        raise ValueError("策略参数必须是有限正数")
    return value


class Aging(SchedulingPolicy):
    def __init__(self, aging_tau_s=2.0):
        self.tau = positive(aging_tau_s)

    def select_next(self, waiting, now_s, context):
        return min(waiting, key=lambda r: r.spec.input_tokens / (
            1 + (now_s - r.spec.arrival_s) / self.tau))


class Slack(SchedulingPolicy):
    def __init__(self, slo_ttft_ms=1000, prefill_tokens_s=5000):
        self.slo = positive(slo_ttft_ms)
        self.speed = positive(prefill_tokens_s)

    def select_next(self, waiting, now_s, context):
        def priority(r):
            spec = r.spec
            deadline = spec.arrival_s + (spec.slo_ttft_ms or self.slo) / 1000
            slack = deadline - now_s - spec.input_tokens / self.speed
            return (0, slack) if slack >= 0 else (1, spec.arrival_s)
        return min(waiting, key=priority)


class VTC(SchedulingPolicy):
    def __init__(self, w_in=1, w_out=2):
        self.w_in, self.w_out = positive(w_in), positive(w_out)
        self.service = Counter()
        self.last_served = None

    def on_arrival(self, request, context):
        tenant = request.spec.tenant_id
        active = {r.spec.tenant_id for r in chain(context.running, context.waiting)}
        if tenant not in active:
            floor = min((self.service[t] for t in active), default=self.service[self.last_served])
            self.service[tenant] = max(self.service[tenant], floor)

    def select_next(self, waiting, now_s, context):
        return min(waiting, key=lambda r: self.service[r.spec.tenant_id])

    def on_step_finished(self, step_allocations):
        for r, prefill, decode in step_allocations:
            self.last_served = r.spec.tenant_id
            self.service[r.spec.tenant_id] += self.w_in * prefill + self.w_out * decode


POLICY_REGISTRY = dict(fcfs=FCFS, sjf=SJF, aging=Aging, slack=Slack, vtc=VTC, priority=PriorityPolicy)
