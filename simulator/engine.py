"""推进虚拟完成时钟；引擎与成本模型之间只传 BatchSpec。"""
from collections import deque
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

from bench.benchmark import summarize
from cost_model.features import BatchSpec, features

from .scheduler import Scheduler
from .types import CapacityError, EngineConfig, Request, RequestSpec, SimulationResult, StepPredictor, StepRecord


@dataclass(slots=True)
class InFlight:
    end: float
    outputs: list
    charges: list

    def complete(self, scheduler):
        if scheduler.pool.hybrid:
            for r, _, _ in self.charges:
                r.in_flight_tokens = 0
        for r in self.outputs:
            r.output_in_flight = False
            r.token_s.append(self.end)
            if len(r.token_s) == r.spec.output_tokens:
                queue = scheduler.running if r in scheduler.running else scheduler.waiting
                queue.remove(r)
                scheduler.pool.free(r)
        scheduler.policy.on_step_finished(self.charges)
        return self.end


class ReplicaEngine:
    """一个引擎和它的一步异步预排。只有当前步完成后才发布下一步的输出标记。"""
    def __init__(self, config):
        self.step_overhead_ms = 0.
        self.scheduler = Scheduler(config)
        self.active = self.queued = None
        self.steps = []
        self.peak = self.total_hits = self.total_queries = self.total_recovered = 0
        self.total_tokens = self.total_recomputed = self.total_lost = self.nsteps = self.preemptions = 0
        self.prefix_samples = {}

    def submit(self, now, predictor, record_steps):
        scheduler = self.scheduler
        config, pool = scheduler.config, scheduler.pool
        while True:
            plan = scheduler.schedule(now)
            self.preemptions += len(plan.preempted)
            self.total_lost += plan.lost
            if plan.allocations:
                break
            if self.active:
                return None
            if not plan.preempted:
                raise CapacityError("无请求可推进，请检查容量与对齐约束")
        for request, hits, queries in plan.prefix_samples:
            self.prefix_samples[request.spec.req_id] = (hits, queries)
        used = pool.usable_blocks - pool.available_blocks
        chunks, charges = [], []
        prefill = decode_reqs = decode_tokens = kv_sum = kv_max = recomputed = 0
        for r, start, count in plan.allocations:
            p = min(count, max(0, r.spec.input_tokens - start))
            if p:
                chunks.append(dict(start=start, tokens=p))
                prefill += p
            else:
                decode_reqs += 1
            decode_tokens += count - p
            kv_sum += r.computed
            kv_max = max(kv_max, r.computed)
            if r.lost_until > start:
                recomputed += min(count, r.lost_until - start)
            charges.append((r, p, count - p))
        batch = BatchSpec(decode_reqs, decode_tokens, len(chunks), prefill, kv_sum, kv_max, chunks,
                          decode_capture_limit=config.decode_capture_limit,
                          prefill_capture_limit=config.prefill_capture_limit)
        ms = predictor.predict_step(batch)
        if not isfinite(ms) or ms <= 0:
            raise ValueError("有计算的步骤预测耗时必须为有限正数")
        start_s = self.active.end if self.active else now
        ms += self.step_overhead_ms
        end = start_s + ms / 1000
        self.peak = max(self.peak, used)
        self.total_recomputed += recomputed
        self.total_hits += plan.hits
        self.total_queries += plan.queries
        self.total_recovered += plan.recovered
        tokens = prefill + decode_tokens
        self.total_tokens += tokens
        if record_steps:
            mode = features(batch)["graph_mode"]
            self.steps.append(StepRecord(self.nsteps, start_s, ms, end, decode_reqs, len(chunks), decode_tokens,
                                    prefill, kv_sum, kv_max, used, used / pool.usable_blocks,
                                    tuple(plan.preempted), recomputed, plan.hits + plan.recovered, mode))
        outputs = [r for r, _, _ in plan.allocations if r.computed == r.target]
        return InFlight(end, outputs, charges)

    def activate(self, flight):
        self.active = flight
        if flight:
            if self.scheduler.pool.hybrid:
                for r, prefill, decode in flight.charges:
                    r.in_flight_tokens = prefill + decode
            for r in flight.outputs:
                r.output_in_flight = True

    def advance(self, now, predictor, record_steps):
        if not self.active:
            if not (self.scheduler.waiting or self.scheduler.running):
                return
            self.activate(self.submit(now, predictor, record_steps))
            self.nsteps += 1
        if self.scheduler.config.async_scheduling:
            self.queued = self.submit(now, predictor, record_steps)
            self.nsteps += int(self.queued is not None)

    def finish(self):
        flight = self.active
        flight.complete(self.scheduler)
        self.activate(self.queued)
        self.queued = None
        return sum(len(r.token_s) == r.spec.output_tokens for r in flight.outputs)

    def counters(self):
        return dict(num_steps=self.nsteps, num_preemptions_total=self.preemptions,
                    scheduled_tokens=self.total_tokens, computed_tokens_lost=self.total_lost,
                    recomputed_tokens_total=self.total_recomputed, recovered_tokens=self.total_recovered,
                    kv_cache_usage_perc_peak=self.peak / self.scheduler.pool.usable_blocks,
                    prefix_cache_hits=self.total_hits, prefix_cache_queries=self.total_queries)


def simulate(requests: list[RequestSpec], config: EngineConfig, predictor: StepPredictor,
             *, record_steps=False) -> SimulationResult:
    wall = perf_counter()
    engine = ReplicaEngine(config)
    scheduler = engine.scheduler
    pool = scheduler.pool
    states = [Request(s) for s in requests]
    if len({r.spec.req_id for r in states}) != len(states):
        raise ValueError("请求 ID 必须唯一")
    for r in states:
        if r.target + r.spec.output_tokens - 1 > pool.size * pool.usable_blocks:
            raise CapacityError(f"单条请求超过可用 KV 容量 {r.spec.req_id}")
        pool.prepare(r)
    pending = deque(sorted(states, key=lambda r: r.spec.arrival_s))
    now = 0.
    while pending or engine.active or scheduler.waiting or scheduler.running:
        if not engine.active and not scheduler.running and not scheduler.waiting:
            now = max(now, pending[0].spec.arrival_s)
        while pending and pending[0].spec.arrival_s <= now:
            request = pending.popleft()
            scheduler.policy.on_arrival(request, scheduler)
            scheduler.waiting.append(request)
        engine.advance(now, predictor, record_steps)
        now = engine.active.end
        engine.finish()

    records = [dict(id=r.spec.req_id, send_s=r.spec.arrival_s, input_tokens=r.spec.input_tokens,
                    output_tokens=r.spec.output_tokens, token_s=r.token_s, first_s=r.token_s[0],
                    end_s=r.token_s[-1], error=None) for r in states]
    elapsed = max(now, config.measurement_duration_s)
    summary = summarize(records, elapsed or 1)
    if not elapsed:
        summary["seconds"] = 0.
    for name in ("short", "long"):
        subset = [row for row, r in zip(records, states) if r.spec.req_class == name]
        if subset:
            split = summarize(subset, elapsed)
            summary.update({f"{name}_{k}": v for k, v in split.items()})
    summary.update(engine.counters(), prefix_cache_hit_rate=(
        engine.total_hits / engine.total_queries if engine.total_queries else None),
        sim_wall_ms=(perf_counter() - wall) * 1000)
    return SimulationResult(records, engine.steps, summary, {r.spec.req_id: r.first_admit_s for r in states})
