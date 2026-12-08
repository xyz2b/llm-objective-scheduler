"""同一虚拟时钟上的独立引擎。EPP 派发索引、抓取快照与引擎 KV 分别计量。"""
from collections import OrderedDict, defaultdict, deque
from dataclasses import asdict, dataclass, field, replace
from heapq import heappop, heappush
from itertools import count
from math import floor, inf, isfinite
from statistics import pstdev
from time import perf_counter

from bench.benchmark import percentile, summarize
from .engine import ReplicaEngine
from .types import CapacityError, Request, SimulationResult


def _number(x):
    return type(x) in (int, float) and isfinite(x)


@dataclass(frozen=True)
class ShedRule:
    req_class: str
    max_priority: int
    kv_usage_threshold: float | None = None
    waiting_queue_threshold: float | None = None
    concurrency_saturation_threshold: float | None = None

    def __post_init__(self):
        if not isinstance(self.req_class, str) or not self.req_class or type(self.max_priority) is not int:
            raise ValueError("抛弃规则需要类别和整数优先级")
        kv, wait, conc = self.kv_usage_threshold, self.waiting_queue_threshold, self.concurrency_saturation_threshold
        if (kv is not None and (not _number(kv) or not 0 < kv <= 1)
                or wait is not None and (not _number(wait) or wait < 0)
                or conc is not None and (not _number(conc) or conc <= 0)):
            raise ValueError("无效的抛弃水位")

    def matches(self, cls, priority, kv, waiting, concurrency):
        return cls == self.req_class and priority <= self.max_priority and any(
            limit is not None and value >= limit for value, limit in (
                (kv, self.kv_usage_threshold), (waiting, self.waiting_queue_threshold),
                (concurrency, self.concurrency_saturation_threshold)))


@dataclass(frozen=True)
class EPPConfig:
    routing_mode: str = "epp"
    mode: str = "aggregated"
    class_priorities: dict = field(default_factory=lambda: dict(chat=10, agent=0, batch=-10))
    default_class: str = "agent"
    short_max_input_tokens: int = 512
    long_min_input_tokens: int = 2048
    propagate_priority: bool = True
    w_prefix: float = 3.
    w_queue: float = 2.
    w_kv: float = 2.
    w_running: float = 0.
    match_length_weight: float = 0.
    match_length_scale_tokens: int = 8192
    prefix_source: str = "approx_lru"
    lru_capacity_per_server: int = 31250
    max_concurrency: int = 100
    shed_enabled: bool = False
    shed_rules: tuple[ShedRule, ...] = ()
    metrics_scrape_interval_s: float = 0.
    gateway_overhead_ms: float = 0.
    prefill_replicas: int | None = None
    decode_replicas: int | None = None
    pd_kv_blocks: int | None = None  # NIXL 启用后实测的每卡块数上限。
    kv_bytes_per_token: int = 262144
    nixl_ctrl_ms: float = 63.51
    nixl_bw_gb_s: float = 20.59
    flow_control: bool = False  # 单个默认优先级带，FIFO 等待池级并发配额。

    pd_prompt_tokens: int = 0
    pd_non_cached_tokens: int = 0
    pd_decode_overhead_ms: float = 0.

    @property
    def non_cached_tokens(self):
        return self.pd_non_cached_tokens or self.pd_prompt_tokens

    def to_dict(self):
        data = asdict(self)
        for key in ("pd_prompt_tokens", "pd_non_cached_tokens", "pd_decode_overhead_ms"):
            if not data[key]:
                del data[key]
        return data

    def validate_replicas(self, n):
        if self.mode == "disaggregated" and self.prefill_replicas + self.decode_replicas != n:
            raise ValueError("P/D 副本数之和必须等于 num_replicas")

    def __post_init__(self):
        if (any(type(v) is not int or v < 0 for v in (self.pd_prompt_tokens, self.pd_non_cached_tokens))
                or not _number(self.pd_decode_overhead_ms) or self.pd_decode_overhead_ms < 0):
            raise ValueError("P/D token 阈值须为非负整数，步截距须为非负有限数")
        if self.mode == "disaggregated" and any(type(v) is not int or v < 1
                for v in (self.prefill_replicas, self.decode_replicas)):
            raise ValueError("P/D 两侧均须指定正整数副本数")
        if (type(self.kv_bytes_per_token) is not int or self.kv_bytes_per_token < 1
                or not _number(self.nixl_bw_gb_s) or self.nixl_bw_gb_s <= 0
                or (self.pd_kv_blocks is not None and (type(self.pd_kv_blocks) is not int or self.pd_kv_blocks < 2))
                or type(self.flow_control) is not bool):
            raise ValueError("KV、传输带宽或流控配置无效")
        if (self.mode not in ("aggregated", "disaggregated") or self.routing_mode not in ("epp", "round_robin")
                or self.prefix_source not in ("approx_lru", "exact_kv")):
            raise ValueError("未知 EPP 模式")
        if (not isinstance(self.class_priorities, dict) or not isinstance(self.default_class, str)
                or not self.default_class or any(not isinstance(k, str) or not k or type(v) is not int
                                                 for k, v in self.class_priorities.items())):
            raise ValueError("类别与优先级无效")
        if (any(type(v) is not int or v <= 0 for v in (self.match_length_scale_tokens,
                self.lru_capacity_per_server, self.max_concurrency, self.long_min_input_tokens))
                or type(self.short_max_input_tokens) is not int
                or not 0 <= self.short_max_input_tokens < self.long_min_input_tokens):
            raise ValueError("分类长度或 EPP 容量无效")
        if (any(not _number(v) or v < 0 for v in (self.w_prefix, self.w_queue, self.w_kv,
                self.w_running, self.match_length_weight, self.metrics_scrape_interval_s,
                self.gateway_overhead_ms, self.nixl_ctrl_ms))
                or self.match_length_weight > 1):
            raise ValueError("权重或抓取周期无效")
        if (type(self.shed_enabled) is not bool or type(self.propagate_priority) is not bool
                or not isinstance(self.shed_rules, (list, tuple))
                or not all(isinstance(r, ShedRule) for r in self.shed_rules)):
            raise ValueError("优先级传播开关或抛弃配置无效")

    @classmethod
    def from_dict(cls, data):
        try:
            return cls(**(data | {"shed_rules": tuple(ShedRule(**r) for r in data.get("shed_rules", ()))}))
        except TypeError as exc:
            raise ValueError("EPP 配置字段无效") from exc

    def classify(self, spec):
        if spec.req_class in self.class_priorities:
            return spec.req_class
        if spec.input_tokens <= self.short_max_input_tokens:
            return "chat"
        if spec.input_tokens >= self.long_min_input_tokens:
            return "batch"
        return self.default_class


class Replica(ReplicaEngine):
    def __init__(self, config):
        super().__init__(config)
        self.index = OrderedDict()
        self.inflight_count = self.accepted = 0
        self.snapshot = self.metrics()

    def enqueue(self, request):
        self.scheduler.policy.on_arrival(request, self.scheduler)
        self.scheduler.waiting.append(request)

    def metrics(self):
        s = self.scheduler
        return (len(s.waiting), len(s.running),
                (s.pool.usable_blocks - s.pool.available_blocks) / s.pool.usable_blocks)

    def remember(self, keys, capacity):
        for key in keys:
            self.index[key] = None
            self.index.move_to_end(key)
            if len(self.index) > capacity:
                self.index.popitem(last=False)

    def matched(self, request, keys, source):
        if source == "exact_kv":
            return len(self.scheduler.pool.lookup(request))
        return next((i for i, k in enumerate(keys) if k not in self.index), len(keys))


def scores(config, metrics, matches, total_blocks, block_size):
    queues, running, _ = zip(*metrics)
    def inverse(values):
        lo, hi = min(values), max(values)
        return [1. if lo == hi else (hi - x) / (hi - lo) for x in values]
    result = []
    for (_, _, kv), q, r, matched in zip(metrics, inverse(queues), inverse(running), matches):
        ratio = matched / total_blocks if total_blocks else 0.
        length = min(1., matched * block_size / config.match_length_scale_tokens) ** 2
        prefix = (1 - config.match_length_weight) * ratio + config.match_length_weight * length
        result.append(config.w_prefix * prefix + config.w_queue * q + config.w_kv * (1 - kv) + config.w_running * r)
    return result


def pick(values, cursor):
    best = max(values)
    return next(i for i in ((cursor + j) % len(values) for j in range(len(values))) if best - values[i] <= 1e-9)


@dataclass
class ClusterResult(SimulationResult):
    steps_by_replica: list = field(default_factory=list)


def simulate_cluster(requests, engine_config, predictor, num_replicas, epp_config=None, *,
                     class_slos=None, record_steps=False, decode_engine_config=None):
    wall = perf_counter()
    cfg = epp_config or EPPConfig()
    if type(num_replicas) is not int or num_replicas <= 0:
        raise ValueError("num_replicas 须为正整数")
    class_slos = class_slos or {}
    if any(len(pair) != 2 or not all(_number(v) and v > 0 for v in pair) for pair in class_slos.values()):
        raise ValueError("每类 SLO 须为两个有限正数")
    cfg.validate_replicas(num_replicas)
    pd = cfg.mode == "disaggregated"
    np = cfg.prefill_replicas if pd else 0
    decode_engine_config = decode_engine_config or engine_config
    if pd and cfg.pd_kv_blocks is not None:
        engine_config = replace(engine_config, kv_blocks=min(engine_config.kv_blocks, cfg.pd_kv_blocks))
        decode_engine_config = replace(decode_engine_config, kv_blocks=min(decode_engine_config.kv_blocks, cfg.pd_kv_blocks))
    replicas = [Replica(decode_engine_config if pd and i >= np else engine_config) for i in range(num_replicas)]
    for rep in replicas[np:]:
        rep.step_overhead_ms = cfg.pd_decode_overhead_ms if pd else 0.
    pool = replicas[np].scheduler.pool
    prefill_pool = replicas[0].scheduler.pool
    if pd and prefill_pool.size != pool.size:
        raise ValueError("P/D 传输要求相同的 KV 块大小")
    states = [Request(s) for s in requests]
    if len({r.spec.req_id for r in states}) != len(states):
        raise ValueError("请求 ID 必须唯一")
    for r in states:
        if (r.target + r.spec.output_tokens - 1 > pool.size * pool.usable_blocks
                or pd and not cfg.pd_prompt_tokens and r.target > prefill_pool.size * prefill_pool.usable_blocks):
            raise CapacityError(f"单条请求超过可用 KV 容量 {r.spec.req_id}")
        pool.prepare(r, for_routing=cfg.prefix_source == "approx_lru" or (pd and (prefill_pool.enabled or cfg.pd_prompt_tokens)))
    pending = deque(sorted(states, key=lambda r: r.spec.arrival_s))
    assigned, classes = {}, {}
    prefill_ids, by_id = {}, {r.spec.req_id: r for r in states}
    transfers, taxes, sequence = [], [], count()
    backlog, dispatch_times = deque(), {}
    cursors = {0: 0, np: 0}

    def route(req, start, stop, keys):
        group = replicas[start:stop]
        idx = cursors[start]
        if cfg.routing_mode == "epp" and len(group) > 1:
            metrics = [rep.snapshot if interval else rep.metrics() for rep in group]
            matches = [rep.matched(req, keys, cfg.prefix_source) for rep in group]
            idx = pick(scores(cfg, metrics, matches, len(keys), pool.size), idx)
        cursors[start] = (idx + 1) % len(group)
        rep = group[idx]
        rep.inflight_count += 1
        rep.accepted += 1
        return start + idx

    def has_capacity():
        return sum(rep.inflight_count for rep in replicas[np:]) < (num_replicas - np) * cfg.max_concurrency

    def dispatch(req):
        ident = req.spec.req_id
        keys = req.keys[:req.spec.input_tokens // pool.size]
        decoder = assigned[ident] = route(req, np, num_replicas, keys)
        rep = replicas[decoder]
        split = pd
        if pd and cfg.pd_prompt_tokens:
            cached = rep.matched(req, keys, "approx_lru") * pool.size
            split = (req.spec.input_tokens >= cfg.pd_prompt_tokens
                     and req.spec.input_tokens - cached >= cfg.non_cached_tokens)
        if cfg.prefix_source == "approx_lru" or pd and cfg.pd_prompt_tokens:
            if not (split and cfg.pd_prompt_tokens and pool.hybrid):
                rep.remember(keys, cfg.lru_capacity_per_server)
        if cfg.flow_control:
            dispatch_times[ident] = now
        if split:
            if req.target > prefill_pool.size * prefill_pool.usable_blocks:
                raise CapacityError(f"单条请求超过 Prefill 可用 KV 容量 {ident}")
            pre = prefill_ids[ident] = route(req, 0, np, keys)
            if cfg.prefix_source == "approx_lru":
                replicas[pre].remember(keys, cfg.lru_capacity_per_server)
            replicas[pre].enqueue(Request(replace(req.spec, output_tokens=1), keys=req.keys))
        else:
            replicas[decoder].enqueue(req)

    interval = cfg.metrics_scrape_interval_s
    tick = 0
    now = 0.
    while True:
        arrival = pending[0].spec.arrival_s if pending else inf
        event = min(arrival, transfers[0][0] if transfers else inf, min((r.active.end for r in replicas if r.active), default=inf))
        if event == inf:
            break
        now = event
        # 两个引擎/到达事件之间状态恒定，合并所有中间抓取，但同刻抓取须在完成之后。
        if interval and tick * interval < now:
            for rep in replicas:
                rep.snapshot = rep.metrics()
            tick = max(tick, floor(now / interval))
            if tick * interval < now:
                tick += 1
        ready = []
        for i, rep in enumerate(replicas):
            finished = rep.active and rep.active.end <= now
            if finished:
                if i < np:
                    for child in rep.active.outputs:
                        req = by_id[child.spec.req_id]
                        req.first_admit_s = child.first_admit_s
                        tax = cfg.nixl_ctrl_ms + req.spec.input_tokens * cfg.kv_bytes_per_token / 1e6 / cfg.nixl_bw_gb_s
                        taxes.append(tax)
                        heappush(transfers, (now + tax / 1000, next(sequence), req))
                rep.inflight_count -= rep.finish()
            if finished or not rep.active:
                ready.append(rep)
        if interval and tick * interval <= now:
            for rep in replicas:
                rep.snapshot = rep.metrics()
            tick += 1
        while transfers and transfers[0][0] <= now:
            _, _, req = heappop(transfers)
            req.token_s.append(now)
            rep = replicas[assigned[req.spec.req_id]]
            if req.spec.output_tokens == 1:
                rep.inflight_count -= 1
            else:
                child = Request(replace(req.spec, arrival_s=now), token_s=req.token_s, keys=req.keys,
                                preloaded_tokens=req.spec.input_tokens)
                rep.enqueue(child)
        while backlog and has_capacity():
            dispatch(backlog.popleft())
        while pending and pending[0].spec.arrival_s <= now:
            req = pending.popleft()
            spec = req.spec
            cls = classes[spec.req_id] = cfg.classify(spec)
            priority = cfg.class_priorities.get(cls, 0)
            if cfg.shed_enabled:
                metrics = [rep.snapshot if interval else rep.metrics() for rep in replicas]
                kv = sum(m[2] for m in metrics) / num_replicas
                waiting = sum(m[0] for m in metrics) / num_replicas
                concurrency = sum(rep.inflight_count for rep in replicas) / (num_replicas * cfg.max_concurrency)
                if any(rule.matches(cls, priority, kv, waiting, concurrency) for rule in cfg.shed_rules):
                    continue
            req.spec = replace(spec, priority=-priority if cfg.propagate_priority else 0)
            if cfg.flow_control and not has_capacity():
                backlog.append(req)
            else:
                dispatch(req)
        for rep in ready:
            rep.advance(now, predictor, record_steps)

    records, groups = [], defaultdict(list)
    prefix = {k: v for rep in replicas for k, v in rep.prefix_samples.items()}
    for r in states:
        s = r.spec
        idx = assigned.get(s.req_id)
        tokens = r.token_s
        row = dict(id=s.req_id, send_s=s.arrival_s, input_tokens=s.input_tokens, output_tokens=s.output_tokens,
                   token_s=tokens, first_s=tokens[0] if tokens else None,
                   end_s=tokens[-1] if tokens else None, error="shed:ResourceExhausted" if idx is None else None,
                   replica_id=idx, req_class=classes[s.req_id], priority=None if idx is None else s.priority)
        if pd:
            row["prefill_replica_id"] = prefill_ids.get(s.req_id)
        if cfg.flow_control:
            row["dispatch_s"] = dispatch_times.get(s.req_id)
        records.append(row)
        groups[classes[s.req_id]].append(row)
        if s.req_class and s.req_class != classes[s.req_id]:
            groups[s.req_class].append(row)
    elapsed = max(now, engine_config.measurement_duration_s,
                  max((r["end_s"] + cfg.gateway_overhead_ms / 1000 for r in records if r["end_s"] is not None), default=0.))
    def summary_for(rows, slos):
        m = summarize(rows, elapsed or 1., *slos, output_offset_ms=cfg.gateway_overhead_ms)
        shed = len(rows) - m["ok"]
        m.update(seconds=elapsed, shed=shed, admit_rate=m["ok"] / len(rows) if rows else 0.,
                 shed_rate=shed / len(rows) if rows else 0.)
        hits = queries = 0
        for row in rows:
            h, q = prefix.get(row["id"], (0, 0))
            hits += h
            queries += q
        m["prefix_cache_hit_rate"] = hits / queries if queries else None
        return m
    summary = summary_for(records, (1000, 50))
    summary["shed_count"] = summary.pop("shed")
    for cls, rows in groups.items():
        summary.update({f"{cls}_{k}": v for k, v in summary_for(rows, class_slos.get(cls, (1000, 50))).items()})
    counters = [r.counters() for r in replicas]
    for key in counters[0]:
        aggregate = max if key == "kv_cache_usage_perc_peak" else sum
        summary[key] = aggregate(c[key] for c in counters)
    loads = [r.accepted for r in replicas]
    summary.update(replica_load_cv=pstdev(loads) / (sum(loads) / num_replicas) if sum(loads) else 0.,
                   per_replica=[c | dict(replica_id=i, accepted=loads[i]) for i, c in enumerate(counters)],
                   sim_wall_ms=(perf_counter() - wall) * 1000)
    if cfg.gateway_overhead_ms:
        for row in records:
            if row["token_s"]:
                row["token_s"] = [t + cfg.gateway_overhead_ms / 1000 for t in row["token_s"]]
                row["first_s"], row["end_s"] = row["token_s"][0], row["token_s"][-1]
    if pd:
        if cfg.pd_prompt_tokens:
            summary["local_prefill_requests"] = len(assigned) - len(prefill_ids)
        summary.update(prefill_replicas=np, decode_replicas=num_replicas-np,
                       pd_transfer_ms_p50=percentile(taxes, 50), pd_transfer_ms_p99=percentile(taxes, 99),
                       per_prefill_replica=summary["per_replica"][:np], per_decode_replica=summary["per_replica"][np:])
    return ClusterResult(records, sorted((s for r in replicas for s in r.steps), key=lambda s: s.start_s),
                         summary, {r.spec.req_id: r.first_admit_s for r in states}, [r.steps for r in replicas] if record_steps else [])
