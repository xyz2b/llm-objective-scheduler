"""vLLM V1 的 running 扩块、队尾抢占与 waiting 完整输入准入。"""
from dataclasses import dataclass, field

from .kv_cache import KVBlockPool
from .policies import POLICY_REGISTRY
from .types import CapacityError


@dataclass(slots=True)
class Plan:
    allocations: list = field(default_factory=list)  # (request, start, count)
    preempted: list = field(default_factory=list)
    recovered: int = 0
    hits: int = 0
    queries: int = 0
    prefix_samples: list = field(default_factory=list)
    lost: int = 0


class Scheduler:
    def __init__(self, config):
        self.config = config
        self.pool = KVBlockPool(config)
        self.policy = POLICY_REGISTRY[config.policy](**config.policy_params)
        self.running = []
        self.waiting = []

    def chunk(self, req, start, budget):
        target = req.target
        if req.preloaded_tokens:
            return min(1, target - start, budget)
        end = min(target, start + budget)
        if self.config.architecture == "hybrid" and start < req.spec.input_tokens:
            page = self.config.hybrid_align_tokens
            if end < target:
                aligned = end // page * page
                if aligned > start or page <= self.config.max_num_batched_tokens:
                    end = aligned
        return max(0, end - start)

    def schedule(self, now_s):
        cfg, pool = self.config, self.pool
        pool.new_state_hashes.clear()
        plan = Plan()
        budget = cfg.max_num_batched_tokens
        provisional = {}
        i = 0
        while i < len(self.running) and budget:
            r = self.running[i]
            if r.output_in_flight and len(r.token_s) + 1 == r.spec.output_tokens:
                i += 1
                continue
            start = r.computed
            if r.state_pages:
                pool.recycle_states(r)
            need = self.chunk(r, start, budget)
            if not need:
                i += 1
                continue
            end = start + need
            # 逐 token decode 只在写满块或跨块时需要访问块池。
            if need != 1 or start % pool.size == 0 or end % pool.size == 0:
                # priority 可撤销本步靠前的请求，其未执行的 token 不得留下可命中的 KV。
                new_cached = [] if cfg.policy == "priority" and pool.enabled else None
                while not pool.allocate(r, end, new_cached=new_cached):
                    if cfg.policy == "priority":
                        victim = max(self.running, key=lambda x: (x.spec.priority, x.spec.arrival_s))
                        victim_index = self.running.index(victim)
                        del self.running[victim_index]
                        if victim_index < i:
                            i -= 1
                            for j, (scheduled, previous, count) in enumerate(plan.allocations):
                                if scheduled is victim:
                                    del plan.allocations[j]
                                    budget += count
                                    for block in provisional.pop(victim, ()):
                                        pool.uncache(block)
                                    victim.computed = previous
                                    break
                    else:
                        victim = self.running.pop()
                    if not self.running and not victim.output_in_flight and victim is r:
                        raise CapacityError(f"单条请求扩块超过可用物理容量 {r.spec.req_id}")
                    pool.free(victim)
                    plan.preempted.append(victim.spec.req_id)
                    plan.lost += max(0, victim.computed - victim.preloaded_tokens)
                    victim.lost_until = max(victim.lost_until, victim.computed)
                    victim.computed = 0
                    self.waiting.insert(0, victim)
                    if victim is r:
                        break
                if new_cached:
                    provisional[r] = new_cached
                if cfg.policy == "priority" and r not in self.running:
                    continue
                if i >= len(self.running):
                    break
            plan.allocations.append((r, start, need))
            r.computed = end
            budget -= need
            i += 1

        while self.waiting and budget and not plan.preempted and len(self.running) < cfg.max_num_seqs:
            r = self.policy.select_next(self.waiting, now_s, self)
            hits = [] if r.preloaded_tokens else pool.lookup(r)
            start = r.preloaded_tokens or len(hits) * pool.size
            need = self.chunk(r, start, budget)
            if not need or not pool.allocate(r, start + need, hits, full=r.target):
                break
            if r.first_admit_s is None:
                r.first_admit_s = now_s
                if pool.enabled and not r.preloaded_tokens:
                    plan.hits += start
                    plan.queries += r.target
                    plan.prefix_samples.append((r, start, r.target))
            elif not r.preloaded_tokens:
                plan.recovered += start
            self.waiting.remove(r)
            self.running.append(r)
            r.computed = start + need
            plan.allocations.append((r, start, need))
            budget -= need
        return plan
