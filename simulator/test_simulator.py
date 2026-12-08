import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from bench.benchmark import summarize
from cost_model.features import features

from . import EngineConfig, RequestSpec, simulate
from .archive import model, request_stream
from .compare_policies import workload
from .kv_cache import KVBlockPool
from .policies import POLICY_REGISTRY
from .scheduler import Scheduler
from .types import Request


class Constant:
    def __init__(self, ms=100):
        self.ms = ms
        self.batches = []

    def predict_step(self, batch):
        features(batch)
        self.batches.append(batch)
        return self.ms


BASE = EngineConfig(4, 4, 30, block_size=2)


def spec(name, n=2, out=1, at=0, **kw):
    return RequestSpec(name, at, n, out, **kw)


class EventTests(unittest.TestCase):
    def test_clock_idle_drain_and_first_token(self):
        v = simulate([spec("later", at=12), spec("first", 5, 2, 2)], BASE, Constant(), record_steps=True)
        self.assertEqual([r["id"] for r in v.records], ["later", "first"])
        self.assertEqual(len(v.steps), 4)
        self.assertEqual((v.steps[0].start_s, v.steps[-1].start_s), (2,12))
        self.assertAlmostEqual(v.records[1]["first_s"], 2.2)
        self.assertAlmostEqual(v.records[1]["end_s"], 2.3)
        self.assertEqual(v.summary["requests_s"], 2/12.1)
        self.assertEqual(v.summary["tbt_ms_p99"], summarize(v.records,12.1)["tbt_ms_p99"])
        s = simulate([spec("x")], replace(BASE, measurement_duration_s=2), Constant()).summary
        self.assertEqual(s["requests_s"], .5)
        self.assertEqual(simulate([], BASE, Constant()).summary["seconds"], 0)

    def test_async_arrival_cannot_join_already_submitted_batch(self):
        reqs = [spec("a",out=4), spec("b",at=.05)]
        sync = simulate(reqs, BASE, Constant())
        async_result = simulate(reqs, replace(BASE,async_scheduling=True), Constant())
        self.assertAlmostEqual(sync.records[1]["first_s"], .2)
        self.assertAlmostEqual(async_result.records[1]["first_s"], .3)
        self.assertEqual(async_result.first_admit_s["b"], .1)
        self.assertEqual(len(async_result.records[0]["token_s"]), 4)

    def test_full_isl_head_of_line_no_waiting_preemption(self):
        s = Scheduler(replace(BASE,max_num_batched_tokens=2,kv_blocks=4))
        a, b = Request(spec("a",4,3)), Request(spec("b",5))
        s.waiting.extend((a,b))
        self.assertEqual(s.schedule(0).allocations, [(a,0,2)])
        self.assertEqual(s.schedule(1).allocations, [(a,2,2)])
        a.token_s.append(2)
        plan = s.schedule(2)
        self.assertEqual(plan.allocations, [(a,4,1)])
        self.assertEqual((plan.preempted,s.waiting), ([],[b]))

    def test_tail_and_self_preemption_and_resume(self):
        for blocks, expected in [(3, "b"), (4, "b")]:
            with self.subTest(blocks=blocks):
                cfg = replace(BASE,kv_blocks=blocks)
                v = simulate([spec("a",2,3),spec("b",2,3)],cfg,Constant(),record_steps=True)
                self.assertEqual(v.steps[1].preempted_reqs, (expected,))
                self.assertEqual(v.steps[1].num_prefill_reqs, 0)
                self.assertGreater(v.summary["recomputed_tokens_total"],0)
                self.assertEqual([len(r["token_s"]) for r in v.records],[3,3])
                self.assertEqual(v.summary["scheduled_tokens"],8+v.summary["recomputed_tokens_total"])

    def test_inputs_immutable_and_policy_state_independent(self):
        reqs = [spec("x",3,4,tenant_id="T"),spec("y",5,2,tenant_id="U")]
        cfg = replace(BASE,policy="vtc",policy_params={"w_in": 2})
        before = copy.deepcopy((reqs,cfg))
        a = simulate(reqs,cfg,Constant(),record_steps=True)
        simulate(reqs,replace(cfg,policy="sjf",policy_params={}),Constant())
        b = simulate(reqs,cfg,Constant(),record_steps=True)
        self.assertEqual((reqs,cfg),before)
        self.assertEqual((a.records,a.steps),(b.records,b.steps))
        self.assertFalse(simulate(reqs,cfg,Constant()).steps)

    def test_conserved_batch_and_frozen_cost_models(self):
        reqs = [spec("x",375,3), spec("y",600,3,.05)]
        for hybrid in (False, True):
            cfg = EngineConfig(512,4,100,architecture="hybrid" if hybrid else "dense")
            predictor = model(hybrid)
            v = simulate(reqs,cfg,predictor,record_steps=True)
            t = Constant()
            # 回放单条相同形状的输入，直接比对首步的冻结模型调用。
            simulate([reqs[0]],cfg,t)
            self.assertEqual(v.steps[0].duration_ms,predictor.predict_step(t.batches[0]))
            self.assertEqual(sum(s.num_prefill_tokens for s in v.steps),975)
            self.assertEqual(sum(s.num_decode_tokens for s in v.steps),4)
            self.assertTrue(all(s.duration_ms > 0 for s in v.steps))

    def test_invalid_inputs_fail_without_spin(self):
        for args in ([spec("x"),spec("x")],[spec("x",100)]):
            with self.assertRaises(ValueError):
                simulate(args,BASE,Constant())
        for bad in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                simulate([spec("x")],BASE,Constant(bad))
        with self.assertRaises(ValueError):
            simulate([spec("x",6,2)], EngineConfig(3,2,5,architecture="hybrid",
                     enable_prefix_caching=True,hybrid_align_tokens=2), Constant())

    def test_archive_projection_ignores_response_fields(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"summary.csv").write_text("rate,start_s\n1.0,7\n")
            raw = dict(id="a",send_s=9,input_tokens=2,output_tokens=1)
            for extra in ({}, {"first_s":"poison","end_s":-90,"token_s":{"bad":True}}):
                (path/"rate_1.0.jsonl").write_text(json.dumps(raw|extra)+"\n")
                self.assertEqual(request_stream(path), [spec("a",at=2)])


class CacheTests(unittest.TestCase):
    def test_shared_refs_last_block_and_lru(self):
        pool = KVBlockPool(replace(BASE,kv_blocks=4,enable_prefix_caching=True))
        self.assertEqual(pool.available_blocks,3)
        a, b = Request(spec("a",4,prefix_tokens=4)), Request(spec("b",4,prefix_tokens=4))
        for r in (a,b):
            pool.prepare(r)
        self.assertTrue(pool.allocate(a,4))
        shared, tail = a.blocks
        self.assertEqual(pool.lookup(b),[shared])
        self.assertTrue(pool.allocate(b,4,[shared]))
        self.assertEqual(pool.ref_cnt[shared],2)
        pool.free(a)
        self.assertEqual(list(pool.evictable_blocks),[tail])
        pool.free(b)
        self.assertEqual(pool.available_blocks,3)
        d = Request(spec("d",2))
        pool.prepare(d)
        self.assertTrue(pool.allocate(d,2))
        self.assertEqual(d.blocks,[tail])  # 驱逐最久未引用副本。
        self.assertIn(shared,pool.lookup(a))
        self.assertEqual(pool.ref_cnt[0],0)

    def test_partial_block_and_preempted_private_cache(self):
        pool = KVBlockPool(replace(BASE,enable_prefix_caching=True))
        r = Request(spec("a",7,3))
        pool.prepare(r)
        pool.allocate(r,5)
        tail = r.blocks[-1]
        pool.free(r)
        self.assertIn(tail,pool.free_blocks)
        hits = pool.lookup(r)
        self.assertEqual(len(hits),2)
        self.assertTrue(pool.allocate(r,7,hits))
        self.assertEqual(len(r.blocks),4)

    def test_hybrid_alignment_and_internal_checkpoint(self):
        cfg = EngineConfig(5,2,40,architecture="hybrid",hybrid_align_tokens=2,enable_prefix_caching=True)
        v = simulate([spec("a",7,4,prefix_tokens=6),spec("b",7,1,1,prefix_tokens=6)],
                     cfg,Constant(),record_steps=True)
        self.assertEqual([s.num_prefill_tokens for s in v.steps[:2]], [4,3])
        self.assertEqual(v.steps[1].kv_blocks_used,13)  # 4 Attention + 3 源状态 + 3 检查点 + 3 新状态
        self.assertEqual(v.summary["prefix_cache_hits"],6)
        self.assertEqual(v.steps[-1].num_prefill_tokens,1)
        simultaneous = [spec(name,7,prefix_tokens=6) for name in ("a","b")]
        v = simulate(simultaneous, replace(cfg,max_num_batched_tokens=16), Constant(),record_steps=True)
        self.assertEqual([step.num_prefill_tokens for step in v.steps],[7,1])
        self.assertEqual(v.first_admit_s["b"],.1)


class PolicyTests(unittest.TestCase):
    def test_fcfs_sjf_aging_slack(self):
        old, new = Request(spec("old",16,at=0)), Request(spec("new",1,at=40))
        q = [old,new]
        self.assertIs(POLICY_REGISTRY["fcfs"]().select_next(q,40,None),old)
        self.assertIs(POLICY_REGISTRY["sjf"]().select_next(q,40,None),new)
        self.assertIs(POLICY_REGISTRY["aging"](aging_tau_s=1).select_next(q,40,None),old)
        slack = POLICY_REGISTRY["slack"]()
        self.assertIs(slack.select_next(q,40,None),new)
        self.assertIs(slack.select_next(q,45,None),old)
        urgent = Request(spec("urgent",1,at=40,slo_ttft_ms=90))
        self.assertIs(slack.select_next([new,urgent],40,None),urgent)
        self.assertEqual(POLICY_REGISTRY["sjf"]().select_next(
            [Request(spec("small",1,1000)),new],40,None).spec.req_id, "small")

    def test_vtc_charges_actual_work_and_serves_both_backlogged_tenants(self):
        a,b = [Request(spec(t,tenant_id=t)) for t in ("a","b")]
        vtc = POLICY_REGISTRY["vtc"](w_in=1,w_out=2)
        vtc.on_step_finished([(a,3,1)])
        self.assertEqual(vtc.service["a"],5)
        for _ in range(49):
            chosen = vtc.select_next([a,b],0,None)
            vtc.on_step_finished([(chosen,1,0)])
        self.assertEqual(vtc.service["a"],vtc.service["b"])

    def test_vtc_idle_tenant_burst_shares_with_backlogged_tenants(self):
        reqs = [spec(f"{t}{i}", size, tenant_id=t) for i in range(40)
                for t, size in (("big", 4), ("small", 1))]
        reqs += [spec(f"new{i}", 1, at=2.05, tenant_id="new") for i in range(25)]
        v = simulate(reqs, replace(BASE, policy="vtc", max_num_seqs=1), Constant())
        after = sorted((t, name) for name, t in v.first_admit_s.items() if t >= 2.05)
        first = [name for _, name in after[:10]]
        for tenant in ("big", "small", "new"):
            self.assertTrue(any(name.startswith(tenant) for name in first), first)

    def test_vtc_lift_uses_running_and_waiting_and_preserves_prior_service(self):
        scheduler = Scheduler(replace(BASE, policy="vtc"))
        policy = scheduler.policy
        a,b,c = [Request(spec(t, tenant_id=t)) for t in ("a","b","c")]
        policy.on_step_finished([(a,20,0), (b,8,0)])
        scheduler.running.append(b)
        scheduler.waiting.append(a)
        policy.on_arrival(c, scheduler)
        self.assertEqual(policy.service["c"], 8)
        scheduler.waiting.clear()
        policy.on_arrival(a, scheduler)
        self.assertEqual(policy.service["a"], 20)
        scheduler.running.clear()
        policy.on_arrival(Request(spec("d", tenant_id="d")), scheduler)
        self.assertEqual(policy.service["d"], 8)

    def test_400_mixed_requests_with_real_predictor_under_half_second(self):
        reqs = workload(8)
        self.assertEqual((len(reqs),sum(r.req_class=="long" for r in reqs)),(400,80))
        predictor = model()
        start = perf_counter()
        result = simulate(reqs,EngineConfig(2048,64,1888,enable_prefix_caching=True,
                          async_scheduling=True,decode_capture_limit=64,prefill_capture_limit=128),predictor)
        self.assertLess(perf_counter()-start,.5)
        self.assertEqual(result.summary["ok"],400)
