import unittest
from dataclasses import replace

from . import EPPConfig, EngineConfig, RequestSpec, ShedRule, simulate, simulate_cluster
from .cluster import Replica, pick, scores
from .policies import PriorityPolicy
from .scheduler import Scheduler
from .test_simulator import BASE, Constant, spec
from .types import Request


class PriorityTests(unittest.TestCase):
    def test_waiting_priority_arrival_and_id(self):
        q = [Request(spec(name, at=t, priority=p)) for name, t, p in
             (("b", 1, -10), ("z", 0, 0), ("a", 1, -10), ("x", 0, -10))]
        policy = PriorityPolicy()
        order = []
        while q:
            r = policy.select_next(q, 2, None)
            q.remove(r)
            order.append(r.spec.req_id)
        self.assertEqual(order, ["x", "a", "b", "z"])
        for bad in (True, .5):
            with self.assertRaises(ValueError):
                spec("x", priority=bad)

    def test_equal_priority_fcfs(self):
        reqs = [spec(str(i), n=3, out=4, at=i * .01) for i in range(5)]
        cfg = replace(BASE, max_num_seqs=1)
        self.assertEqual(simulate(reqs, cfg, Constant()).records,
                         simulate(reqs, replace(cfg, policy="priority"), Constant()).records)

    def test_undo_earlier_victim_restores_budget(self):
        # 第一个低优先级 decode 在已有页内；第二个要扩页。回收其预算后第三个仍可推进。
        s = Scheduler(EngineConfig(2, 3, 4, block_size=4, policy="priority"))
        low, high, tail = [Request(spec(k, n=n, out=3, priority=p)) for k, n, p in
                           (("low", 2, 10), ("high", 4, -10), ("tail", 2, -5))]
        for r in (low, high, tail):
            s.running.append(r)
            self.assertTrue(s.pool.allocate(r, r.spec.input_tokens))
            r.computed = r.spec.input_tokens
            r.token_s.append(.1)
        plan = s.schedule(.1)
        self.assertEqual(plan.allocations, [(high, 4, 1), (tail, 2, 1)])
        self.assertEqual((plan.preempted, plan.lost, low.lost_until, low.computed, s.waiting),
                         (["low"], 2, 2, 0, [low]))

    def test_canceled_prefill_block_never_hits(self):
        s = Scheduler(EngineConfig(2, 2, 3, block_size=4, enable_prefix_caching=True, policy="priority"))
        low = Request(spec("low", n=4, out=3, prefix_tokens=4, priority=10))
        high = Request(spec("high", n=4, out=3, priority=-10))
        for r, computed in [(low, 3), (high, 4)]:
            s.pool.prepare(r)
            self.assertTrue(s.pool.allocate(r, computed))
            s.running.append(r)
            r.computed = computed
        high.token_s.append(0.)
        plan = s.schedule(.1)
        self.assertEqual(plan.preempted, ["low"])
        reader = Request(spec("reader", n=5, prefix_tokens=4))
        s.pool.prepare(reader)
        self.assertFalse(s.pool.lookup(reader))

    def test_self_preemption_advances_following_request(self):
        s = Scheduler(EngineConfig(2, 2, 3, block_size=2, policy="priority"))
        for r in [Request(spec("low", priority=10, out=3)), Request(spec("high", priority=-10, out=3))]:
            s.running.append(r)
            self.assertTrue(s.pool.allocate(r, 2))
            r.computed = 2
            r.token_s.append(0.)
        plan = s.schedule(.1)
        self.assertEqual([r.spec.req_id for r, _, _ in plan.allocations], ["high"])
        self.assertEqual(plan.preempted, ["low"])


class ClusterTests(unittest.TestCase):
    def test_single_replica_invariant(self):
        rows = [spec("later", n=4, at=2, out=2, req_class="long", prefix_tokens=2),
                spec("first", n=2, out=4, req_class="short", prefix_tokens=2),
                spec("second", n=2, at=.05, out=3, req_class="short", prefix_tokens=2)]
        for async_mode in (False, True):
            for arch in ("dense", "hybrid"):
                for caching in (False, True):
                    cfg = replace(BASE, architecture=arch, hybrid_align_tokens=2, async_scheduling=async_mode,
                                  measurement_duration_s=5, enable_prefix_caching=caching)
                    old = simulate(rows, cfg, Constant(), record_steps=True)
                    new = simulate_cluster(rows, cfg, Constant(), 1, EPPConfig(propagate_priority=False),
                                           record_steps=True)
                    self.assertEqual(old.steps, new.steps)
                    self.assertEqual(old.first_admit_s, new.first_admit_s)
                    for a, b in zip(old.records, new.records):
                        self.assertEqual(a, {k: b[k] for k in a})
                    for k, v in old.summary.items():
                        if k != "sim_wall_ms":
                            self.assertEqual(v, new.summary[k], k)

    def test_hand_calculated_scorers_and_ties(self):
        metrics = [(2, 4, .25), (6, 0, .50), (4, 2, 0.)]
        expected = ([.5, 0., 1.], [1., 0., .5], [.75, .5, 1.], [0., 1., .5])
        zero = EPPConfig(w_prefix=0, w_queue=0, w_kv=0, w_running=0, match_length_scale_tokens=8)
        for key, values in zip(("w_prefix", "w_queue", "w_kv", "w_running"), expected):
            self.assertEqual(scores(replace(zero, **{key: 1}), metrics, [2, 0, 4], 4, 2), values)
        cfg = replace(zero, w_prefix=1, match_length_weight=.5)
        self.assertEqual(scores(cfg, metrics, [2, 0, 4], 4, 2), [.375, 0., 1.])
        self.assertEqual(scores(EPPConfig(w_running=1), [(1, 2, .25)]*2, [0, 0], 0, 2), [4.5]*2)
        self.assertEqual([pick([2., 1., 2.-1e-10], i) for i in range(3)], [0, 2, 2])

    def test_lru_evicts_independently_of_resident_kv(self):
        rep = Replica(replace(BASE, enable_prefix_caching=True))
        req = Request(spec("a", n=5, prefix_tokens=4))
        pool = rep.scheduler.pool
        pool.prepare(req)
        keys = req.keys[:2]
        rep.remember(keys, 2)
        self.assertEqual((rep.matched(req, keys, "approx_lru"), rep.matched(req, keys, "exact_kv")), (2, 0))
        self.assertTrue(pool.allocate(req, 5))
        pool.free(req)
        rep.remember([("other",)], 2)
        self.assertEqual((rep.matched(req, keys, "approx_lru"), rep.matched(req, keys, "exact_kv")), (0, 2))
        rows = [spec(str(i), n=5, prefix_tokens=4) for i in range(3)]
        cfg = EPPConfig(w_queue=0, w_kv=0)
        def targets(source):
            return [r["replica_id"] for r in simulate_cluster(rows, replace(BASE, enable_prefix_caching=True),
                    Constant(), 2, replace(cfg, prefix_source=source)).records]
        self.assertEqual(targets("approx_lru"), [0, 0, 0])
        self.assertEqual(targets("exact_kv"), [0, 1, 0])

    def test_stale_metrics_live_inflight_and_completion_order(self):
        rows = [spec("c", req_class="chat"), spec("b", req_class="batch"), spec("b2", at=.1, req_class="batch")]
        def run(rule, interval):
            cfg = EPPConfig(shed_enabled=True, max_concurrency=1, metrics_scrape_interval_s=interval, shed_rules=(rule,))
            return simulate_cluster(rows, BASE, Constant(), 1, cfg)
        rule = ShedRule("batch", -1, waiting_queue_threshold=1)
        self.assertEqual(run(rule, 0).summary["shed_count"], 1)
        self.assertEqual(run(rule, 1).summary["shed_count"], 0)
        live = run(ShedRule("batch", -1, concurrency_saturation_threshold=1.), 1)
        self.assertEqual([r["error"] for r in live.records], [None, "shed:ResourceExhausted", None])
        self.assertEqual([r["priority"] for r in live.records], [-10, None, 10])
        self.assertEqual(live.summary["per_replica"][0]["accepted"], 2)

    def test_all_shed_and_class_slos(self):
        rows = [spec("c", out=3, req_class="chat"), spec("b", req_class="batch")]
        cfg = EPPConfig(shed_enabled=True, shed_rules=(ShedRule("batch", -1, waiting_queue_threshold=0),))
        m = simulate_cluster(rows, BASE, Constant(), 2, cfg, class_slos={"chat": (150, 110)}).summary
        self.assertEqual((m["chat_admit_rate"], m["batch_shed_rate"], m["batch_shed"]), (1., 1., 1))
        for key in ("admit_rate", "requests_s", "output_tokens_s", "goodput_rps"):
            self.assertEqual(m["batch_" + key], 0.)
        for key in ("ttft_ms_p99", "tbt_ms_p99", "e2e_ms_p99"):
            self.assertIsNone(m["batch_" + key])
        self.assertGreater(m["chat_goodput_rps"], 0)
        self.assertEqual(m["goodput_rps"], 0)
        self.assertEqual(m["scheduled_tokens"], 4)

    def test_gateway_moves_only_client_output(self):
        reqs = [spec("a", n=3, out=4), spec("b", n=2, out=2, at=.24)]
        a, b = [simulate_cluster(reqs, BASE, Constant(), 1, EPPConfig(gateway_overhead_ms=ms),
                                 record_steps=True) for ms in (0, 125)]
        self.assertEqual((a.first_admit_s, a.steps), (b.first_admit_s, b.steps))
        for old, new in zip(a.records, b.records):
            self.assertEqual(old["send_s"], new["send_s"])
            self.assertEqual([t+.125 for t in old["token_s"]], new["token_s"])
            self.assertEqual((new["first_s"], new["end_s"]), (new["token_s"][0], new["token_s"][-1]))
        for key in ("ttft_ms_p99", "e2e_ms_p99", "tbt_ms_p99", "tpot_ms_p99"):
            self.assertAlmostEqual(b.summary[key]-a.summary[key], 125 if key.startswith(("ttft", "e2e")) else 0)
        for key in ("tbt_ms_p99", "tpot_ms_p99"):
            self.assertEqual(a.summary[key], b.summary[key])
        for patch in (dict(gateway_overhead_ms=-1), dict(gateway_overhead_ms=float("nan")),
                      dict(nixl_ctrl_ms=float("inf")), dict(nixl_bw_gb_s=0), dict(kv_bytes_per_token=True)):
            with self.assertRaises(ValueError):
                EPPConfig(**patch)

    def test_pd_prefill_transfer_and_pure_decode(self):
        cfg = EPPConfig(mode="disaggregated", prefill_replicas=1, decode_replicas=1)
        for asynchronous in (True, False):
            for out in (1, 5):
                engine = replace(BASE, async_scheduling=asynchronous, enable_prefix_caching=True)
                req = spec("x", n=7, out=out, at=.25)
                res = simulate_cluster([req], engine, Constant(), 2, cfg, record_steps=True,
                                       decode_engine_config=replace(engine, max_num_batched_tokens=1))
                agg = simulate_cluster([req], engine, Constant(), 1)
                row, = res.records
                tax = cfg.nixl_ctrl_ms + req.input_tokens*cfg.kv_bytes_per_token/1e6/cfg.nixl_bw_gb_s
                self.assertAlmostEqual((row["first_s"]-agg.records[0]["first_s"])*1000, tax)
                self.assertEqual(len(row["token_s"]), out)
                self.assertEqual(res.summary["pd_transfer_ms_p99"], tax)
                p, d = res.steps_by_replica
                self.assertEqual(sum(s.num_prefill_tokens for s in p), req.input_tokens)
                self.assertTrue(all(s.num_decode_tokens == 1 and s.num_prefill_tokens == 0 for s in d))
                self.assertEqual(len(d), out-1)
                if d:
                    self.assertEqual(d[0].kv_tokens_sum, req.input_tokens+1)
                    self.assertEqual(d[0].start_s, row["first_s"])
                self.assertEqual(res.summary["per_decode_replica"][0]["prefix_cache_queries"], 0)

    def test_flow_fifo_before_engine_priority(self):
        reqs = [spec("batch", out=2, req_class="batch"), spec("late-batch", at=.01, req_class="batch"),
                spec("chat", at=.02, req_class="chat")]
        r = simulate_cluster(reqs, replace(BASE, policy="priority"), Constant(), 1,
                             EPPConfig(flow_control=True, max_concurrency=1))
        a, b, c = r.records
        self.assertEqual((b["dispatch_s"], c["dispatch_s"]), (a["end_s"], b["end_s"]))

    def test_config_and_fallbacks(self):
        with self.assertRaises(ValueError):
            EPPConfig(mode="disaggregated", prefill_replicas=0, decode_replicas=1)
        with self.assertRaises(ValueError):
            simulate_cluster([], BASE, Constant(), 3, EPPConfig(mode="disaggregated", prefill_replicas=1,
                                                               decode_replicas=1))
        with self.assertRaises(ValueError):
            EPPConfig(mode="disaggregated")
        with self.assertRaises(ValueError):
            simulate_cluster([], BASE, Constant(), 0)
        cfg = EPPConfig()
        self.assertEqual([cfg.classify(RequestSpec("x", 0, n, 1)) for n in (512, 513, 2047, 2048)],
                         ["chat", "agent", "agent", "batch"])
        for patch in (dict(metrics_scrape_interval_s=-1), dict(match_length_weight=2), dict(max_concurrency=True)):
            with self.assertRaises(ValueError):
                replace(cfg, **patch)
