"""纯 CPU 回归。QWEN32_TOKENIZER 指向阶段 1 已校验的分词器时也测真实模板。"""
import asyncio
import json
import os
import random
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aiohttp import web

from observer.recording import batch_fields
from observer.schema import write_row
from . import BatchSpec, CostModel
from . import bench_skew
from .evaluate import evaluate, metrics, valid_steps
from .features import CAPTURE_SIZES, features
from .model import MIXED, fit_coefficients


def row(scheduled, ms=1, **kw):
    return dict(batch_fields(scheduled, {}), step_duration_ms=ms, **kw)


class FeatureTests(unittest.TestCase):
    def test_trace_simulator_chunks_and_distribution(self):
        r = row([("x", 10, 20, 3), ("y", 2, 10, 2), ("d", 24, 8, 1)])
        spec = BatchSpec(1, 1, 2, 5, 42, 25, r["prefill_chunks"], [13, 4, 25])
        f = features(spec)
        self.assertEqual(f, features(r | {"kv_lengths": [13, 4, 25]}))
        self.assertEqual((f["num_scheduled_tokens"], f["num_active_seqs"], f["prefill_attn_area"]), (6, 3, 43))
        self.assertAlmostEqual(f["kv_tokens_p95"], 23.8)
        self.assertAlmostEqual(f["kv_skew_ratio"], 25/14)
        self.assertFalse(f["area_estimated"])
        self.assertIsNone(features(r)["kv_tokens_p95"])

    def test_legacy_estimate_uses_history(self):
        legacy = row([("old", 4096, 8192, 2048)])
        exact = features(legacy)
        del legacy["prefill_chunks"]
        approx = features(legacy)
        self.assertTrue(approx["area_estimated"])
        self.assertEqual(exact["prefill_attn_area"], approx["prefill_attn_area"])

    def test_capture_boundaries_and_limits(self):
        self.assertEqual(len(CAPTURE_SIZES), 51)
        for b, pad in ((1, 1), (3, 4), (17, 24), (255, 256), (257, 272), (512, 512), (513, 513)):
            f = features(BatchSpec(b, b, 0, 0, b*10, 10))
            self.assertEqual((f["padded_tokens"], f["graph_mode"]), (pad, "FULL" if b <= 512 else "Eager"))
        for count, cap, expected in ((128, 128, "PIECEWISE"), (129, 128, "Eager"), (8, 0, "Eager")):
            self.assertEqual(features(BatchSpec(0, 0, 1, count, count, count,
                                                prefill_capture_limit=cap))["graph_mode"], expected)
        self.assertEqual(features(BatchSpec(17, 17, 0, 0, 17, 1, decode_capture_limit=16))["graph_mode"],
                         "PIECEWISE")

    def test_inconsistent_input(self):
        r = row([("x", 10, 20, 3)])
        for change in ({"prefill_chunks": []}, {"prefill_chunks": [{"start": 20, "tokens": 3}]},
                       {"kv_lengths": [3]}, {"kv_tokens_sum": 14}, {"num_scheduled_tokens": 4},
                       {"num_decode_tokens": -1}, {"num_decode_reqs": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                features(r | change)


def synthetic_trace():
    rng = random.Random(94)
    trace = [row([("cold", 0, 8, 8)], 1e6), row([])]
    for i in range(80):
        n = rng.randint(1, 8)
        batch = [(str(j), rng.randint(10, 200), 8, 1) for j in range(n)]
        if i % 2:
            size = rng.randint(1, 540)
            start = rng.randint(0, 400)
            batch.append(("p", start, start+size, size))
        r = row(batch)
        f = features(r)
        if i % 2:
            r["step_duration_ms"] = sum(c*f[k] for k, c in zip(MIXED, (30, .4, .2, .00001, .003, 5)))
        else:
            r["step_duration_ms"] = 44 + .1*n + .002*f["kv_tokens_sum"] + .003*f["kv_tokens_max"]
        trace.append(r)
    return trace


class ModelTests(unittest.TestCase):
    def test_ridge_side_and_v2_roundtrip(self):
        t = synthetic_trace()
        for n, expected in ((127,0), (128,0), (129,1)):
            self.assertEqual(features(row([("p",0,n,n)]), prefill_ridge=128)["prefill_above_ridge"], expected)
        for r in t:
            r["step_duration_ms"] += .07 * max(0, r["num_prefill_tokens"]-128)
        m = CostModel(prefill_ridge=128, mixed_include_max=True).fit(t)
        self.assertIn("kv_tokens_max", m.coefficients["prefill_or_mixed"])
        self.assertAlmostEqual(m.coefficients["prefill_or_mixed"]["prefill_above_ridge"], .07)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"v2.json"
            m.save(path)
            saved = json.loads(path.read_text())
            self.assertEqual((saved["version"], saved["prefill_ridge"]), (2,128))
            self.assertEqual(CostModel.load(path).predict_trace(t), m.predict_trace(t))
            for bad in (None, True, -1, 1.5):
                path.write_text(json.dumps(saved | {"prefill_ridge":bad}))
                with self.assertRaises(ValueError):
                    CostModel.load(path)

    def test_continuation_slope_includes_longest_and_total_kv(self):
        from .stage3_analysis import constrained_fit
        rng = np.random.default_rng(4)
        x = rng.uniform(1, 4, size=(20, 2))
        area = rng.uniform(1, 8, size=20)
        y = x @ [2., 3.] + .5 * area
        slope = .5 + (2. + 3.) / 2048
        coefs = constrained_fit(("total", "longest"), x, y, "area", area, slope,
                                (("total",2048), ("longest",2048)))
        np.testing.assert_allclose([coefs[k] for k in ("total","longest","area")], [2.,3.,.5])

    def test_async_windows_conserve_time_and_respect_idle_and_missing_steps(self):
        from .stage4b import fit_hybrid, windows
        d, p = [("d",32,8,1)], [("p",0,256,256)]
        t = [row(batch,ms,step_id=i) for i,batch,ms in
             [(0,p,1000),(1,d,30),(2,p,2),(3,p,25),(4,[],0),(5,p,25),(8,d,7),(10,p,25)]]
        groups = list(windows(t))
        self.assertEqual([[r["step_id"] for r in w] for w in groups], [[1,2,3],[5],[8],[10]])
        self.assertEqual(sum(r["step_duration_ms"] for w in groups for r in w), 114)
        old = CostModel(architecture="hybrid").fit(synthetic_trace())
        fitted = fit_hybrid(old, [t])
        t[1]["step_duration_ms"], t[2]["step_duration_ms"] = 7, 25
        self.assertEqual(fitted.coefficients, fit_hybrid(old, [t]).coefficients)

    def test_hybrid_roundtrip_uses_active_sequences_and_kv(self):
        model = CostModel(architecture="hybrid").fit(synthetic_trace())
        self.assertEqual(set(model.coefficients["pure_decode"]), {"base", "num_active_seqs", "kv_tokens_sum"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"hybrid.json"
            model.save(path)
            restored = CostModel.load(path)
            self.assertEqual(restored.architecture, "hybrid")
            self.assertEqual(restored.predict_trace(synthetic_trace()),model.predict_trace(synthetic_trace()))

    def test_model_selection_never_reads_reserved_traces(self):
        from .baseline import HOLDOUT, fit_baseline
        traces = {k: synthetic_trace() for k in ("train-a", "train-b")}
        model, diagnostics = fit_baseline({**traces, **{k: [None] for k in HOLDOUT}})
        self.assertTrue(model.coefficients)
        for candidate in diagnostics["candidates"]:
            self.assertEqual(set(candidate["folds"]), set(traces))

    def test_recovers_coefficients_and_predicts_batchspec(self):
        t = synthetic_trace()
        model = CostModel().fit(t)
        np.testing.assert_allclose(list(model.coefficients["pure_decode"].values()), [44, .1, .002, .003])
        np.testing.assert_allclose(list(model.coefficients["prefill_or_mixed"].values()),
                                   [30, .4, .2, .00001, .003, 5])
        spec = BatchSpec(2, 2, 0, 0, 84, 52)
        self.assertAlmostEqual(model.predict_step(spec), 44 + .2 + .002*84 + .003*52)
        self.assertEqual(model.predict_trace([row([]), asdict(spec)]), [0, model.predict_step(spec)])

    def test_roundtrip_and_fresh_load(self):
        m = CostModel("padded_tokens", False).fit(synthetic_trace())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.json"
            m.save(path)
            saved = CostModel.load(path)
            self.assertEqual(saved.predict_trace(synthetic_trace()), m.predict_trace(synthetic_trace()))
            self.assertEqual(saved.explain_coefficients(), m.explain_coefficients())
            data = json.loads(path.read_text())
            data["coefficients"]["pure_decode"]["kv_tokens_sum"] = -1
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                CostModel.load(path)

    def test_constrained_solution_and_unobserved_path(self):
        x = np.array([[1., 0.], [1., 1.], [1., 2.]])
        self.assertEqual(fit_coefficients(x, np.array([3., 2., 1.]))[1], 0)
        with self.assertRaises(ValueError):
            CostModel().fit([row([])])
        with self.assertRaises(ValueError):
            CostModel().predict_step(BatchSpec(1, 1, 0, 0, 64, 64))

    def test_filter_and_split_per_trace(self):
        first = row([("c", 12, 10, 1)], 999)
        valid = [row([("d", 12, 10, 1)], 40), row([("p", 10, 20, 4)], 90)]
        t = [row([]), first, valid[0], row([]), valid[1]]
        self.assertEqual(list(valid_steps(t)), valid)
        m = CostModel().fit(synthetic_trace())
        scores = evaluate(m, t, t)
        self.assertEqual([s["steps"] for s in scores.values()], [4, 2, 2])
        self.assertEqual(scores["all"], metrics([40,90]*2, m.predict_trace(valid)*2))
        self.assertIsNone(evaluate(m, [first])["all"]["mape_pct"])

    def test_all_six_metrics_and_validation(self):
        measured = metrics([10, 30], [15, 21])
        for k, v in dict(mape_pct=40, mdape_pct=40, wape_pct=35, mae_ms=7,
                         p90_ape_pct=48, total_bias_pct=-10).items():
            self.assertAlmostEqual(measured[k], v)
        for t, p in (([10], []), ([0], [10]), ([10], [float("nan")])):
            with self.assertRaises(ValueError):
                metrics(t, p)
        with self.assertRaises(ValueError):
            list(valid_steps([row([("bad", 0, 1, 1)], 0)]))


def fake_encode(messages):
    return [0] * (len(messages[0]["content"]) + 9)


def measured_rows(lengths, steps=30, chunk_size=8192):
    rows = []
    for name, length in lengths.items():
        for start in range(0, length, chunk_size):
            rows.append(row([(name, start, length, min(length-start, chunk_size))]))
    for n in range(steps):
        rows.append(row([(name, length+n, length, 1) for name, length in lengths.items()], 50+n))
    for i, r in enumerate(rows):
        r.update(step_id=i, finished_reqs_count=0, preempted_reqs=[], prefix_cached_tokens_admitted=0)
    return rows


class BenchTests(unittest.TestCase):
    def test_refinement_preserves_exact_kv_total(self):
        for case, lengths in bench_skew.CASES.items():
            if "peak" in case:
                self.assertEqual(sum(lengths), 16384 if case.startswith("A1") else 32768)
                self.assertEqual(max(lengths), int(case.split("peak")[1]))

    def test_replay_validates_prompt_coverage_with_preemption(self):
        from .replay import verify
        expected = dict(id="r",input_tokens=4,request=dict(max_completion_tokens=32))
        received = dict(id="r",input_tokens=4,output_tokens=32,error=None,finish_reason="length")
        rows = [row([("r",0,4,4)]),row([("r",2,4,2)]),row([("r",4,4,1)])]
        for i,r in enumerate(rows):
            r.update(step_id=i, ts_wall_s=100+i,ts_mono_s=i,schedule_ms=0,num_running_reqs=1,
                     num_waiting_reqs=0,kv_blocks_used=1,kv_blocks_total=2,kv_usage_perc=.5,
                     prefix_cached_tokens_admitted=0,finished_reqs_count=int(i==2),preempted_reqs=[],
                     admissions=[dict(req_id="r",admitted_s=100)] if i==0 else [],recomputed_tokens=2 if i==1 else 0)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            (out/"client").mkdir()
            (out/"inputs.jsonl").write_text(json.dumps(expected)+"\n")
            (out/"client/rate_recorded.jsonl").write_text(json.dumps(received)+"\n")
            for counts_as_recompute in (True,False):
                rows[1]["recomputed_tokens"]=2 if counts_as_recompute else 0
                (out/"iterations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
                if counts_as_recompute:
                    verify(out)
                else:
                    with self.assertRaises(ValueError):
                        verify(out)

    def test_matrix_and_determinism(self):
        for case, lengths in bench_skew.CASES.items():
            reqs = bench_skew.requests_for(case, "one", "qwen", fake_encode)
            self.assertEqual(reqs, bench_skew.requests_for(case, "one", "qwen", fake_encode))
            self.assertEqual([len(fake_encode(r["messages"])) for r in reqs], lengths)
            self.assertEqual(len({r["cache_salt"] for r in reqs}), len(lengths))
            self.assertTrue(all(r["temperature"] == 0 and r["ignore_eos"] and r["max_completion_tokens"] == 32
                                for r in reqs))
        self.assertNotEqual(reqs[0]["cache_salt"],
                            bench_skew.requests_for(case, "two", "qwen", fake_encode)[0]["cache_salt"])
        self.assertEqual(bench_skew.CASES["B-b17"], [256]*17)
        self.assertEqual(bench_skew.CASES["A2-skew"], [24576] + [1170]*7)

    @unittest.skipUnless(os.environ.get("QWEN32_TOKENIZER"), "需指定 Qwen3-32B 本地分词器")
    def test_real_tokenizer_every_case(self):
        _, encode = bench_skew.chat_encoder(Path(os.environ["QWEN32_TOKENIZER"]))
        for case, lengths in bench_skew.CASES.items():
            reqs = bench_skew.requests_for(case, "tokenizer", "qwen", encode)
            self.assertEqual([len(encode(r["messages"])) for r in reqs], lengths)

    def test_clean_window_and_chunk_contract(self):
        lengths = {"r": 8192}
        rows = measured_rows(lengths, chunk_size=2048)
        got = bench_skew.summarize("C-chunks", lengths, rows)
        self.assertEqual((got["steady_steps"], got["median_ms"], got["first_step"]), (30, 64.5, 4))
        for case, bad in (("C-chunks", measured_rows(lengths)), ("C-cold-8192", rows),
                          ("C-chunks", rows[:17] + rows[19:]), ("C-chunks", rows[:12]),
                          ("C-chunks", [rows[0] | {"prefix_cached_tokens_admitted": 1}, *rows[1:]])):
            with self.subTest(case=case), self.assertRaises(ValueError):
                bench_skew.summarize(case, lengths, bad)
        alien = [r | {"decode_req_ids": ["old"]} if r["num_decode_reqs"] else r for r in rows]
        with self.assertRaises(ValueError):
            bench_skew.summarize("C-chunks", lengths, alien)


class LocalHttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_http_usage_trace_and_saved_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root/"server.jsonl"
            trace.write_text("旧 trace，测量必须跳过此行\n")
            waiting = asyncio.Event()
            lengths = {}

            async def reply(request):
                body = await request.json()
                n = len(fake_encode(body["messages"]))
                lengths[body["request_id"]] = n
                if len(lengths) == 4:
                    with trace.open("a") as stream:
                        for r in measured_rows(lengths):
                            write_row(stream, dict(r, ts_wall_s=100, ts_mono_s=1, schedule_ms=0,
                                num_running_reqs=r["num_scheduled_reqs"], num_waiting_reqs=0,
                                kv_blocks_used=1, kv_blocks_total=2, kv_usage_perc=.5))
                    waiting.set()
                await asyncio.wait_for(waiting.wait(), 5)
                return web.json_response(dict(choices=[dict(finish_reason="length")],
                                              usage=dict(prompt_tokens=n, completion_tokens=32)))

            app = web.Application()
            app.router.add_post("/v1/chat/completions", reply)
            runner = web.AppRunner(app)
            await runner.setup()
            self.addAsyncCleanup(runner.cleanup)
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}"
            with patch.object(bench_skew, "chat_encoder", return_value=(None, fake_encode)):
                dest = await bench_skew.run("B-b4", root, "qwen", url, trace, root)
            self.assertEqual(json.loads((dest/"summary.json").read_text())["steady_steps"], 30)
            self.assertEqual(len(json.loads((dest/"responses.json").read_text())), 4)
