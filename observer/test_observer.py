"""纯离线测试；小型引擎快照、SSE 收包时钟和 PNG 均在临时目录中生成。"""
import csv
import importlib
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.image as mpimg
from bench.benchmark import summarize
from . import analyze, plot, study, workloads
from .recording import IterationRecorder, batch_fields
from .schema import iterations, objects, validate_step, write_row

EPOCH = 1_790_000_000


def fields(batch, used=1, cached=0, admissions=(), preempted=()):
    return dict(batch_fields(batch, {}), kv_blocks_used=used, kv_blocks_total=100, kv_usage_perc=used / 100,
                num_running_reqs=len(batch), num_waiting_reqs=1, finished_reqs_count=0,
                prefix_cached_tokens_admitted=cached, admissions=list(admissions), preempted_reqs=list(preempted))


def write_lines(path, rows):
    with path.open("w") as f:
        for row in rows:
            write_row(f, row)


def fixture(folder, cache=True):
    folder.mkdir()
    path = folder / "iterations.jsonl"
    recorder = IterationRecorder(path)
    def step(start, end, row):
        recorder.complete(row, started=100 + start, scheduled=100 + start + .001, ended=100 + end, wall=EPOCH + end)
    step(-2, -1, fields([("warm", 0, 64, 64)]))
    step(.9, 1, fields([("s", 0, 256, 256)], admissions=[
        dict(req_id="s", admitted_s=EPOCH + .9, enqueued_s=EPOCH + .85)]))
    step(.99, 1.1, fields([("s", 256, 256, 1)]))
    cached = 64 if cache else 0
    step(1.09, 2.6, fields([("l", cached, 4096, 4096 - cached), ("s", 257, 256, 1)], 98, cached,
                           [dict(req_id="l", admitted_s=EPOCH + 1.09, enqueued_s=EPOCH + 1.04)]))
    step(2.59, 2.71, fields([("s", 258, 256, 1), ("l", 4096, 4096, 1)]))
    recorder.close()
    def client(index, name, send, tokens, prompt):
        return dict(index=index, id=name, planned_s=send - .001, send_s=send, first_s=tokens[0],
                    token_ids=list(range(len(tokens))), token_s=tokens, input_tokens=prompt,
                    output_tokens=len(tokens), end_s=tokens[-1] + .01, error=None)
    rows = [client(1, "l", 1.02, [2.61, 2.72], 4096),
            client(0, "s", .8, [1.01, 1.11, 1.11, 2.61, 2.72], 256)]
    write_lines(folder / "rate_4.jsonl", rows)
    summary = dict(summarize(rows, 20), rate="4", epoch_at_zero=EPOCH, start_s=0)
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, summary.keys())
        writer.writeheader()
        writer.writerow(summary)
    write_lines(folder / "rate_4_metrics.jsonl", [
        dict(time_s=t, values=dict(prefix_cache_hits_total=h, prefix_cache_queries_total=q, num_preemptions_total=0))
        for t, h, q in ((0, 123, 456), (20, 123 + cached, 456 + (4352 if cache else 0)))])
    write_lines(folder / "dataset.jsonl", [dict(id=r["id"], input_tokens=r["input_tokens"],
                reusable_tokens=64 if r["id"] == "l" else 0, request=dict(max_completion_tokens=r["output_tokens"]))
                for r in reversed(rows)])
    return path


class ObserverTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.client = self.root / "raw"
        self.trace = fixture(self.client)

    def test_batch_crosses_prompt_and_counts_context_and_replay(self):
        row = batch_fields([("a", 60, 64, 10), ("b", 100, 96, 1)], {"a": 68})
        self.assertEqual([row[k] for k in ("num_prefill_reqs", "num_decode_reqs", "num_prefill_tokens",
                         "num_decode_tokens", "kv_tokens_sum", "kv_tokens_max", "recomputed_tokens")],
                         [1, 1, 4, 7, 171, 101, 8])
        self.assertEqual(row["decode_req_ids"], ["b"])
        self.assertEqual(row["prefill_chunks"], [dict(req_id="a", start=60, tokens=4)])
        self.assertEqual(batch_fields([("a", 68, 64, 1)], {"a": 68})["recomputed_tokens"], 0)

    def test_clock_excludes_idle_and_pipeline_overlap(self):
        rows = list(iterations(self.trace))
        self.assertAlmostEqual(rows[1]["step_duration_ms"], 100)
        self.assertAlmostEqual(rows[3]["step_duration_ms"], 1500)
        self.assertAlmostEqual(rows[3]["schedule_ms"], 1)
        with self.assertRaises(FileExistsError):
            IterationRecorder(self.trace)

    def test_schema_rejects_corruption(self):
        rows = list(iterations(self.trace))
        for bad in (dict(kv_blocks_used=101), dict(num_scheduled_tokens=11), dict(kv_usage_perc=1),
                    dict(ts_wall_s=float("nan")), dict(num_waiting_reqs=True),
                    dict(preempted_reqs=[{"req_id": "r", "computed_tokens_lost": 12}])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_step(rows[-1] | bad)
        write_lines(self.trace, rows[:1] + rows[2:])
        with self.assertRaisesRegex(ValueError, "jsonl:2"):
            list(iterations(self.trace))
        self.trace.write_text('{"step_id":')
        with self.assertRaisesRegex(ValueError, "jsonl:1"):
            list(iterations(self.trace))

    def test_trace_merge_uses_epoch_and_same_decode_request(self):
        out = self.root / "analysis"
        client_path = self.client / "requests.jsonl"
        (self.client / "rate_4.jsonl").rename(client_path)
        result = analyze.analyze(client_path, "4", self.trace, out, self.client / "dataset.jsonl")
        rows = list(objects(out / "requests.jsonl"))
        self.assertEqual([r["id"] for r in rows], ["s", "l"])
        self.assertAlmostEqual(rows[0]["arrival_s"], EPOCH + .8)
        self.assertAlmostEqual(rows[0]["queue_ms"], 50, places=3)
        self.assertAlmostEqual(rows[0]["send_to_admit_ms"], 100, places=3)
        self.assertAlmostEqual(rows[0]["tpot_ms"], 430)
        self.assertEqual(result["active_steps"], 4)
        self.assertEqual(result["alignment"]["matched"], 4)
        self.assertEqual(result["alignment"]["request_matched"], 4)
        self.assertEqual(result["alignment"]["zero_itls"], 1)
        peak = result["top_stalls"][0]
        self.assertEqual((peak["step_id"], peak["num_prefill_tokens"], peak["num_decode_tokens"]), (3, 4032, 1))
        self.assertAlmostEqual(peak["itl_ms"], 1500)
        self.assertEqual(result["step_types"]["with_prefill"]["fraction"], .5)
        self.assertAlmostEqual(result["admitted_hit_fraction"], 64 / 4352)
        self.assertEqual(result["admitted_hit_fraction"], result["counter_hit_fraction"])
        self.assertEqual(result["theory_fraction"], result["counter_hit_fraction"])

    def test_no_false_match_across_gaps_or_other_requests(self):
        rows = list(iterations(self.trace))
        ends = [r["ts_wall_s"] for r in rows]
        for a, b, req_id in ((.2, .3, "s"), (1.2, 1.3, "l"), (1.2, 1.2, "s")):
            self.assertEqual(analyze.overlap_match(rows, ends, EPOCH + a, EPOCH + b, req_id), (None, 0))
        raw, epoch, _, _, _ = analyze.bench_inputs(self.client, "4")
        for row in rows:
            row.pop("decode_req_ids")
            row.pop("admissions")
        reqs, gaps = analyze.merge_requests(raw, epoch, rows)
        self.assertTrue(all(r["queue_ms"] is None for r in reqs))
        self.assertEqual({g["match"] for g in gaps}, {"time", None})

    def test_prefill_can_block_an_unscheduled_decoder(self):
        raw, epoch, _, _, _ = analyze.bench_inputs(self.client, "4")
        rows = list(iterations(self.trace))
        rows[3].update(batch_fields([("l", 64, 4096, 4032)], {}))
        _, gaps = analyze.merge_requests(raw, epoch, rows)
        stall = max(gaps, key=lambda r: r["itl_ms"])
        self.assertEqual((stall["wall_step_id"], stall["wall_prefill_tokens"], stall["wall_decode_tokens"]),
                         (3, 4032, 0))
        self.assertNotEqual(stall["step_id"], stall["wall_step_id"])
        self.assertGreater(stall["wall_overlap_ms"], 1400)
        self.assertLess(stall["overlap_ms"], 20)

    def test_preempted_tokens_and_time_are_distinct(self):
        rows = list(iterations(self.trace))[1:]
        event = dict(req_id="victim", computed_tokens_lost=100, freed_blocks=2)
        rows[0].update(preempted_reqs=[event], recomputed_tokens=64)
        rows[2].update(preempted_reqs=[event])
        result = analyze.step_stats(rows)
        self.assertEqual((result["preemptions"], result["affected_requests"], result["preemption_histogram"]),
                         (2, 1, {2: 1}))
        self.assertEqual((result["computed_tokens_lost"], result["recomputed_tokens"]), (200, 64))
        self.assertAlmostEqual(result["lost_fraction"], 200 / result["scheduled_tokens"])
        self.assertAlmostEqual(result["estimated_extra_steps"], .25)
        self.assertAlmostEqual(result["estimated_extra_ms"], 25)
        del rows[1]["recomputed_tokens"]
        self.assertIsNone(analyze.step_stats(rows)["estimated_time_fraction"])

    def test_rejects_partial_run_clock_mismatch_and_counter_reset(self):
        with self.assertRaisesRegex(ValueError, "测量窗口"):
            analyze.analyze(self.client, "4", self.shifted_trace(), self.root / "unused")
        counters = self.client / "rate_4_metrics.jsonl"
        write_lines(counters, reversed(list(objects(counters))))
        with self.assertRaisesRegex(ValueError, "计数器"):
            analyze.bench_inputs(self.client, "4")
        rows_path = self.client / "rate_4.jsonl"
        write_lines(rows_path, list(objects(rows_path))[:1])
        with self.assertRaisesRegex(ValueError, "数量"):
            analyze.bench_inputs(self.client, "4")

    def shifted_trace(self):
        path = self.root / "shifted"
        write_lines(path, (dict(r, ts_wall_s=r["ts_wall_s"] + 3600) for r in iterations(self.trace)))
        return path

    def test_plot_chain_and_cache_off_denominator(self):
        off = self.root / "raw-off"
        trace_off = fixture(off, False)
        for mode, client, trace in (("off", off, trace_off), ("on", self.client, self.trace)):
            first = self.root / f"{mode}-0"
            analyze.analyze(client, "4", trace, first, client / "dataset.jsonl")
            for suffix in ("50", "80", "95", "minecraft"):
                shutil.copytree(first, self.root / f"{mode}-{suffix}")
        target = self.root / "fig"
        plot.sarathi(self.root / "off-0", self.root / "on-0", target)
        plot.preemption([self.root / "on-0"], target)
        table = plot.prefix(self.root, target)
        self.assertEqual(len(table), 5)
        self.assertEqual(table[0]["prefill_saved"], 64)
        self.assertIsNone(table[0]["counter_off"])
        for name in ("sarathi_timeline", "preemption_timeline", "prefix_cache_comparison"):
            image = mpimg.imread(target / (name + ".png"))
            self.assertGreater(min(image.shape[:2]), 500)
            self.assertGreater(image.std(), .05)

    def test_study_evidence_retains_queue_and_cost_inputs(self):
        out = self.root / "evidence"
        analyze.analyze(self.client, "4", self.trace, out)
        self.assertEqual(study.stalls(out)["representative"]["step_id"], 3)
        self.assertAlmostEqual(study.stalls(out)["tail_ttft"][0]["queue_ms"], 50, places=3)
        self.assertEqual(study.pressure(out)["preemptions"], [])
        groups = study.costs(list(iterations(self.trace)))
        self.assertIsNone(groups["decode_only"]["pearson"]["num_prefill_tokens"])
        self.assertGreater(groups["all"]["pearson"]["num_prefill_tokens"], 0)

    def test_overhead_shows_tail_and_rejects_different_workload(self):
        other = self.root / "other"
        fixture(other)
        gate = analyze.overhead(self.client, other, "4")
        self.assertTrue(gate["within_5pct"])
        self.assertEqual(gate["delta_pct"]["ttft_ms_p99"], 0)
        rows = list(objects(other / "rate_4.jsonl"))
        rows[0]["id"] = "different"
        write_lines(other / "rate_4.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "对照组"):
            analyze.overhead(self.client, other, "4")

    def test_plugin_calls_async_parent_and_pairs_overlapping_outputs(self):
        class AsyncParent:
            requests = {}
            scheduler_config = types.SimpleNamespace(async_scheduling=True, max_num_seqs=64, max_num_batched_tokens=512)
            def schedule(self, seq):
                return [seq]

            def update_from_output(self, output, result):
                return (output, result)

        mod = types.ModuleType("vllm.v1.core.sched.async_scheduler")
        mod.AsyncScheduler = AsyncParent
        output = self.root / "plugin.jsonl"
        with patch.dict(sys.modules, {mod.__name__: mod}), patch.dict(os.environ, OBSERVER_ITERATIONS=str(output)):
            plugin = importlib.import_module("observer.plugin")
            self.addCleanup(sys.modules.pop, "observer.plugin", None)
            class Fake(plugin.ObserverScheduler):
                def capture_schedule(self, seq):
                    value = AsyncParent.schedule(self, seq)
                    return value, fields([(seq, 1, 1, 1)])
            engine = Fake()
            a, b = engine.schedule("a"), engine.schedule("b")
            self.assertEqual(engine.update_from_output(a, "done"), (a, "done"))
            engine.update_from_output(b, "done")
            engine.trace.close()
        self.assertEqual([r["decode_req_ids"] for r in iterations(output)], [["a"], ["b"]])

    def test_real_adapter_hooks_recover_pre_schedule_state_and_reclaimed_blocks(self):
        class Parent:
            scheduler_config = types.SimpleNamespace(async_scheduling=True, max_num_seqs=64, max_num_batched_tokens=512)

            def __init__(self):
                self.requests = {}
                self.free = 91
                pool = types.SimpleNamespace(num_gpu_blocks=101, get_num_free_blocks=lambda: self.free)
                self.kv_cache_manager = types.SimpleNamespace(block_pool=pool)

            def add_request(self, req):
                self.requests[req.request_id] = req

            def schedule(self, req, computed, count):
                new = types.SimpleNamespace(req_id=req.request_id, num_computed_tokens=computed)
                req.num_computed_tokens = computed + count
                return types.SimpleNamespace(scheduled_new_reqs=[new], num_scheduled_tokens={req.request_id: count})

            def get_request_counts(self):
                return 1, 0

            def _preempt_request(self, req, timestamp, drop):
                self.free += 2
                req.num_computed_tokens = 0

            def _free_request(self, req, delay):
                self.requests.pop(req.request_id)

            def update_from_output(self, output, done):
                if done:
                    self._free_request(next(iter(self.requests.values())))
                return done

        module = types.ModuleType("vllm.v1.core.sched.async_scheduler")
        module.AsyncScheduler = Parent
        target = self.root / "hook.jsonl"
        with patch.dict(sys.modules, {module.__name__: module}), patch.dict(os.environ, OBSERVER_ITERATIONS=str(target)):
            cls = importlib.import_module("observer.plugin").ObserverScheduler
            self.addCleanup(sys.modules.pop, "observer.plugin", None)
            engine = cls()
            req = types.SimpleNamespace(request_id="chatcmpl-r-a1b2c3d4", num_prompt_tokens=96, num_in_flight_tokens=1)
            engine.add_request(req)
            engine.update_from_output(engine.schedule(req, 64, 32), False)
            engine._preempt_request(req, 0)
            engine.update_from_output(engine.schedule(req, 64, 33), True)
            engine.trace.close()
        first, second = list(iterations(target))
        self.assertEqual((first["num_prefill_tokens"], first["kv_tokens_sum"], first["prefix_cached_tokens_admitted"]),
                         (32, 96, 64))
        self.assertEqual(first["admissions"][0]["req_id"], "r")
        self.assertEqual(second["finished_reqs_count"], 1)
        self.assertEqual((second["preempted_reqs"][0]["freed_blocks"], second["preempted_reqs"][0]["computed_tokens_lost"]),
                         (2, 96))
        self.assertEqual((second["recomputed_tokens"], second["prefix_cached_tokens_admitted"]), (32, 0))
        self.assertEqual(second["resumptions"], [dict(req_id="r", reused_tokens=64)])

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "bench/datasets/minecraft_agent.jsonl").is_file(), "requires full historical experiment archive")
    def test_frozen_datasets_and_salts(self):
        prefix = list(objects(workloads.ROOT / "observer/datasets/prefix_bench.jsonl"))
        self.assertEqual(len({r["id"] for r in prefix}), 240)
        for group in workloads.GROUPS:
            rows = [r for r in prefix if r["group"] == str(group)]
            self.assertEqual(len(rows), 60)
            self.assertEqual({r["input_tokens"] for r in rows}, {4096})
            self.assertEqual([r["reusable_tokens"] for r in rows], [0] + [4096 * group // 100 // 64 * 64] * 59)
        salts = {}
        for case in ("50", "80", "mixed", "long", "stress"):
            target = self.root / case
            workloads.prepare(case, "trial", target)
            data = list(objects(target))
            salts[case] = {r["request"]["cache_salt"] for r in data}
            self.assertEqual(len(salts[case]), 1 if case.isdigit() else len(data))
            self.assertTrue(all(r["request"]["request_id"] == r["id"] for r in data))
            self.assertTrue(all(r["request"]["ignore_eos"] and r["request"]["temperature"] == 0 for r in data))
            if case == "stress":
                self.assertEqual({r["request"]["max_completion_tokens"] for r in data}, {512})
        self.assertFalse(salts["50"] & salts["80"])

    @unittest.skipUnless(os.environ.get("QWEN32_TOKENIZER"), "完整分词复核需要本地 32B 分词器")
    def test_retokenize_every_prompt_and_prepare_business(self):
        tokenizer = Path(os.environ["QWEN32_TOKENIZER"])
        dest = self.root / "prefix.jsonl"
        workloads.prefix_dataset(tokenizer, dest)
        self.assertEqual(dest.read_bytes(), (workloads.ROOT / "observer/datasets/prefix_bench.jsonl").read_bytes())
        path = self.root / "business.jsonl"
        workloads.prepare("minecraft", "trial", path, tokenizer)
        rows = list(objects(path))
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({r["request"]["cache_salt"] for r in rows}), 1)
        self.assertTrue(all(r["request"]["max_completion_tokens"] == 64 and "max_tokens" not in r["request"]
                            and 0 <= r["reusable_tokens"] < r["input_tokens"] for r in rows))
        self.assertEqual(rows[0]["reusable_tokens"], 0)
        self.assertTrue(all(r["request"]["model"] == workloads.LOCAL_MODEL for r in rows))


if __name__ == "__main__":
    unittest.main()
