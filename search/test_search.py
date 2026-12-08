import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from simulator import RequestSpec
from spec import parse
from spec.test_spec import objective
from sweep.results import digest
from .cli import inputs
from .feasibility import pareto
from .grid import PROFILE, rank, search
from .hardware import estimate, hardware_table

REQ = [RequestSpec("a", .01, 50, 4, req_class="short")]


class SearchTests(unittest.TestCase):
    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "sweep/results/2026-11-23_stage1").is_dir(), "requires full historical experiment archive")
    def test_source_and_hardware_bound(self):
        self.assertEqual(digest(PROFILE), digest(PROFILE.parents[2] /
                         "simulator/results/2026-12-03_stage4b/qwen3_32b_hinge_only.json"))
        table = hardware_table()
        h = estimate(table, 8192, 1024)
        self.assertEqual((h["kv_blocks"], h["decode_capture_limit"], h["prefill_capture_limit"]), (1784, 512, 512))
        self.assertTrue(h["exact"])
        interpolated = estimate(table, 512, 32)
        self.assertFalse(interpolated["exact"])
        self.assertEqual(interpolated["kv_blocks"], table[tuple(interpolated["source_config"])]["kv_blocks"])
        self.assertEqual((interpolated["decode_capture_limit"], interpolated["prefill_capture_limit"]), (32, 64))
        with self.assertRaises(ValueError):
            estimate(table, 20000, 2048)
        with self.assertRaises(ValueError):
            estimate(table, 8, 16)

    def test_modes_actual_simulations_and_baseline(self):
        spec = parse(objective(search_space=dict(max_num_batched_tokens=[8192], max_num_seqs=[1024])))
        from simulator import simulate
        with patch("search.grid.simulate", wraps=simulate) as sim:
            result = search(spec, REQ)
            self.assertEqual(sim.call_count, 1)
        self.assertEqual(result["recommended"], result["baseline"])
        self.assertEqual(result["primary_improvement_pct"], 0)
        research = search(spec, REQ, deployable_only=False)
        self.assertEqual({r["params"]["policy"] for r in research["candidates"]},
                         {"fcfs", "sjf", "aging", "slack", "vtc"})
        self.assertEqual(research["recommended"]["params"]["policy"], "fcfs")
        self.assertEqual(len(research["top_k"]), 3)

    def test_raw_only_is_diagnosed(self):
        s = parse(objective(search_space={"max_num_seqs": [32], "max_num_batched_tokens": [512]},
                            constraints=[dict(metric="requests_s", op=">", threshold=0)]))
        actual = search(s, REQ)["recommended"]["raw"]["primary_value"]
        s = parse(objective(constraints=[dict(metric="requests_s", op=">=", threshold=actual, safety_margin=.1)]))
        r = search(s, REQ)
        self.assertGreater(r["raw_count"], 0)
        self.assertEqual(r["strict_count"], 0)
        self.assertIsNone(r["recommended"])
        self.assertEqual(len(r["diagnosis"]["closest"]), 3)
        self.assertLess(r["diagnosis"]["extrema"][0]["slack"], 0)
        self.assertTrue(r["diagnosis"]["pareto"])
        json.dumps(r, allow_nan=False)

    def test_minimax_zero_and_strict_equality(self):
        for op, threshold in [("<=", 0), ("<", 0)]:
            r = search(parse(objective(constraints=[dict(metric="requests_s", op=op, threshold=threshold)])), REQ)
            self.assertIsNone(r["diagnosis"]["closest"][0]["max_relative_violation"])
            json.dumps(r, allow_nan=False)

    def test_nontransitive_ties_and_frontier(self):
        def row(score, latency):
            return dict(metrics={"ttft_ms_p99": latency}, strict={"score": score, "primary_value": score, "constraints": []},
                        params={"policy": "fcfs", "max_num_seqs": 16, "max_num_batched_tokens": 512})
        a, b, c = row(100, 90), row(99.1, 80), row(98.2, 70)
        self.assertEqual(rank([c, a, b]), [b, a, c])
        front = pareto([a, b, c, row(95, 91), b], "ttft_ms_p99", True)
        self.assertEqual([p["score"] for p in front], [100, 99.1, 98.2])
        self.assertEqual(len(front[1]["configs"]), 2)
        front = pareto([a, b], "ttft_ms_p99", False)
        self.assertEqual(len(front), 1)

    def test_trace_and_frozen_arrivals(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "t.jsonl").write_text(json.dumps(dict(req_id="r", arrival_s=0., input_tokens=4,
                                                         output_tokens=2)) + "\n")
            req, source = inputs(parse(objective(workload={"trace": "t.jsonl"})), root)
            self.assertEqual(req[0].req_id, "r")
            self.assertEqual(source["count"], 1)
        spec = parse(objective(workload={"name": "mixed", "rate": 4, "count": 250}))
        requests, source = inputs(spec, Path("."))
        self.assertEqual(len(requests), 250)
        self.assertEqual(source["seed"], 206)
        self.assertEqual(sum(r.req_class == "short" for r in requests), 200)

    def test_invalid_cross_product_is_explained(self):
        spec = parse(objective(search_space={"max_num_batched_tokens": [512], "max_num_seqs": [16, 1024]}))
        result = search(spec, REQ)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["excluded"][0]["max_num_seqs"], 1024)

    def test_invalid_space_and_model(self):
        for s in (objective(model="unknown"), objective(search_space={"policies": ["bad"]}),
                  objective(search_space={"policies": ["vtc"]})):
            with self.assertRaises(ValueError):
                search(parse(s), REQ)
