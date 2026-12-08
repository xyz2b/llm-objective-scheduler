"""离线标定的双侧串位、退化输入和真实四档回归。"""
import contextlib
import io
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from observer.recording import batch_fields
from .calibrate_profile import build, fit, main, timing_windows
from .features import features
from .model import CostModel
from .profile import ROOT, load_profile

ARCHIVE = ROOT / "search/results/2026-12-05_stage5d_h800/Qwen3-14B"


def synthetic():
    rng = random.Random(206)
    trace = []
    for size in (64, 128, 384, 512, 768, 1024, 2048, 4096, 5000) * 2:
        # 每次 Prefill 两侧都有边界 Decode，两段之间还留有孤立 Decode。
        for pt in (0, 0, size, 0, 0):
            batch = [(str(i), rng.randint(64, 1024), 32, 1) for i in range(rng.randint(1, 8))]
            if pt:
                start = rng.randint(0, 128)
                batch.append(("p", start, start + pt, pt))
            row = batch_fields(batch, {}) | {"step_id": len(trace)}
            f = features(row, prefill_ridge=512)
            if pt:
                ms = 16 + .01*f["num_decode_tokens"] + .05*pt + .025*f["prefill_above_ridge"]
            else:
                ms = 20 + .02*f["padded_tokens"] + .0002*f["kv_tokens_sum"]
            trace.append(row | {"step_duration_ms": ms})
    return trace


def diagnostic(output):
    return next(json.loads(line) for line in output.getvalue().splitlines() if line.startswith("{"))


class AsyncCalibrationTests(unittest.TestCase):
    def test_recovers_dense_slopes_for_both_timing_shifts(self):
        for shift in (-1, 1):
            with self.subTest(shift=shift):
                trace = synthetic()
                for i, r in enumerate(trace):
                    if r["num_prefill_tokens"]:
                        neighbor = trace[i + shift]
                        r["step_duration_ms"], neighbor["step_duration_ms"] = neighbor["step_duration_ms"], r["step_duration_ms"]
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    model = fit([trace], "dense", 15)
                coefs = model.coefficients["prefill_or_mixed"]
                self.assertAlmostEqual(coefs["num_prefill_tokens"], .05)
                self.assertAlmostEqual(coefs["prefill_above_ridge"], .025)
                stats = diagnostic(out)
                self.assertLess(stats["window_wape_pct"], 5)
                self.assertAlmostEqual(stats["prefill_slope_above_ridge_ms_per_tok"], .075)
                self.assertFalse(stats["warnings"])

    def test_windows_merge_through_two_decode_steps_and_stop_at_gaps(self):
        d, _, p, *_ = synthetic()
        empty = batch_fields([], {})
        rows = [d, p, d, d, p, d, d, d, p, empty, d, p, d]
        trace = [r | {"step_id": i if i < 12 else 15, "step_duration_ms": max(i, 1)} for i, r in enumerate(rows)]
        self.assertEqual([[ms for _, ms in w] for w in timing_windows(trace, 512)],
                         [[1, 2, 3, 4, 5], [6], [7, 8], [10, 11], [12]])

    def test_decode_fallback_does_not_double_count_windows(self):
        d, _, p, *_ = synthetic()
        trace = [r | {"step_id": i} for i, r in enumerate([d, d, p, d])]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            model = fit([trace], "hybrid", None)
        stats = diagnostic(out)
        self.assertEqual(stats["isolated_decode_steps"], 0)
        self.assertIsNone(stats["decode_wape_pct"])
        self.assertEqual(stats["window_wape_pct"], stats["prefill_window_wape_pct"])
        self.assertTrue(any("孤立" in w for w in stats["warnings"]))
        self.assertIn("num_active_seqs", model.coefficients["prefill_or_mixed"])

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "search/results/2026-12-05_stage5d_h800").is_dir(), "requires full historical experiment archive")
    def test_constant_prefill_is_rejected_before_writing(self):
        trace = synthetic()
        for r in trace:
            r["step_duration_ms"] = 40. if r["num_prefill_tokens"] else 20.
        meta = json.loads((ARCHIVE / "meta_qwen3_14b_h800.json").read_text())
        with TemporaryDirectory() as tmp, patch("cost_model.calibrate_profile.iterations", return_value=trace):
            out = Path(tmp) / "env.json"
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "Prefill 斜率塌缩"):
                build(meta, [ARCHIVE / "calibration/default/service.log"], out, floor_ms=14.5)
            self.assertEqual(list(out.parent.iterdir()), [])

    def test_each_path_warns_about_high_wape(self):
        trace = synthetic()
        for i, r in enumerate(trace):
            if (i // 5) % 2:
                r["step_duration_ms"] *= 4
        with contextlib.redirect_stdout(io.StringIO()) as out:
            fit([trace], "dense", 15)
        stats = diagnostic(out)
        for key in ("decode_wape_pct", "prefill_window_wape_pct"):
            self.assertGreater(stats[key], 15)
            self.assertTrue(any(key in warning for warning in stats["warnings"]))

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "search/results/2026-12-05_stage5d_h800").is_dir(), "requires full historical experiment archive")
    def test_h800_four_anchor_rebuild(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as output:
            out = Path(tmp) / "env.json"
            logs = sorted((ARCHIVE / "calibration").glob("*/service.log"))
            self.assertEqual(len(logs), 4)
            main(["--from-traces", "--meta", str(ARCHIVE / "meta_qwen3_14b_h800.json"),
                  "--traces", *map(str, logs), "--decode-floor-ms", "14.5", "--out", str(out)])
            stats = diagnostic(output)
            env = load_profile(out)
            self.assertEqual(stats["isolated_decode_steps"], 1260)
            self.assertEqual(len(env.hardware_table), 4)
            for key in ("window_wape_pct", "decode_wape_pct", "prefill_window_wape_pct"):
                self.assertLess(stats[key], 5)
            self.assertFalse(stats["warnings"])
            self.assertGreater(CostModel.load(env.cost_path).coefficients["prefill_or_mixed"]["num_prefill_tokens"], 0)
