"""Prefill 选点的窗口留出、显式覆盖及档案往返，全部在 CPU 执行。"""
import contextlib
import io
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from observer.recording import batch_fields
from .calibrate_profile import fit, main, select_prefill_ridge, timing_windows, window_metrics
from .model import CostModel
from .profile import load_profile
from .test_calibration_async import ARCHIVE, diagnostic
from .test_stage6a_arch_parallel import MOE, synthetic_moe


def hybrid_trace(seed, extra_slope, *, sizes=(64, 256, 384, 512, 768, 1024, 2048)):
    rng = random.Random(seed)
    rows = []
    for group, size in enumerate(sizes * 3):
        for pt in (0, 0, 0, size, 0, 0, 0):
            batch = [(str(i), rng.randint(32, 768), 16, 1) for i in range(rng.randint(1, 12))]
            if pt:
                batch.append(("p", 0, pt, pt))
            row = batch_fields(batch, {})
            ms = 8 + .2 * len(batch) + .0001 * row["kv_tokens_sum"] + .03 * pt + extra_slope * max(0, pt - 512)
            rows.append(row | dict(step_id=len(rows), step_duration_ms=ms))
        mixed = rows[-4]
        neighbor = rows[-3 if group % 2 else -5]
        mixed["step_duration_ms"], neighbor["step_duration_ms"] = neighbor["step_duration_ms"], mixed["step_duration_ms"]
    return rows


class PrefillRidgeTests(unittest.TestCase):
    def test_explicit_none_and_hinge_roundtrip(self):
        with TemporaryDirectory() as tmp:
            first, second = (Path(tmp) / name for name in ("first.json", "second.json"))
            for arch, params in (("moe", dict(num_experts=16, top_k=2)), ("hybrid", {}), ("dense", {})):
                for ridge in (None, 512):
                    with self.subTest(architecture=arch, ridge=ridge):
                        model = CostModel(architecture=arch, arch_params=params, prefill_ridge=ridge)
                        model.coefficients = {p: dict.fromkeys(terms, 1.) for p, terms in model.terms.items()}
                        model.save(first)
                        restored = CostModel.load(first)
                        self.assertEqual(restored.prefill_ridge, ridge)
                        self.assertEqual("prefill_above_ridge" in restored.terms["prefill_or_mixed"], ridge is not None)
                        restored.save(second)
                        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertIsNone(CostModel().prefill_ridge)
        self.assertEqual(CostModel(architecture="moe", arch_params=dict(num_experts=16, top_k=2)).prefill_ridge, 512)

    def test_curved_hybrid_pools_heldout_anchor_errors(self):
        # 两档时长与步数不同，独立重算两折的总绝对误差。
        first, second = hybrid_trace(10, .15), hybrid_trace(11, .15)[:70]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            auto = fit([iter(first), iter(second)], "hybrid", None)
        scores = diagnostic(output)["ridge_cv_wape_pct"]
        self.assertEqual(auto.prefill_ridge, 512)
        for ridge in (None, 512):
            actual_ms = error_ms = 0.
            for train, held in ((first, second), (second, first)):
                with contextlib.redirect_stdout(io.StringIO()):
                    model = fit([train], "hybrid", None, prefill_ridge=ridge, mixed_graph_term=auto.mixed_graph_term)
                windows = list(timing_windows(held, ridge, architecture="hybrid"))
                duration = sum(sum(ms for _, ms in w) for w in windows if any(f["num_prefill_tokens"] for f, _ in w))
                error_ms += duration * window_metrics(model, windows)["prefill_window_wape_pct"] / 100
                actual_ms += duration
            self.assertAlmostEqual(scores["none" if ridge is None else str(ridge)], 100 * error_ms / actual_ms, places=8)
        held = hybrid_trace(12, .15)
        self.assertLess(window_metrics(auto, timing_windows(held, 512, architecture="hybrid"))["prefill_window_wape_pct"], 1)
        self.assertLess(scores["512"], 1)
        self.assertGreater(scores["none"] - scores["512"], 2)

    def test_moe_selects_high_ridge_on_heldout_anchors(self):
        sizes = (16, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192)
        for ridge in (2048, 4096):
            with self.subTest(ridge=ridge), contextlib.redirect_stdout(io.StringIO()) as output:
                traces = [synthetic_moe(seed, ridge=ridge, sizes=sizes) for seed in (17, 32)]
                model = fit(traces, "moe", None, arch_params=MOE)
                scores = diagnostic(output)["ridge_cv_wape_pct"]
                self.assertEqual(model.prefill_ridge, ridge)
                self.assertLess(scores[str(ridge)], 1)
                self.assertLess(scores[str(ridge)], .5 * min(scores["none"], scores["512"]))

    def test_single_anchor_simpler_model_within_point_two(self):
        for extra_slope in (0, .0002):
            with self.subTest(extra_slope=extra_slope), contextlib.redirect_stdout(io.StringIO()) as output:
                model = fit([hybrid_trace(13, extra_slope)], "hybrid", None)
                scores = diagnostic(output)["ridge_cv_wape_pct"]
                self.assertIsNone(model.prefill_ridge)
                self.assertLess(scores["none"] - scores["512"], .2)
                if extra_slope:
                    self.assertGreater(scores["none"], scores["512"])

    def test_unseen_hinge_in_one_training_fold_is_ineligible(self):
        traces = [hybrid_trace(14, .1), hybrid_trace(15, .1, sizes=(64, 256))]
        best, scores = select_prefill_ridge(traces, "hybrid", candidates=(512, None))
        self.assertIsNone(best)
        self.assertIsNone(scores[512])
        self.assertIsNotNone(scores[None])

    def test_insufficient_windows_use_architecture_default(self):
        trace = hybrid_trace(16, .15)[:21]
        for arch, default in (("dense", 512), ("hybrid", None)):
            best, scores = select_prefill_ridge([trace], arch)
            self.assertEqual(best, default)
            self.assertTrue(all(score is None for score in scores.values()))

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "search/results/2026-12-05_stage5d_h800").is_dir(), "requires full historical experiment archive")
    def test_cli_locks_ridge(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "env.json"
            args = ["--from-traces", "--meta", str(ARCHIVE / "meta_qwen3_14b_h800.json"),
                    "--traces", str(ARCHIVE / "calibration/default"), "--out", str(out), "--prefill-ridge"]
            for value, ridge in (("none", None), ("512", 512)):
                with self.subTest(value=value), contextlib.redirect_stdout(io.StringIO()) as output:
                    main([*args, value])
                    stats = diagnostic(output)
                    self.assertEqual(stats["ridge_cv_wape_pct"], {})
                    self.assertEqual(stats["prefill_ridge"], ridge)
                    self.assertEqual(CostModel.load(load_profile(out).cost_path).prefill_ridge, ridge)
            for value in ("0", "-1", "512.5", "other"):
                with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main([*args, value])
