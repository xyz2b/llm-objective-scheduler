"""混批固定开销的方向、窗口交叉验证及旧档案兼容性。"""
import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .calibrate_profile import fit, main, select_prefill_spec, timing_windows, window_metrics
from .features import BatchSpec, features
from .model import CostModel
from .profile import load_profile
from .test_calibration_async import ARCHIVE, diagnostic
from .test_stage6a_arch_parallel import MOE, synthetic_moe


def graph_trace(seed, limit, slower, extra_ms):
    rows = synthetic_moe(seed, ridge=2048, sizes=(16, 128, 256, 512, 1024, 2048, 3072, 4096, 6144))
    for row in rows:
        row["prefill_capture_limit"] = limit
        if row["num_prefill_tokens"]:
            row["step_duration_ms"] += extra_ms * features(row)[slower]
    return rows


class MixedGraphTests(unittest.TestCase):
    def test_graph_indicators(self):
        for d, p, limit, expected in ((0, 0, 128, (0, 0)), (1, 0, 128, (0, 0)),
                                     (0, 256, 512, (1, 0)), (0, 256, 128, (0, 1))):
            batch = BatchSpec(d, d, int(bool(p)), p, d + p, max(d, p), prefill_capture_limit=limit)
            f = features(batch)
            self.assertEqual((f["piecewise"], f["eager"]), expected)

    def test_roundtrip_and_explanations(self):
        with TemporaryDirectory() as tmp:
            first, second = (Path(tmp) / name for name in ("first.json", "second.json"))
            for arch, params in (("dense", {}), ("hybrid", {}), ("moe", MOE)):
                for term in ("eager", "piecewise"):
                    with self.subTest(architecture=arch, term=term):
                        model = CostModel(architecture=arch, arch_params=params, mixed_graph_term=term, prefill_ridge=None)
                        model.coefficients = {p: dict.fromkeys(terms, 1.) for p, terms in model.terms.items()}
                        model.save(first)
                        loaded = CostModel.load(first)
                        self.assertEqual(loaded.mixed_graph_term, term)
                        self.assertEqual(loaded.version, 3 if params else 2 if term == "eager" else 1)
                        self.assertEqual(loaded.explain_coefficients()["prefill_or_mixed"][term]["unit"], "ms/步")
                        loaded.save(second)
                        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_invalid_graph_specs(self):
        with self.assertRaises(ValueError):
            CostModel(mixed_graph_term="FULL")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            model = CostModel(mixed_graph_term="eager")
            for version, graph in ((1, {"eager": 1}), (2, {"piecewise": 1, "eager": 1}), (3, {})):
                coefs = {p: dict.fromkeys(terms, 1.) for p, terms in model.terms.items()}
                del coefs["prefill_or_mixed"]["eager"]
                coefs["prefill_or_mixed"].update(graph)
                path.write_text(json.dumps(dict(version=version, coefficients=coefs)))
                with self.subTest(version=version), self.assertRaises(ValueError):
                    CostModel.load(path)

    def test_eager_cliff_and_high_ridge(self):
        traces = [graph_trace(17, 512, "eager", 34), graph_trace(32, 128, "eager", 34)]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            model = fit(traces, "moe", None, arch_params=MOE)
        cv = diagnostic(out)["graph_cv_wape_pct"]
        self.assertEqual((model.mixed_graph_term, model.prefill_ridge), ("eager", 2048))
        self.assertAlmostEqual(model.coefficients["prefill_or_mixed"]["eager"], 34)
        self.assertLess(cv["eager"]["wape_pct"], 1.)
        self.assertGreater(cv["piecewise"]["wape_pct"] - cv["eager"]["wape_pct"], 2.)
        held = graph_trace(109, 128, "eager", 34)
        windows = timing_windows(held, model.prefill_ridge, architecture="moe", arch_params=MOE)
        error = window_metrics(model, windows)["prefill_window_wape_pct"]
        self.assertLess(error, 1.)
        with contextlib.redirect_stdout(io.StringIO()):
            legacy = fit(traces, "moe", None, arch_params=MOE, mixed_graph_term="piecewise")
            locked = fit(traces, "moe", None, arch_params=MOE, prefill_ridge=1024)
        windows = timing_windows(held, legacy.prefill_ridge, architecture="moe", arch_params=MOE)
        self.assertGreater(window_metrics(legacy, windows)["prefill_window_wape_pct"] - error, 2.)
        self.assertEqual((locked.mixed_graph_term, locked.prefill_ridge), ("eager", 1024))

    def test_piecewise_overhead(self):
        traces = [graph_trace(17, 512, "piecewise", 10), graph_trace(32, 128, "piecewise", 10)]
        with contextlib.redirect_stdout(io.StringIO()):
            model = fit(traces, "moe", None, arch_params=MOE)
        self.assertEqual((model.mixed_graph_term, model.prefill_ridge), ("piecewise", 2048))
        self.assertAlmostEqual(model.coefficients["prefill_or_mixed"]["piecewise"], 10)

    def test_locked_ridge_above_training_range(self):
        traces = [graph_trace(seed, limit, "eager", 34) for seed, limit in ((17, 512), (32, 128))]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            model = fit(traces, "moe", None, arch_params=MOE, prefill_ridge=16384)
        self.assertEqual(model.prefill_ridge, 16384)
        for best in diagnostic(out)["graph_cv_wape_pct"].values():
            self.assertEqual(best["prefill_ridge"], 16384)
            self.assertIsNotNone(best["wape_pct"])

    def test_switch_requires_strictly_half_a_point(self):
        trace = graph_trace(17, 128, "eager", 34)
        for improvement, expected in ((0.49, "piecewise"), (0.5, "piecewise"), (0.51, "eager")):
            with self.subTest(improvement=improvement), patch("cost_model.calibrate_profile._cv_wape",
                    side_effect=[10. - improvement, 10.]):
                term, *_ = select_prefill_spec([trace], "moe", arch_params=MOE, candidates=(2048,),
                                              graph_terms=("eager", "piecewise"))
                self.assertEqual(term, expected)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "search/results/2026-12-05_stage5d_h800").is_dir(), "requires full historical experiment archive")
    def test_cli_overrides_and_conflicts(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "env.json"
            base = ["--from-traces", "--out", str(out)]
            meta = ["--meta", str(ARCHIVE / "meta_qwen3_14b_h800.json")]
            for term in ("piecewise", "eager"):
                with self.subTest(term=term), contextlib.redirect_stdout(io.StringIO()) as log:
                    main([*base, *meta, "--traces", str(ARCHIVE / "calibration/default"), "--mixed-graph-term", term])
                    self.assertEqual(set(diagnostic(log)["graph_cv_wape_pct"]), {term})
                    self.assertEqual(CostModel.load(load_profile(out).cost_path).mixed_graph_term, term)
            for args, term in ((meta, "full"), (["--builtin", "qwen3-32b"], "auto"),
                               ([*meta, "--cost-model", str(load_profile(out).cost_path)], "eager")):
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    main([*base, *args, "--mixed-graph-term", term])
                self.assertIn("--mixed-graph-term", err.getvalue())
