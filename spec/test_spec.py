import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from . import evaluate_metrics, load, parse
from .parser import METRICS

EXAMPLES = Path(__file__).parent / "examples"


def objective(**overrides):
    return dict(name="测试", description="测试目标", workload={"name": "mixed", "rate": 1.5},
                primary={"metric": "requests_s", "direction": "maximize"}) | overrides


class SpecTests(unittest.TestCase):
    def test_examples_and_metrics(self):
        paths = sorted(EXAMPLES.glob("*.json"))
        self.assertTrue(paths)
        self.assertEqual(len({load(p).name for p in paths}), len(paths))
        for k in METRICS:
            s = parse(objective(primary={"metric": k, "direction": "minimize"}))
            self.assertEqual(evaluate_metrics({k: 20}, s), dict(primary_value=20, score=-20,
                                                               constraints=[], feasible=True))

    def test_schema(self):
        for patch in ({"name": " "}, {"description": None}, {"model": ""}, {"primary": {}},
                      {"other": 1}, {"primary": {"metric": "x", "direction": "maximize"}},
                      {"primary": {"metric": "requests_s", "direction": "max"}},
                      {"constraints": {}}, {"workload": {"trace": "abc", "rate": 1}},
                      {"workload": {"name": "mixed", "rate": True}},
                      {"workload": {"name": "mixed", "rate": 1, "count": 0}},
                      {"search_space": {"policies": []}}, {"search_space": {"max_num_seqs": [1, 1]}},
                      {"search_space": {"max_num_seqs": [False]}}, {"search_space": {"deployable_only": "false"}},
                      {"default_safety_margin": 1}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                parse(objective(**patch))
        c = dict(metric="requests_s", op=">=", threshold=5)
        for patch in ({"op": "=="}, {"metric": []}, {"threshold": -1}, {"threshold": float("nan")},
                      {"threshold": True}, {"safety_margin": -.1}, {"foo": 3}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                parse(objective(constraints=[c | patch]))

    def test_thresholds_and_signed_slack(self):
        for op, bound, equality in (("<=", 90, True), ("<", 90, False), (">=", 110, True), (">", 110, False)):
            s = parse(objective(default_safety_margin=.1, constraints=[
                dict(metric="output_tokens_s", op=op, threshold=100)]))
            metrics = dict(requests_s=5, output_tokens_s=bound)
            checked = evaluate_metrics(metrics, s, apply_margin=True)
            self.assertEqual(checked["feasible"], equality)
            c, = checked["constraints"]
            self.assertAlmostEqual(c["limit"], bound)
            self.assertEqual(c["relative_violation"], 0)
            self.assertTrue(evaluate_metrics(metrics, s)["feasible"])

    def test_overrides_zero_thresholds_and_missing_metrics(self):
        s = parse(objective(default_safety_margin=.2, constraints=[
            dict(metric="requests_s", op="<=", threshold=0, safety_margin=0)]))
        c, = evaluate_metrics({"requests_s": 1}, s, apply_margin=True)["constraints"]
        self.assertFalse(c["passed"])
        self.assertIsNone(c["relative_violation"])
        self.assertEqual(c["slack"], -1)
        for value in (None, float("inf"), True):
            with self.assertRaisesRegex(ValueError, "requests_s"):
                evaluate_metrics({"requests_s": value}, s)
        self.assertTrue(evaluate_metrics({"requests_s": 0}, s)["feasible"])

    def test_bad_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{")
            with self.assertRaisesRegex(ValueError, "JSON"):
                load(path)
