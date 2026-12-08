import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from search.grid import search
from search.hardware import hardware_table
from simulator import RequestSpec
from simulator.archive import STAGE1, read_csv
from spec import parse
from spec.test_spec import objective
from sweep import server
from .deployer import deploy, plan, verify_log
from .thermal import cool, measure, thermal_gate
from .validate import DATA, experiments, validate
from sweep.results import digest


def result():
    spec = parse(objective(workload=dict(name="mixed", rate=4, count=250),
                           search_space=dict(max_num_batched_tokens=[512], max_num_seqs=[64])))
    return search(spec, [RequestSpec("a", 0., 10, 3)]) | dict(input=dict(sha256=digest(DATA), count=250, seed=206))


class ApplyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = result()

    def test_dry_run_plan_and_baseline(self):
        with patch.object(server, "stop", side_effect=AssertionError), patch.object(server, "launch", side_effect=AssertionError):
            p = plan(self.result)
            self.assertEqual(p["params"]["max_num_seqs"], 64)
            self.assertEqual(p["diff_from_default"]["max_num_seqs"], [1024, 64])
            self.assertIn("--max-model-len", p["cmd"])
            self.assertNotIn("--policy", p["cmd"])
            self.assertFalse(plan(self.result, baseline=True)["diff_from_default"])

    def test_reject_bad_recommendations_before_stop(self):
        for changes in ({"policy": "sjf"}, {"max_num_seqs": 513}, {"max_num_seqs": True},
                        {"max_num_batched_tokens": "512; echo"}, {"foo": 1}, {"kv_cache_dtype": "x"}):
            doc = copy.deepcopy(self.result)
            doc["recommended"]["params"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                plan(doc)
        with self.assertRaisesRegex(ValueError, "没有"):
            plan(self.result | {"recommended": None})
        doc = copy.deepcopy(self.result)
        doc["objective"]["constraints"] = [dict(metric="requests_s", op="<", threshold=0)]
        with self.assertRaisesRegex(ValueError, "余量"):
            plan(doc)

    @unittest.skipUnless(STAGE1.is_dir(), "requires full historical experiment archive")
    def test_verify_real_startup_and_mismatches(self):
        p = plan(self.result)
        for key in ((512, 64), (2048, 64)):
            h = hardware_table()[key]
            log = STAGE1 / "engines" / h["engine_id"] / "startup.log"
            args = p | {"expected_hardware": h, "params": p["params"] | {"max_num_batched_tokens": key[0]}}
            self.assertEqual(verify_log(log, args)["kv_blocks"], h["kv_blocks"])
            for patch_h in ({"kv_blocks": 9999}, {"attention_backend": "OTHER"}, {"prefill_capture_limit": 1}):
                with self.assertRaises(ValueError):
                    verify_log(log, args | {"expected_hardware": h | patch_h})
            with self.assertRaisesRegex(ValueError, "max_num_seqs"):
                verify_log(log, args | {"params": args["params"] | {"max_num_seqs": 8}})

    @unittest.skipUnless(STAGE1.is_dir(), "requires full historical experiment archive")
    def test_deploy_lifecycle_and_failure_audit(self):
        p = plan(self.result)
        h = p["expected_hardware"]
        state = dict(cmd=p["cmd"], pid=123, log=STAGE1 / "engines" / h["engine_id"] / "startup.log")
        with TemporaryDirectory() as tmp, patch("apply.deployer.server.stop") as stop, \
                patch("apply.deployer.cool", return_value=58), patch("apply.deployer.server.launch", return_value=state):
            folder = Path(tmp) / "engine"
            self.assertEqual(deploy(p, folder)["status"], "ready")
            stop.assert_called_once()
            self.assertTrue((folder / "deployment.json").exists())
            with self.assertRaises(FileExistsError):
                deploy(p, folder)
            with patch("apply.deployer.verify_log", side_effect=ValueError("不匹配")), self.assertRaises(ValueError):
                deploy(p, Path(tmp) / "wrong")
            self.assertEqual(json.loads((Path(tmp) / "wrong/deployment.json").read_text())["status"], "failed")
            self.assertEqual(stop.call_count, 3)

    def test_temperature_and_clocks(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.csv"
            def check(lines):
                path.write_text("".join(f"now, {u}, 1, 2, {t}, {s}\n" for u,t,s in lines))
                return thermal_gate(path)
            busy = (80, 84, 2099)
            self.assertTrue(check([(5, 99, 1000), busy, busy, busy])["passed"])
            self.assertFalse(check([busy]*4)["passed"])
            self.assertFalse(check([(99, 85, 2500)])["passed"])
            self.assertTrue(check([(80, 84, 2100)]*5)["passed"])
            with self.assertRaises(ValueError):
                check([(79, 45, 1600)])
            with self.assertRaises(ValueError):
                check([(80, float("nan"), 2400)])

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "search/results/2026-12-05_stage5").is_dir(), "requires full historical experiment archive")
    def test_archived_mixed_thermal_evidence(self):
        expected = {"b512-s64": (True, 81, 0), "b8192-s64": (False, 88, 22)}
        matched = {}
        for row in read_csv(STAGE1 / "sweep_summary.csv"):
            key = row["config_id"]
            if row["workload"] == "mixed" and row["phase"] == "grid" and key in expected:
                g = thermal_gate(STAGE1 / "runs" / row["run_dir"] / "data/gpu.csv")
                matched[key] = g["passed"], g["max_temp_c"], g["low_clock_samples"]
        self.assertEqual(matched, expected)

    def test_cool_strictly_below_sixty_and_timeout(self):
        with patch("apply.thermal.subprocess.check_output", side_effect=["60", "59"]), patch("apply.thermal.time.sleep"):
            self.assertEqual(cool(), 59)
        with patch("apply.thermal.subprocess.check_output", return_value="60"), self.assertRaises(RuntimeError):
            cool(timeout=0)

    def test_retry_preserves_evidence_and_excludes_second_failure(self):
        with TemporaryDirectory() as tmp, patch("apply.thermal.cool") as cooldown:
            for recover in (True, False):
                folder = Path(tmp) / str(recover)
                def run(dest):
                    temp = 59 if recover and dest.name == "attempt-2" else 85
                    (dest / "gpu.csv").write_text(f"now, 100, 1000, 500, {temp}, 2200\n")
                    return dict(requests_s=1.)
                if recover:
                    self.assertEqual(measure(folder, run)["attempt"], 2)
                else:
                    with self.assertRaises(RuntimeError):
                        measure(folder, run)
                self.assertFalse(json.loads((folder / "attempt-1/thermal.json").read_text())["passed"])
            self.assertEqual(cooldown.call_count, 2)

    def test_validation_groups_inputs_and_audits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for name, rate in (("一", 4), ("二", 4), ("三", 1.5)):
                doc = copy.deepcopy(self.result)
                doc["objective"].update(name=name, workload=dict(name="mixed", rate=rate, count=250))
                path = root / f"{name}.json"
                path.write_text(json.dumps(doc))
                paths.append(path)
            self.assertEqual([len(jobs) for _, jobs in experiments(paths)], [2, 2])
            def fake_deploy(p, folder):
                folder.mkdir()
                (folder / "deployment.json").write_text(json.dumps(dict(status="ready", actual={"params": p["params"]})))

            def fake_measure(folder, run):
                attempt = folder / "attempt-1"
                attempt.mkdir(parents=True)
                (attempt / "gpu.csv").write_text("now, 81, 1, 1, 75, 2200\n")
                (attempt / "requests.jsonl").write_text('{"id":"test"}\n')
                return dict(attempt=1, thermal=thermal_gate(attempt / "gpu.csv"), metrics={"requests_s": 1})
            with patch("apply.validate.subprocess.check_output", return_value="NVIDIA RTX PRO 6000"), \
                    patch("apply.validate.source_hashes", return_value={"a.py": "sha"}), \
                    patch("apply.validate.server.stop"), patch("apply.validate.deploy", side_effect=fake_deploy) as deploy_mock, \
                    patch("apply.validate.measure", side_effect=fake_measure) as measures:
                out = root / "cloud"
                validate(paths, out)
                self.assertEqual((deploy_mock.call_count, measures.call_count), (2, 4))
                self.assertEqual(len(json.loads((out / "measurements.json").read_text())), 6)
                self.assertEqual(json.loads((out / "source_audit.json").read_text())["changed"], [])
                self.assertIn(digest(out / "measurements.json"), (out / "SHA256SUMS").read_text())
                if (Path(__file__).resolve().parents[1] / "reports/stage5_plots.py").is_file():
                    from reports.stage5_plots import verified_cases
                    self.assertEqual(len(verified_cases(out)[1]), 6)
                    (out / "measurements.json").write_text("[]")
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        verified_cases(out)
            doc["input"]["sha256"] = "wrong"
            paths[0].write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                experiments(paths)
