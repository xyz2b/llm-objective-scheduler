"""环境切换、归档重建、标定与阶段 5A 数值回归（全部 CPU）。"""
import contextlib
import copy
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from apply.deployer import plan, verify_log
from apply.thermal import measure, thermal_gate
from apply.validate import check_gpu, experiments, validate
from search.cli import inputs
from search.grid import search
from simulator import RequestSpec
from simulator.archive import MODELS, STAGE1, STAGE2
from spec import load, parse
from spec.test_spec import objective
from sweep import server
from .calibrate_profile import main as calibrate
from .model import CostModel
from .profile import DEFAULT_PROFILE, REGISTERED, ROOT, EnvironmentProfile, load_profile, save_profile


def h100():
    # 合成硬件，仅借用 dense 成本曲线驱动链路测试，不作为 H100 性能数据。
    data = load_profile(DEFAULT_PROFILE).document()
    h = dict(kv_blocks=4000, block_size=16, decode_capture_limit=64, prefill_capture_limit=128,
             attention_backend="FLASH_ATTN")
    return EnvironmentProfile(**(data | dict(profile_id="llama-3.1-8b@h100",
           model=dict(served_name="llama-3.1-8b", weights_path="/models/Llama-3.1-8B", architecture="dense",
                      max_model_len=16384, extra_serve_args={"gpu_memory_utilization": 0.89}),
           gpu=dict(name_match="H100", min_sm_mhz=1750, cool_below_c=55, max_temp_c=80, max_low_clock_samples=1),
           baseline=dict(max_num_batched_tokens=4096, max_num_seqs=64, kv_cache_dtype="fp8"),
           hardware_table={"4096/64": h})))


def meta(env):
    return {k: getattr(env, k) for k in ("version", "profile_id", "model", "gpu", "baseline")}


class EnvironmentTests(unittest.TestCase):
    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "sweep/results/2026-11-23_stage1").is_dir(), "requires full historical experiment archive")
    def test_archive_rebuild_is_byte_identical(self):
        for name, path in REGISTERED.items():
            with self.subTest(name=name), TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                out = Path(tmp) / "env.json"
                calibrate(["--from-traces", "--builtin", name, "--out", str(out)])
                self.assertEqual(out.read_bytes(), path.read_bytes())
                env = load_profile(out)
                self.assertEqual(env.gpu["min_sm_mhz"], 2100)
                self.assertEqual(len(env.hardware_table), 14 if name == "qwen3-32b" else 7)
                if env.model["architecture"] == "hybrid":
                    self.assertEqual(env.model["hybrid_align_tokens"], 576)
                    self.assertEqual(env.hardware_table["8192/64"]["kv_blocks"], 4685)
                    self.assertEqual(env.cost_path, MODELS / "qwen35_4b_v2.json")

    def test_schema_and_cost_integrity(self):
        src = h100().document()
        for section, key, value in [
            ("gpu", "min_sm_mhz", 0), ("gpu", "count", True), ("gpu", "cool_below_c", 80),
            ("model", "extra_serve_args", {"scheduler_cls": "custom"}), ("model", "hybrid_align_tokens", 576),
            ("baseline", "max_num_seqs", 8192), ("cost_model", "sha256", "0"*64),
            ("model", "architecture", "hybrid"), ("hardware_table", "12/99", {}), ("gpu", "typo", 7),
        ]:
            doc = copy.deepcopy(src)
            doc[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                EnvironmentProfile(**doc)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "env.json"
            save_profile(h100(), path)
            self.assertEqual(load_profile(path), h100())
            doc = json.loads(path.read_text())
            del doc["cost_model"]["sha256"]
            path.write_text(json.dumps(doc))
            self.assertEqual(load_profile(path).cost_model["sha256"], src["cost_model"]["sha256"])

    def test_h100_cli_to_native_plan_and_temperature_audit(self):
        env = h100()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile, spec, data = (root / name for name in ("env.json", "spec.json", "mixed.jsonl"))
            save_profile(env, profile)
            spec.write_text(json.dumps(objective(model=env.model["served_name"],
                       workload={"name": "mixed", "rate": 15})))
            data.write_text("".join(json.dumps(dict(id=str(i), input_tokens=32, kind="short",
                                                request={"max_completion_tokens": 4}))+"\n" for i in range(2)))
            cmd = [sys.executable, "-m", "search.cli", str(spec), "--profile", str(profile),
                   "--dataset", str(data), "--out", tmp]
            subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True)
            rec = root / "recommendation.json"
            result = json.loads(rec.read_text())
            dep = plan(result)
            self.assertEqual(dep["expected_hardware"]["kv_blocks"], 4000)
            self.assertEqual(dep["params"]["kv_cache_dtype"], "fp8")
            self.assertEqual(plan(result, baseline=True)["params"]["max_num_seqs"], 64)
            proc = subprocess.run([sys.executable, "-m", "apply.cli", str(rec), "--dry-run"], cwd=ROOT,
                                  capture_output=True, text=True, check=True)
            self.assertIn("--max-model-len 16384", proc.stdout)
            self.assertIn("--gpu-memory-utilization 0.89", proc.stdout)
            self.assertNotIn("--tool-call-parser", proc.stdout)
            deployment, jobs = next(iter(experiments([rec], data)))
            self.assertEqual(deployment["model"], env.model["served_name"])
            self.assertEqual(list(jobs), [(15, 2)])
            check_gpu("NVIDIA H100 SXM, UUID", env.gpu)
            for gpu in ("NVIDIA A100, H100-other-field", "H100\nH100"):
                with self.assertRaises(ValueError):
                    check_gpu(gpu, env.gpu)
            with self.assertRaisesRegex(ValueError, "16384"):
                search(load(spec), [RequestSpec("long", 0, 16384, 1)], profile=profile)

            def sample(dest):
                (dest / "gpu.csv").write_text("now, 95, 1, 1, 72, 1800\n"*6)
                return {}
            gate = measure(root / "measure", sample, thermal_cfg=env.gpu)["thermal"]
            self.assertTrue(gate["passed"])
            path = root / "measure/attempt-1"
            self.assertFalse(thermal_gate(path / "gpu.csv")["passed"])
            self.assertEqual(json.loads((path / "thermal.json").read_text())["min_sm_mhz_limit"], 1750)
            self.assertEqual(gate["max_temp_c_limit"], 80)

            def fake_measure(folder, run, *, thermal_cfg):
                self.assertEqual(thermal_cfg["min_sm_mhz"], 1750)
                self.assertEqual(thermal_cfg["cool_below_c"], 55)
                return dict(metrics=run(folder))
            with patch("apply.validate.subprocess.check_output", return_value="NVIDIA H100"), \
                    patch("apply.validate.source_hashes", return_value={"lib.py": "sha"}), \
                    patch("apply.validate.deploy"), patch.object(server, "stop"), \
                    patch("apply.validate.measure", side_effect=fake_measure), \
                    patch("apply.validate.benchmark", return_value=result["baseline"]["metrics"]) as bench:
                validate([rec], root / "audit", dataset=data)
                self.assertEqual(bench.call_args.args[-2:], ("llama-3.1-8b", data))

            result["profile"]["gpu"]["min_sm_mhz"] = 999
            with self.assertRaisesRegex(ValueError, "档案"):
                plan(result)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "sweep/results/2026-11-23_stage1").is_dir(), "requires full historical experiment archive")
    def test_hybrid_page_and_real_log(self):
        env = load_profile(REGISTERED["qwen3.5-4b"])
        spec = parse(objective(model=env.model["served_name"],
            search_space=dict(max_num_batched_tokens=[1024], max_num_seqs=[32])))
        from simulator import simulate
        with patch("search.grid.simulate", wraps=simulate) as run:
            dep = plan(search(spec, [RequestSpec("long", 0, 1700, 3)]))
        for call in run.call_args_list:
            self.assertEqual((call.args[1].architecture, call.args[1].hybrid_align_tokens), ("hybrid", 576))
        log = STAGE1 / "engines" / dep["expected_hardware"]["engine_id"] / "service.log"
        actual = verify_log(log, dep)
        self.assertEqual(actual["block_size"], 576)
        self.assertNotEqual(actual["kv_tokens"], actual["kv_blocks"] * 576)
        with self.assertRaises(ValueError):
            verify_log(log, dep | dict(expected_hardware=dep["expected_hardware"] | {"block_size": 64}))

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "search/results/2026-12-05_stage5").is_dir(), "requires full historical experiment archive")
    def test_stage5a_all_deployable_fields(self):
        archive = ROOT / "search/results/2026-12-05_stage5"
        results = sorted(archive.glob("*/deployable/recommendation.json"))
        self.assertEqual(len(results), 4)
        for path in results:
            spec_path = ROOT / "spec/examples" / (path.parents[1].name + ".json")
            with self.subTest(name=spec_path.stem):
                spec = load(spec_path)
                reqs, source = inputs(spec, spec_path.parent)
                got = search(spec, reqs, profile=DEFAULT_PROFILE)
                got.update(input=source, profile_sha256=got.pop("profile")["cost_model"]["sha256"])
                old = json.loads(path.read_text())
                del old["elapsed_seconds"], got["elapsed_seconds"]
                self.assertEqual(json.dumps(got, ensure_ascii=False), json.dumps(old, ensure_ascii=False))

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "observer/results/2026-11-24_stage2").is_dir(), "requires full historical experiment archive")
    def test_both_architectures_fit_from_real_steps_and_gpu_samples(self):
        for name, source, key in [("qwen3-32b", STAGE2 / "services/b1024", (1024, 64)),
                                  ("qwen3.5-4b", MODELS.parent / "hybrid8192", (8192, 64))]:
            with self.subTest(model=name), TemporaryDirectory() as tmp:
                root = Path(tmp)
                env = load_profile(REGISTERED[name])
                metadata = meta(env) | {"baseline": env.baseline | dict(max_num_batched_tokens=key[0], max_num_seqs=key[1])}
                path = root / "meta.json"
                path.write_text(json.dumps(metadata))
                for f in ("iterations.jsonl", "service.log"):
                    (root / f).symlink_to(source / f)
                (root / "gpu.csv").write_text("now, 79, 1, 1, 40, 100\nnow, 80, 1, 1, 65, 1950\nnow, 95, 1, 1, 65, 2050\n")
                out = root / "env.json"
                args = ["--from-traces", "--meta", str(path), "--traces", tmp, "--out", str(out), "--decode-floor-ms", "100"]
                # 复现两份既有标定的固定拐点，自动选点另用跨档留出验证。
                archived_ridge = CostModel.load(env.cost_path).prefill_ridge
                args += ["--prefill-ridge", "none" if archived_ridge is None else str(archived_ridge)]
                if name == "qwen3.5-4b":
                    args += ["--min-sm-mhz", "1750"]
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    calibrate(args)
                fitted = load_profile(out)
                cost = CostModel.load(fitted.cost_path)
                self.assertEqual(cost.prefill_ridge, 512 if cost.architecture == "dense" else None)
                self.assertEqual(fitted.gpu["min_sm_mhz"], 1800 if cost.architecture == "dense" else 1750)
                diagnostic = next(json.loads(l) for l in buf.getvalue().splitlines() if l.startswith("{"))
                self.assertGreaterEqual(diagnostic["training_wape_pct"], 0)
                self.assertEqual(diagnostic["fit_unit"], "守恒窗口")
                self.assertTrue(diagnostic["warnings"])

    def test_cloud_plan_without_gpu(self):
        with TemporaryDirectory() as tmp, patch.object(server, "launch", side_effect=AssertionError):
            root = Path(tmp)
            path = root / "meta.json"
            path.write_text(json.dumps(meta(h100())))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                calibrate(["--run-cloud", "--meta", str(path), "--out", str(root / "env.json"),
                           "--continuation", "--dry-run"])
            anchors = json.loads(buf.getvalue())
            self.assertEqual([a["anchor"] for a in anchors], ["default", "b512-s64", "b1024-s64", "b4096-s128"])
            for a in anchors:
                self.assertIn("observer.plugin.ObserverScheduler", a["serve"])
                self.assertIn("llama-3.1-8b", a["benchmark"])
                self.assertTrue(a["env"]["OBSERVER_ITERATIONS"].endswith("iterations.jsonl"))
                self.assertTrue(a["gpu_csv"].endswith("gpu.csv"))
            self.assertEqual(anchors[2]["continuation_tokens"], 2049)
            self.assertEqual(list(root.iterdir()), [path])
