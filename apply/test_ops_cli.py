"""End-to-end tests for the unified operator CLI (`apply.ops_cli` / `llm-obj-ctl`)."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from apply.ops_cli import main as ops_main
from cost_model.profile import ROOT, metadata as validate_meta
from control_loop.topology import DeployedTopology
from observer.schema import objects
from spec import load as load_spec


def _run_cli(*argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            ops_main(list(argv))
            code = 0
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, buf.getvalue()


class OpsCliTest(unittest.TestCase):
    def test_greenfield_loop_metadata(self):
        with TemporaryDirectory() as tmp:
            args = ("init", "--mode", "greenfield", "--dir", tmp)
            meta = Path(tmp) / "meta.json"
            self.assertEqual(_run_cli(*args)[0], 0)
            original = json.loads(meta.read_bytes())["model"]
            self.assertEqual(set(original), {"served_name", "weights_path", "architecture", "max_model_len"})
            self.assertEqual(_run_cli(*args, "--num-loop-steps", "4")[0], 0)
            self.assertEqual(json.loads(meta.read_bytes())["model"], original | {"num_loop_steps": 4})
            self.assertEqual(_run_cli(*args, "--num-loop-steps", "32", "--num-hidden-layers", "8",
                                      "--num-recurrent-layers", "4", "--kv-loop-multiplier", "4")[0], 0)
            self.assertEqual(json.loads(meta.read_bytes())["model"], original | dict(
                num_hidden_layers=8, num_loop_steps=32, num_recurrent_layers=4, kv_loop_multiplier=4))

    def test_greenfield_rejects_invalid_loop(self):
        with TemporaryDirectory() as tmp:
            for flags in [("--num-loop-steps", "0"), ("--num-recurrent-layers", "4"),
                          ("--num-hidden-layers", "4", "--num-recurrent-layers", "5"),
                          ("--num-loop-steps", "4", "--kv-loop-multiplier", "5")]:
                with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(_run_cli("init", "--mode", "greenfield", "--dir", tmp, *flags)[0], 2)
                    self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_doctor_and_profiles(self):
        code, out = _run_cli("doctor")
        self.assertEqual(code, 0, out)
        self.assertIn("Core control plane is READY", out)

        code, out = _run_cli("profiles")
        self.assertEqual(code, 0, out)
        self.assertIn("qwen3_32b_a800_tp1", out)
        self.assertIn("env_qwen3_32b_rtx_pro_6000.json", out)

    def test_greenfield_init_with_and_without_profile_and_plan(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Greenfield without profile -> generates schema-valid meta.json + objective.json
            ws_custom = root / "custom"
            code, out = _run_cli(
                "init", "--mode", "greenfield", "--dir", str(ws_custom),
                "--model-name", "my-moe-30b", "--weights", "Org/My-MoE-30B",
                "--arch", "moe", "--num-experts", "128", "--top-k", "8",
                "--gpu-match", "H800", "--min-sm-mhz", "1400", "--replicas", "4",
            )
            self.assertEqual(code, 0, out)
            validate_meta(json.loads((ws_custom / "meta.json").read_text()))
            load_spec(ws_custom / "objective.json")

            # 2. Greenfield with built-in profile -> plan -> valid bundle + bash-checked ops scripts
            ws = root / "green"
            code, out = _run_cli(
                "init", "--mode", "greenfield", "--dir", str(ws),
                "--profile", "cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json",
                "--preset", "cluster-mixed-slo", "--replicas", "4",
            )
            self.assertEqual(code, 0, out)
            self.assertFalse((ws / "meta.json").exists())

            bundle = ws / "bundle"
            code, out = _run_cli(
                "plan", "--objective", str(ws / "objective.json"),
                "--profile", str(ROOT / "cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json"),
                "--out", str(bundle), "--replicas", "4",
            )
            self.assertEqual(code, 0, out)
            for fname in ("recommendation.json", "vllm_launch_plan.json", "epp_config.yaml", "endpoints.yaml"):
                self.assertTrue((bundle / fname).is_file(), f"missing {fname}")
            for script in ("start_vllm.sh", "start_gateway.sh", "warmup.sh", "stop_all.sh"):
                path = bundle / "ops" / script
                self.assertTrue(path.is_file(), f"missing ops/{script}")
                subprocess.run(["bash", "-n", str(path)], check=True)
            vllm_script = (bundle / "ops/start_vllm.sh").read_text(encoding="utf-8")
            self.assertIn("VLLM_BIN=", vllm_script)
            self.assertIn('--noproxy "*"', vllm_script)
            gw_script = (bundle / "ops/start_gateway.sh").read_text(encoding="utf-8")
            self.assertIn("ENVOY_BIN=", gw_script)

            # 3. K8s discovery mode renders ConfigMap and omits endpoints.yaml
            bundle_k8s = ws / "bundle_k8s"
            code, out = _run_cli(
                "plan", "--objective", str(ws / "objective.json"),
                "--profile", str(ROOT / "cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json"),
                "--out", str(bundle_k8s), "--replicas", "4", "--discovery-mode", "k8s",
            )
            self.assertEqual(code, 0, out)
            self.assertTrue((bundle_k8s / "k8s/epp-configmap.yaml").is_file())
            self.assertFalse((bundle_k8s / "endpoints.yaml").exists())

    def test_brownfield_init_daily_approve_rollback(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "brown"
            code, out = _run_cli(
                "init", "--mode", "brownfield", "--dir", str(ws),
                "--profile", "cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json",
                "--replicas", "4", "--scope", "epp_routing_only",
                "--max-num-batched-tokens", "2048", "--max-num-seqs", "16",
            )
            self.assertEqual(code, 0, out)
            top = DeployedTopology.from_dict(json.loads((ws / "topology.json").read_text()))
            self.assertEqual(top.mutable_scope, "epp_routing_only")
            subprocess.run(["bash", "-n", str(ws / "run_daily.sh")], check=True)

            # Adjust starting EPP weights to load_balanced so prefix trace triggers recommend_change
            top_doc = json.loads((ws / "topology.json").read_text())
            top_doc["current_epp"].update(w_prefix=0.0, w_queue=3.0, w_kv=2.0, w_running=1.0)
            (ws / "topology.json").write_text(json.dumps(top_doc, indent=2), encoding="utf-8")

            req_path = root / "requests.jsonl"
            rows = list(objects(ROOT / "spec/examples/cluster_agent_prefix.jsonl"))
            req_path.write_text(
                "\n".join(json.dumps(r | {"first_token_s": r["arrival_s"] + 0.1, "end_s": r["arrival_s"] + 0.5, "http_status": 200}) for r in rows) + "\n",
                encoding="utf-8",
            )

            adv_dir = ws / "advisories/2026-12-08"
            code, out = _run_cli(
                "daily", "--topology", str(ws / "topology.json"),
                "--objective", str(ROOT / "spec/examples/cluster_agent_prefix.json"),
                "--requests", str(req_path),
                "--archive-root", str(ws / "archive"),
                "--date", "2026-12-08",
                "--min-gain-pct", "1.0",
                "--out", str(adv_dir),
            )
            self.assertEqual(code, 0, out)
            self.assertIn("action=recommend_change", out)

            deployed = ws / "deployed"
            code, out = _run_cli(
                "approve", "--advisory", str(adv_dir / "advisory.json"),
                "--reviewer", "sre-alice", "--target-dir", str(deployed),
            )
            self.assertEqual(code, 0, out)
            self.assertTrue((deployed / "epp_config.yaml").is_file())

            code, out = _run_cli("rollback", "--advisory", str(adv_dir / "advisory.json"))
            self.assertEqual(code, 0, out)
            self.assertIn("Rolled back revision", out)


if __name__ == "__main__":
    unittest.main()
