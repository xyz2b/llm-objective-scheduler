"""阶段 6B 的选卡、四档标定与验收回归，设备及服务进程均由 CPU mock。"""
import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

from apply import deployer, thermal, validate
from spec import parse
from spec.test_spec import objective
from sweep import server
from . import calibration_cloud as cloud
from .calibrate_profile import main as calibrate
from .profile import ROOT, THERMAL_DEFAULTS


def meta(tp, ep=False):
    model = dict(served_name="test", weights_path="/weights", architecture="dense", max_model_len=8192)
    if ep:
        model.update(architecture="moe", num_experts=16, top_k=2)
    return dict(version=1, profile_id="test", model=model, gpu=dict(count=tp, name_match="test-gpu"),
                baseline=dict(tensor_parallel_size=tp, enable_expert_parallel=ep, max_num_batched_tokens=8192,
                              max_num_seqs=256, kv_cache_dtype="auto"))


def option(cmd, name):
    return cmd[cmd.index(name) + 1]


class SelectionTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(server.normalize_gpu_ids(None), ((), None))
        for value in ("03, 1", [3, 1], (3, 1)):
            self.assertEqual(server.normalize_gpu_ids(value), (("3", "1"), "3,1"))
        for value in ("", " ", "-1", "0,00", "0,0", "a", "1,", [], [1.0], [True], [-1], 0, b"1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                server.normalize_gpu_ids(value)

    def test_idle_stop_sampling_and_cool_use_selected_devices(self):
        selected = "0,1"
        with patch.object(subprocess, "check_output", side_effect=["0\n0\n", "40\n59\n", "0\n"]) as smi:
            server.gpu_idle(gpu_ids=selected)
            self.assertEqual(thermal.cool(gpu_ids=selected), 59)
            with self.assertRaisesRegex(RuntimeError, "设备数量"):
                server.gpu_idle(0, gpu_ids=selected)
        for invoked in smi.call_args_list:
            self.assertEqual(invoked.args[0][-2:], ["-i", selected])
        with TemporaryDirectory() as tmp, patch.object(server, "STATE", Path(tmp) / "state"), \
                patch.object(Path, "glob", return_value=[]), patch.object(server, "health", return_value=False), \
                patch.object(server, "gpu_idle") as idle:
            server.stop(gpu_count=2, gpu_ids=selected)
            idle.assert_called_once_with(count=2, gpu_ids=selected)
            with patch.object(subprocess, "Popen") as popen:
                popen.return_value.poll.return_value = None
                with server.gpu_samples(Path(tmp) / "gpu.csv", gpu_ids=selected):
                    pass
                cmd = popen.call_args.args[0]
                self.assertEqual(cmd, server.gpu_sample_command(gpu_ids=selected))
                self.assertEqual(option(cmd, "-i"), selected)

    def test_selected_stop_leaves_other_services_running(self):
        with TemporaryDirectory() as tmp, patch.object(server, "STATE", Path(tmp) / "state"), \
                patch.object(server, "alive", return_value=True), patch.object(server.os, "killpg") as kill_group:
            server.STATE.write_text(json.dumps(dict(pid=123, gpu_ids="1,2")))
            with self.assertRaisesRegex(RuntimeError, "GPU 绑定"):
                server.stop(gpu_ids="0,1")
            kill_group.assert_not_called()
            self.assertTrue(server.STATE.exists())

            server.STATE.unlink()
            procs = [Path(tmp) / str(pid) / "cmdline" for pid in (101, 102, 103)]
            weights = next(iter(server.MODELS.values()))[0]
            for proc, environ in zip(procs, [b"CUDA_VISIBLE_DEVICES=1", b"CUDA_VISIBLE_DEVICES=2", b""]):
                proc.parent.mkdir()
                proc.write_bytes("\0".join([str(server.VLLM), "serve", str(weights), "--host", "127.0.0.1"]).encode())
                proc.with_name("environ").write_bytes(environ)
            with patch.object(Path, "glob", return_value=procs), patch.object(server, "gpu_idle"), \
                    patch.object(server, "health", return_value=False), patch.object(server.os, "kill") as kill:
                server.stop(gpu_ids="0,1")
                kill.assert_called_once_with(101, server.signal.SIGTERM)

    def test_launch_validates_before_stop_and_reuses_only_matching_devices(self):
        with TemporaryDirectory() as tmp, patch.object(server, "stop") as stop, \
                patch.object(subprocess, "Popen") as popen, patch.object(server, "start_tick", return_value="0"), \
                patch.object(server, "alive", return_value=True), patch.object(server, "health", return_value=True), \
                patch.object(server, "STATE", Path(tmp) / "state"), patch.object(server, "urlopen") as models:
            folder = Path(tmp) / "engine"
            folder.mkdir()
            model = meta(2)["model"]
            args = ("test", {"tensor_parallel_size": 2}, folder)
            for opts in ({"gpu_count": 1}, {"gpu_count": 4}, {"extra_env": {"CUDA_VISIBLE_DEVICES": "1,0"}}):
                with self.assertRaises(ValueError):
                    server.launch(*args, model_cfg=model, gpu_ids="0,1", **opts)
            stop.assert_not_called()
            popen.assert_not_called()
            popen.return_value.pid = 111
            popen.return_value.poll.return_value = None
            models.return_value.__enter__.return_value.read.return_value = b'{"data":[{"id":"test"}]}'
            for devices in ("0,1", "0,1", "1,0"):
                server.launch(*args, model_cfg=model, gpu_ids=devices)
            self.assertEqual(stop.call_args_list, [call(gpu_count=2, gpu_ids=s) for s in ("0,1", "1,0")])
            self.assertEqual([c.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for c in popen.call_args_list], ["0,1", "1,0"])


class CalibrationTests(unittest.TestCase):
    def test_cloud_cli_plans(self):
        with TemporaryDirectory() as tmp, patch.object(cloud, "service_lock", side_effect=AssertionError):
            root = Path(tmp)
            path = root / "meta.json"
            for tp in (1, 2, 4):
                with self.subTest(tp=tp):
                    ep = tp == 4
                    ids = ",".join(map(str, range(tp)))
                    path.write_text(json.dumps(meta(tp, ep)))
                    args = ["--run-cloud", "--dry-run", "--meta", str(path), "--out", str(root / "env.json"),
                            "--gpu-ids", ids]
                    if ep:
                        args += ["--rates", "2,12,32", "--count", "40", "--timeout-minutes", "30",
                                 "--dataset", "/frozen/mixed.jsonl"]
                    with contextlib.redirect_stdout(io.StringIO()) as out:
                        calibrate(args)
                    plan = json.loads(out.getvalue())
                    self.assertEqual(len(plan), 4)
                    for entry in plan:
                        self.assertEqual(entry["env"]["CUDA_VISIBLE_DEVICES"], ids)
                        self.assertEqual(option(entry["sampling"], "-i"), ids)
                        if tp > 1:
                            self.assertEqual(option(entry["serve"], "--tensor-parallel-size"), str(tp))
                        else:
                            self.assertNotIn("--tensor-parallel-size", entry["serve"])
                        self.assertEqual("--enable-expert-parallel" in entry["serve"], ep)
                        self.assertEqual(option(entry["benchmark"], "--rates"), "2,12,32" if ep else "12")
                        self.assertEqual(option(entry["benchmark"], "--count"), "40" if ep else "32")
                        if ep:
                            self.assertEqual(option(entry["benchmark"], "--dataset"), "/frozen/mixed.jsonl")
                            self.assertIn("--cache-salt", entry["benchmark"])
                            self.assertEqual(entry["timeout_minutes"], 30)
            self.assertEqual(list(root.iterdir()), [path])

    def test_reject_before_acquiring_cloud_service(self):
        with TemporaryDirectory() as tmp, patch.object(cloud, "service_lock", side_effect=AssertionError):
            root = Path(tmp) / "unused"
            for changes in ({"gpu_ids": "0"}, {"count": 0}, {"count": 1.5}, {"timeout_minutes": float("inf")},
                            {"timeout_minutes": 0}, {"rates": ""}, {"rates": "1,1.0"}, {"rates": "nan"},
                            {"rates": "0,2"}, {"rates": "2,-1"}, {"rates": "abc"}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    cloud.collect(meta(2), root, False, False, **changes)
            invalid = meta(2)
            invalid["gpu"]["count"] = 4
            with self.assertRaisesRegex(ValueError, "tensor_parallel_size"):
                cloud.collect(invalid, root, False, False)
            self.assertFalse(root.exists())

    def test_cloud_flags_reject_from_traces_even_at_defaults(self):
        for flag, value in (("--gpu-ids", "0"), ("--rates", "12"), ("--count", "32"), ("--dataset", "frozen"),
                            ("--timeout-minutes", "15")):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                calibrate(["--from-traces", "--meta", "meta", "--out", "env", flag, value])
            self.assertIn("仅用于 --run-cloud", err.getvalue())

    def test_collect_all_rates_and_cleanup_on_incomplete_rate(self):
        selected = "0,1,2,3"
        for fault in (None, "short", "error", "missing"):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp, patch.object(cloud, "service_lock"), \
                    patch.object(subprocess, "check_output", return_value="test-gpu\n"*4) as smi, \
                    patch.object(server, "launch") as launch, patch.object(server, "gpu_samples") as samples, \
                    patch.object(server, "stop") as stop, patch.object(subprocess, "run") as bench, \
                    patch.object(cloud.time, "monotonic", side_effect=[0] + [1450]*8):
                root = Path(tmp) / "traces"
                def fake_launch(name, params, folder, **kw):
                    (folder / "service.log").touch()
                    (folder / "iterations.jsonl").write_text("{}\n")
                    return dict(cmd=server.command(name, params, model_cfg=kw["model_cfg"]))

                def fake_bench(cmd, **kw):
                    dest = Path(option(cmd, "--out"))
                    dest.mkdir()
                    for rate in option(cmd, "--rates").split(","):
                        rows = [{"error": None} for _ in range(int(option(cmd, "--count")))]
                        if rate == "32":
                            if fault == "short":
                                rows.pop()
                            if fault == "error":
                                rows[-1]["error"] = "failed"
                            if fault == "missing":
                                continue
                        (dest / f"rate_{rate}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

                launch.side_effect = fake_launch
                bench.side_effect = fake_bench
                rates = "2,12,32" if fault else "2,12,32,2.50"
                args = dict(gpu_ids=selected, rates=rates, count=40, timeout_minutes=30)
                if fault:
                    with self.assertRaisesRegex((FileNotFoundError, ValueError), "rate_32.jsonl"):
                        cloud.collect(meta(4, True), root, False, False, **args)
                else:
                    logs = cloud.collect(meta(4, True), root, False, False, **args)
                    self.assertEqual([f.parent.name for f in logs], ["default", "b512-s64", "b1024-s64", "b4096-s128"])
                    self.assertTrue(all(f.name == "service.log" and f.exists() for f in logs))
                self.assertEqual(option(smi.call_args.args[0], "-i"), selected)
                self.assertEqual(stop.call_args_list, [call(gpu_count=4, gpu_ids=selected)] * (1 if fault else 4))
                self.assertEqual(samples.call_count, stop.call_count)
                for c in samples.call_args_list:
                    self.assertEqual(c.kwargs["gpu_ids"], selected)
                for c in launch.call_args_list:
                    self.assertEqual((c.kwargs["gpu_ids"], c.kwargs["gpu_count"]), (selected, 4))
                    self.assertEqual(c.kwargs["extra_env"]["CUDA_VISIBLE_DEVICES"], selected)
                    self.assertEqual(c.kwargs["startup_timeout"], 350)
                self.assertEqual(bench.call_args.kwargs["timeout"], 350)


class ApplySelectionTests(unittest.TestCase):
    def test_tp2_validation_and_retry_on_four_gpu_host(self):
        cfg = meta(2)
        cfg["gpu"].update(THERMAL_DEFAULTS)
        cmd = server.command("test", cfg["baseline"], model_cfg=cfg["model"])
        p = dict(profile=cfg, params=cfg["baseline"], model="test", cmd=cmd)
        with TemporaryDirectory() as tmp, patch.object(validate, "experiments") as groups, \
                patch.object(validate, "source_hashes", return_value={"source": "hash"}), \
                patch.object(subprocess, "check_output") as smi, patch.object(subprocess, "Popen") as sample, \
                patch.object(server, "stop") as stop, patch.object(server, "launch") as launch, \
                patch.object(deployer, "verify_log", return_value={}), patch.object(subprocess, "run") as run, \
                patch.object(validate, "check_run", return_value={"requests_s": 1}):
            root = Path(tmp)
            rec = root / "rec.json"
            rec.write_text("{}")
            obj = parse(objective())
            jobs = {(12, 1): [(rec, obj, "baseline"), (rec, obj, "recommended")]}
            groups.return_value = [(p, jobs)]
            devices = ["test-gpu", "test-gpu", "other", "other"]

            def query(cmd, **kw):
                ids = option(cmd, "-i").split(",")
                self.assertEqual(ids, ["0", "1"])
                if "--query-gpu=temperature.gpu" in cmd:
                    return "45\n47\n"
                return "\n".join(devices[int(i)] for i in ids)

            def sample_gpu(cmd, stdout):
                self.assertEqual(option(cmd, "-i"), "0,1")
                temp = 85 if "attempt-1" in stdout.name else 59
                stdout.write(f"now, 95, 1, 1, {temp}, 2200\n"*2)
                proc = Mock()
                proc.poll.return_value = None
                return proc

            def fake_bench(cmd, **kw):
                dest = Path(option(cmd, "--out"))
                dest.mkdir()
                (dest / "rate_12.jsonl").write_text("{}\n")

            smi.side_effect, sample.side_effect, run.side_effect = query, sample_gpu, fake_bench
            launch.return_value = dict(cmd=cmd, pid=111, log="startup.log")
            with self.assertRaisesRegex(ValueError, "gpu_ids"):
                deployer.deploy(p, root / "bad", gpu_ids="0")
            stop.assert_not_called()
            self.assertFalse((root / "bad").exists())
            validate.validate([rec], root / "audit", gpu_ids="0,1")
            self.assertEqual(smi.call_count, 3)  # 型号、部署前冷却、热重试前冷却。
            self.assertEqual(sample.call_count, 2)
            self.assertEqual(stop.call_args_list, [call(gpu_count=2, gpu_ids="0,1")]*2)
            self.assertEqual((launch.call_args.kwargs["gpu_count"], launch.call_args.kwargs["gpu_ids"]), (2, "0,1"))
            audit = json.loads((root / "audit/engine-1/deployment.json").read_text())
            self.assertEqual((audit["status"], audit["gpu_ids"]), ("ready", ["0", "1"]))
            measurements = json.loads((root / "audit/measurements.json").read_text())
            self.assertEqual([r["attempt"] for r in measurements], [2, 2])

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "search/results/2026-12-06_stage6a_offline").is_dir(), "requires full historical experiment archive")
    def test_apply_cli_preserves_selected_order_in_dry_run(self):
        archive = ROOT / "search/results/2026-12-06_stage6a_offline/pcie"
        for goal, expected in (("chat", ["3,1,2,0"]), ("batch", ["3", "1", "2", "0"])):
            out = subprocess.check_output([sys.executable, "-m", "apply.cli", archive / goal / "recommendation.json",
                                           "--dry-run", "--gpu-ids", "3,1,2,0"], text=True)
            self.assertEqual([line.split()[0] for line in out.splitlines() if line.startswith("CUDA_VISIBLE_DEVICES=")],
                             ["CUDA_VISIBLE_DEVICES=" + ids for ids in expected])
