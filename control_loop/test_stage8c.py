from cost_model.profile import ROOT
"""本地 4 个可排队的 SSE 后端。路由、429、文件观察器及 HTTP 转发均由真实二进制执行。"""

import argparse
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import json
from pathlib import Path
import unittest

from aiohttp import web

from observer.schema import objects
from sweep.results import digest, json_file
from . import stage8c_cloud_run as cloud
from .live_runner import plot_compare
from .stage8c_cloud_run import approval_bundle, check_scene, daily, gateway, live_scene, process, stage_bundle
from .stage8c_prepare import OUT, read, verify
from tempfile import TemporaryDirectory
from unittest.mock import patch


class MockEngine:
    def __init__(self):
        self.active = self.hits = self.queries = 0
        self.slots = asyncio.Semaphore(3)
        self.prefixes = set()
        self.prefills = self.remote_decodes = 0

    async def reset(self, req):
        self.prefixes.clear()
        return web.json_response({"success": True})

    async def metrics(self, req):
        values = dict(
            num_requests_running=min(3, self.active),
            num_requests_waiting=max(0, self.active - 2),
            kv_cache_usage_perc=min(0.95, 0.05 + self.active * 0.2),
            prefix_cache_queries_total=self.queries,
            prefix_cache_hits_total=self.hits,
        )
        return web.Response(
            text="".join(
                f"# TYPE vllm:{k} {'counter' if k.endswith('_total') else 'gauge'}\nvllm:{k} {v}\n"
                for k, v in values.items()
            )
        )

    async def chat(self, req):
        data = await req.json()
        words = data["messages"][0]["content"].split()
        if not data.get("stream") and data.get("kv_transfer_params"):
            self.prefills += 1
            return web.json_response(
                dict(
                    kv_transfer_params=dict(
                        remote_block_ids=[1], remote_engine_id="mock", remote_host="127.0.0.1", remote_port=12345
                    ),
                    usage=dict(prompt_tokens=len(words), completion_tokens=1),
                )
            )
        if data.get("kv_transfer_params", {}).get("remote_engine_id") == "mock":
            self.remote_decodes += 1
        count = data["max_tokens"]
        self.active += 1
        try:
            async with self.slots:
                prefix = tuple(words[:64])
                self.queries += 1
                self.hits += prefix in self.prefixes
                self.prefixes.add(prefix)
                await asyncio.sleep(0.015)
                res = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await res.prepare(req)

                async def frame(event):
                    await res.write(("data: " + json.dumps(event) + "\n\n").encode())

                for j in range(count):
                    await asyncio.sleep(0.003)
                    await frame(dict(choices=[dict(delta=dict(content="x"), token_ids=[j])]))
                await frame(dict(choices=[], usage=dict(prompt_tokens=len(words), completion_tokens=count)))
                await res.write(b"data: [DONE]\n\n")
                return res
        finally:
            self.active -= 1


async def dry(prep, out, epp, envoy, scenes, sidecar=None):
    verify(prep)
    out.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        mocks = []
        for port in range(8000, 8004):
            mock = MockEngine()
            mocks.append(mock)
            app = web.Application()
            app.router.add_post("/reset_prefix_cache", mock.reset)
            app.router.add_get("/metrics", mock.metrics)
            app.router.add_post("/v1/chat/completions", mock.chat)
            runner = web.AppRunner(app)
            await runner.setup()
            stack.push_async_callback(runner.cleanup)
            await web.TCPSite(runner, "127.0.0.1", port).start()
        for scene in scenes:
            if scene == "E":
                if sidecar is None:
                    raise ValueError("审批 P/D 验证需要原生 --sidecar")
                await dry_approval(prep, out, epp, envoy, sidecar, mocks)
                continue
            for mode in ("controlled", "static") if scene == "A" else ("controlled",):
                # A 的 Agent 每秒 2 条，4 秒窗可在 watcher 确认后取得至少 5 条完成样本。
                folder = await live_scene(
                    prep, out, scene, mode, epp, envoy, window_s={"A": 4, "B": 5, "C": 3, "D": 4}[scene]
                )
                check_scene(folder)
                print(folder, read(folder / "summary.json")["sent"], flush=True)
            if scene == "A":
                plot_compare([out / "A-controlled", out / "A-static"], out / "A-compare.png")
            if scene == "B":
                plot_compare([out / "B-controlled"], out / "B-rollback.png")


async def dry_approval(prep, out, epp, envoy, sidecar, mocks):
    from bench.cluster_replay import replay
    from .live_runner import URL, REPLICAS

    async def measure(bundle, label, trace="block3_load", count=48):
        folder = out / label
        folder.mkdir()
        stage_bundle(bundle, folder / "active")
        async with AsyncExitStack() as stack:
            for i, rep in enumerate(read(bundle / "vllm_launch_plan.json")["replicas"]):
                if "sidecar_cmd" in rep:
                    stack.enter_context(
                        process([sidecar, *rep["sidecar_cmd"][1:]], folder / f"sidecar{i}.log", folder)
                    )
            await stack.enter_async_context(gateway(prep, folder / "active", folder, epp, envoy))
            args = argparse.Namespace(
                tokenizer=None,
                model="qwen3-32b",
                trace=prep / "loads" / (trace + ".jsonl"),
                url=URL,
                replicas=REPLICAS,
                no_gpu=True,
                interval=0.25,
                standard_openai=False,
                out=folder / "bench",
                spec=prep / "objective.json",
            )
            summary = await replay(args)
        if sum(c["ok"] for c in summary["classes"].values()) != count:
            raise ValueError(f"{label} 缺少完整 SSE 请求")
        if "Priority band not provisioned" in (folder / "epp.log").read_text():
            raise ValueError("EPP 优先级发生回退")
        return folder

    await measure(prep / "bundles/no_shed", "7.9", "business", 144)
    measured = await measure(prep / "bundles/agg8192", "E-aggregated")
    approved = daily(prep, out, measured, "8C 本地验收", topology=True)
    if not approved:
        raise ValueError("未得到拓扑审批产物")
    name, bundle = approval_bundle(approved, measured / "active")
    target = await measure(bundle, "E-approved")
    receipt = read(approved / "advisory.json")["receipt"]
    for key, sha in receipt["files_sha256"].items():
        if digest(target / "active" / key) != sha:
            raise ValueError("实际部署与审批回执不符")
    transfers = sum(m.remote_decodes for m in mocks)
    if transfers < 48 or sum(m.prefills for m in mocks) < 48:
        raise ValueError("未观察到 sidecar 完成对应的 P/D 调用")
    json_file(
        out / "approval-proof.json",
        dict(
            layout=name,
            files_sha256=receipt["files_sha256"],
            remote_decode_calls=transfers,
            requests=48,
            transport="mock KV metadata",
        ),
    )


class Stage8CTest(unittest.TestCase):
    @unittest.skipUnless((ROOT / "control_loop/results/2026-12-08_stage8c_prep").is_dir(), "requires full historical experiment archive")
    def test_freeze(self):
        verify(OUT)
        scenes = read(OUT / "scenarios.json")
        self.assertEqual(sum(p["windows"] for p in scenes["A"]["phases"]), 20)
        rows = list(objects(OUT / "loads/waves.jsonl"))
        self.assertEqual(len(list(objects(OUT / "loads/block3_load.jsonl"))), 48)
        self.assertEqual({int(r["arrival_s"] // 60) for r in rows if r["input_tokens"] == 8192}, {0, 1, 2})

    def test_window_outcomes_use_token_intervals(self):
        from .live_runner import Window

        w = Window()
        w.arrivals = [dict(req_class="agent", input_tokens=1024, output_tokens=2, block_hashes=["a"])] * 2
        w.done = [dict(http_status=200, error=None), dict(http_status=429, error="shed")]
        w.ttft, w.tbt = [8, 12], [1, 100]
        s = w.stats(100, 2)
        self.assertEqual((s.arrival_rps, s.shed_rate, s.error_rate, s.prefix_reuse_rate), (1, 0.5, 0, 0.5))
        self.assertAlmostEqual(s.observed_tbt_p99_ms, 99.01)

    @unittest.skipUnless((ROOT / "control_loop/results/2026-12-08_stage8c_prep").is_dir(), "requires full historical experiment archive")
    def test_allocation_failure_is_retryable(self):
        from .live_runner import LiveControlRunner, iso
        from .dynamo_bridge import PlannerAllocationEvent
        from .topology import FileBundleTopologyProvider

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            active = folder / "active"
            stage_bundle(OUT / "bundles/capacity", active, 2)
            runner = LiveControlRunner(OUT, active, folder / "out", "C")
            event = PlannerAllocationEvent(
                "allocation", iso(100), "active", 4, "cluster_aggregated", None, None, "预留副本已就绪"
            )
            endpoints = (active / "endpoints.yaml").read_bytes()
            from .applier import atomic_write

            def fail(path, raw):
                if path.name == "endpoints.yaml":
                    raise OSError("模拟文件发布失败")
                atomic_write(path, raw)

            with patch("control_loop.live_runner.atomic_write", side_effect=fail), self.assertRaises(OSError):
                runner.allocate(event)
            self.assertEqual((active / "endpoints.yaml").read_bytes(), endpoints)
            self.assertIsNone(runner.bridge.allocation)
            self.assertEqual(FileBundleTopologyProvider(active).snapshot().gpu_count, 2)
            runner.allocate(event)
            self.assertEqual(FileBundleTopologyProvider(active).snapshot().gpu_count, 4)
            self.assertEqual(runner.top.gpu_count, 4)
            self.assertFalse(runner.top.current_epp["shed_enabled"])
            runner.allocate(event)
            self.assertEqual(len(list(objects(folder / "out/allocations.jsonl"))), 1)

    @unittest.skipUnless((ROOT / "control_loop/results/2026-12-08_stage8c_prep").is_dir(), "requires full historical experiment archive")
    def test_frozen_profile_calibration(self):
        from .topology import FileBundleTopologyProvider

        for name in ("agg8192", "1P3D", "2P2D", "3P1D"):
            top = FileBundleTopologyProvider(OUT / "bundles" / name).snapshot()
            self.assertEqual(top.pd_kv_blocks, 526)
            self.assertGreater(top.gateway_overhead_ms, 100)
            self.assertEqual(top.gpu_count, 4)
            self.assertEqual(
                [r["priority"] for r in top.epp_template["flowControl"]["priorityBands"]], [10, 0, -10]
            )

    @unittest.skipUnless((ROOT / "control_loop/results/2026-12-08_stage8c_prep").is_dir(), "requires full historical experiment archive")
    def test_static_linux_binaries(self):
        import struct

        for name in ("epp-objective", "pd-sidecar"):
            with (OUT / "bin" / name).open("rb") as stream:
                header = stream.read(64)
                self.assertEqual(header[:6], b"\x7fELF\x02\x01")
                self.assertEqual(struct.unpack_from("<H", header, 18), (62,))
                stream.seek(struct.unpack_from("<Q", header, 32)[0])
                size, count = struct.unpack_from("<HH", header, 54)
                types = [struct.unpack_from("<I", stream.read(size))[0] for _ in range(count)]
                self.assertNotIn(3, types)  # PT_INTERP
                self.assertNotIn(2, types)  # PT_DYNAMIC

    @unittest.skipUnless((ROOT / "control_loop/results/2026-12-08_stage8c_prep").is_dir(), "requires full historical experiment archive")
    def test_phase_durations_and_cycles(self):
        from .live_runner import LiveControlRunner

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            json_file(
                p / "scenarios.json",
                {
                    "A": dict(
                        window_s=5,
                        bundle="online",
                        cycles=2,
                        phases=[dict(load="light", windows=2), dict(load="mixed", windows=1, window_s=2)],
                    )
                },
            )
            runner = LiveControlRunner(p, OUT / "bundles/online", p / "out", "A")
            self.assertEqual(runner.edges, [0, 5, 10, 12, 17, 22, 24])

    def test_scene_failures_are_recorded_and_independent_batches_finish(self):
        @asynccontextmanager
        async def engines(bundle, prep, out):
            yield

        async def scene(prep, out, name, mode, *args, **kwargs):
            folder = out / f"{name}-{mode}"
            folder.mkdir()
            return folder

        def check(folder):
            if folder.name == "A-controlled":
                raise ValueError("切换序列不符")
            json_file(folder / "acceptance.json", dict(passed=True, requests=144))

        def gate(folder):
            if folder.name == "B-controlled":
                raise RuntimeError("温频异常")

        async def replay(prep, out, name, *args, **kwargs):
            bench = out / name / "bench"
            bench.mkdir(parents=True)
            if name == "2P2D-waves":
                raise AssertionError("缺少传输字节")
            samples = 47 if name == "agg8192" else 48
            (bench / "requests.jsonl").write_text("{}\n" * samples)
            return dict(elapsed_s=1)

        with (
            TemporaryDirectory() as tmp,
            patch.object(cloud, "engines", engines),
            patch.object(cloud, "replay", replay),
            patch.object(cloud, "live_scene", scene),
            patch.object(cloud, "gates", gate),
            patch.object(cloud, "check_scene", check),
            patch.object(cloud, "cool"),
            patch.object(cloud, "plot_compare"),
            patch.object(cloud, "plot_waves"),
            patch.object(cloud, "daily", return_value=Path(tmp)) as daily,
            patch("bench.benchmark.summarize", return_value=dict(tbt_ms_p99=90, output_tokens_s=10)),
        ):
            out = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "batch_status.json"):
                asyncio.run(cloud.batches(OUT, out, "test"))
            status = read(out / "batch_status.json")
            failures = {
                "A-controlled": "ValueError: 切换序列不符",
                "B-controlled": "RuntimeError: 温频异常",
                "agg8192": "RuntimeError: 缺少四卡排序样本",
                "2P2D-waves": "AssertionError: 缺少传输字节",
            }
            self.assertEqual({name for name, row in status.items() if not row["passed"]}, set(failures))
            for name, reason in failures.items():
                self.assertEqual(read(out / name / "acceptance.json"), status[name])
                self.assertEqual(status[name]["error"], reason)
            for name in ("7.9", "A-static", "C-controlled", "D-controlled", "agg8192-waves", "approved-replay"):
                self.assertTrue(status[name]["passed"])
            self.assertEqual(read(out / "D-controlled/acceptance.json")["requests"], 144)
            self.assertEqual([r["topology"] for r in read(out / "ranking.json")], ["agg1024", "2P2D", "3P1D", "1P3D"])
            daily.assert_called_once_with(OUT, out, out / "A-static", "test")

    def test_worker_audits_only_python_sources(self):
        from sweep import server

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            venv = root / ".venv"
            (venv / "bin").mkdir(parents=True)
            (venv / "bin/vllm").touch()
            src, library = venv / "module.py", venv / "native.so"
            src.write_text("x = 1")
            library.write_bytes(b"before")
            weights = root / "models/Qwen3-32B"
            weights.mkdir(parents=True)
            (weights / "model.safetensors").touch()
            prep = root / "prep"
            prep.mkdir()
            json_file(prep / "sha256.json", {})

            async def run(prep, out, reviewer):
                library.write_bytes(b"after")

            out = root / "out"
            with (
                patch.object(cloud, "LAB", root),
                patch.object(cloud.sys, "platform", "linux"),
                patch.object(cloud.sys, "prefix", str(venv)),
                patch.object(server, "PY", venv / "bin/python"),
                patch.dict(cloud.os.environ, STAGE8C_SHUTDOWN_ARMED="0"),
                patch("importlib.metadata.version", return_value="0.34.0"),
                patch.object(cloud, "smi", return_value=["A800"] * 4),
                patch.object(cloud, "idle", return_value=[0] * 4),
                patch.object(cloud, "batches", run),
                patch.object(cloud.subprocess, "check_output", return_value="NV8 " * 12),
                patch.object(cloud.subprocess, "run") as command,
            ):
                cloud.worker(prep, out, "test")
            command.assert_called_once_with(["sh", "-c", cloud.ARM_WATCHDOG], cwd=out, check=True)
            for phase in ("before", "after"):
                self.assertEqual(read(out / f"venv_{phase}.json"), {"module.py": digest(src)})
            self.assertEqual(read(out / "closeout.json")["venv_changed"], [])
            verify(out)

    def test_controller_checks_copy_before_poweroff(self):
        from subprocess import CalledProcessError, CompletedProcess
        from .stage8c_cloud_run import controller
        from .stage8c_prepare import manifest
        import shlex

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep, out = root / "prep", root / "out"
            prep.mkdir()
            json_file(prep / "sha256.json", {})
            actions = []

            def command(argv, **options):
                actions.append(argv[-1])
                if argv[0] == "rsync" and argv[-1] == str(out) + "/":
                    (out / "closeout.json").write_text("{}")
                    json_file(out / "sha256.json", manifest(out))
                if "/bin/kill" in argv[-1]:
                    verify(out)
                if argv[-1] == "true":
                    return CompletedProcess(argv, 255, stderr="Connection refused")
                return CompletedProcess(argv, 0)

            with patch("control_loop.stage8c_cloud_run.subprocess.run", side_effect=command), patch("time.sleep"):
                controller("local-test", 22, out, "dry-run", prep)
            self.assertEqual(actions[-3:], ["true"] * 3)
            self.assertIn('/bin/kill -- "-$(cat watchdog.pid)"', actions[-4])
            self.assertIn("/usr/bin/shutdown && exit 0", actions[-4].splitlines())
            self.assertEqual(read(root / "out-receipt.json")["files"], 1)
            arm = shlex.split(actions[0])[-1]
            self.assertIn("nohup setsid sh -c 'sleep 7200 && /usr/bin/shutdown'", arm)
            self.assertIn("echo $! > watchdog.pid", arm)

            def corrupt_download(argv, **options):
                result = command(argv, **options)
                if argv[0] == "rsync" and argv[-1] == str(out) + "/":
                    (out / "closeout.json").write_text("corrupt")
                return result

            actions.clear()
            out = root / "corrupt"
            with patch.object(cloud.subprocess, "run", side_effect=corrupt_download), self.assertRaisesRegex(
                ValueError, "SHA-256"
            ):
                controller("local-test", 22, out, "dry-run", prep)
            self.assertEqual(actions[-1], str(out) + "/")
            self.assertFalse(any("/bin/kill" in action for action in actions))

            def failed_upload(argv, **options):
                if argv[0] == "rsync":
                    raise CalledProcessError(23, argv)
                return command(argv, **options)

            with patch("control_loop.stage8c_cloud_run.subprocess.run", side_effect=failed_upload):
                with self.assertRaises(CalledProcessError):
                    controller("local-test", 22, root / "failed", "dry-run", prep)
            self.assertEqual(actions[-1], "/usr/bin/shutdown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prep", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epp", type=Path, required=True)
    parser.add_argument("--envoy", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path)
    parser.add_argument("--scenes", default="ABCD")
    args = parser.parse_args()
    asyncio.run(
        dry(
            args.prep,
            args.out.resolve(),
            args.epp.resolve(),
            args.envoy.resolve(),
            args.scenes,
            args.sidecar.resolve() if args.sidecar else None,
        )
    )
