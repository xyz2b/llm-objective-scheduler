"""V2.0 的 CPU 回归和原生 pd-sidecar 环回联调。"""
import asyncio
from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer, unused_port

from apply.deployer import warmup_cluster
from apply.epp_config import render_epp_config, yaml_lines
from apply.thermal import busy_samples, thermal_gate
from cost_model.profile import ROOT
FINAL = ROOT / "search/results/2026-12-08_stage8c_a800_finale"
try:
    from reports.stage9_replay import replay_b
except ImportError:
    replay_b = None
from search.cluster_grid import cluster_configs, search
from search.test_cluster_grid import ENGINE, TRACE, example
from simulator import EPPConfig, simulate_cluster
from simulator.test_simulator import BASE, Constant, spec
from . import stage8b_demo
from .archive import _gpu_rows
from .live_runner import CompletionStats
from sweep.results import json_file
from .stage8c_cloud_run import wait_backends, warmup_bundle
from .stage8c_prepare import OUT, read
from .test_stage8b import window
from .test_stage8c import MockEngine

PD = EPPConfig(mode="disaggregated", prefill_replicas=1, decode_replicas=1)


class RoutingTests(unittest.TestCase):
    def test_threshold_and_selected_decoder_suffix(self):
        cfg = replace(PD, pd_prompt_tokens=4, pd_non_cached_tokens=2)
        requests = [spec("a", 3), spec("b", 4, at=1, prefix_tokens=4),
                    spec("c", 5, at=2, prefix_tokens=4), spec("d", 6, at=3, prefix_tokens=4)]
        result = simulate_cluster(requests, BASE, Constant(), 2, cfg)
        self.assertEqual([r["prefill_replica_id"] for r in result.records], [None, 0, None, 0])
        self.assertEqual(result.summary["local_prefill_requests"], 2)
        self.assertEqual(result.summary["per_replica"][0]["accepted"], 2)

    def test_hybrid_remote_prefix_excluded(self):
        engine = replace(BASE, architecture="hybrid", hybrid_align_tokens=2)
        result = simulate_cluster([spec("a", 4, prefix_tokens=4), spec("b", 4, at=1, prefix_tokens=4)],
                                  engine, Constant(), 2, replace(PD, pd_prompt_tokens=4))
        self.assertEqual(result.summary["local_prefill_requests"], 0)

    def test_overhead_only_on_decoder_steps(self):
        for config, n, expected in ((PD, 2, [100, 110]), (EPPConfig(), 1, [100])):
            result = simulate_cluster([spec("x", 4, 4)], BASE, Constant(), n,
                                      replace(config, pd_decode_overhead_ms=10), record_steps=True)
            for steps, ms in zip(result.steps_by_replica, expected, strict=True):
                self.assertTrue(steps)
                self.assertTrue(all(abs((s.end_s - s.start_s) * 1000 - ms) < 1e-8 for s in steps))

    def test_invalid_thresholds_and_grid(self):
        for bad in (dict(pd_prompt_tokens=True), dict(pd_non_cached_tokens=-1), dict(pd_decode_overhead_ms=-1),
                    dict(pd_decode_overhead_ms=float("inf"))):
            with self.assertRaises(ValueError):
                replace(PD, **bad)
        for grid in ([], [0, 0], [False], [2.5]):
            with self.assertRaises(ValueError):
                cluster_configs({"mode": "auto"}, 2, {}, grid)

    def test_search_margin_and_historical_yaml(self):
        settings = ENGINE | dict(pd_prompt_tokens_grid=[0, 256, 512], safety_margin_pct=15,
                                 epp=dict(scorer_profiles=["llm_d_default"], shed_profiles=["no_shed"]))
        objective = example(cluster=dict(mode="disaggregated", replicas=2), search_space=settings,
                            constraints=[dict(metric="ttft_ms_p99", op="<=", threshold=1000),
                                         dict(metric="shed_rate", op="<=", threshold=.2)])
        result = search(objective, TRACE)
        self.assertEqual([r["epp"].get("pd_prompt_tokens", 0) for r in result["candidates"]], [0, 256, 512])
        row = result["candidates"][0]
        self.assertEqual([c["limit"] for c in row["strict"]["constraints"]], [850, .2])
        self.assertEqual(row["raw"]["constraints"][0]["limit"], 1000)
        bundle = ROOT / "examples/fixtures/pd_bundles/2P2D"
        doc = read(bundle / "recommendation.json")
        self.assertEqual(render_epp_config(doc, endpoints_path="endpoints.yaml", include_priority_bands=True),
                         (bundle / "epp_config.yaml").read_text())
        doc["recommended"]["epp"].update(pd_prompt_tokens=512, pd_non_cached_tokens=257, prefix_source="exact_kv")
        yaml = render_epp_config(doc)
        for value in ("nonCachedTokens: 257", "type: approx-prefix-cache-producer", "type: precise-prefix-cache-producer"):
            self.assertIn(value, yaml)


class ObservationTests(unittest.TestCase):
    def switcher(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        catalog = read(ROOT / "examples/fixtures/stage8b/catalog.json")
        catalog["policy"].update(confirm_windows=1, observe_windows=1, rollback_ttft_p99_ms=500)
        sw = stage8b_demo._switcher(folder, folder / "log", catalog)
        self.assertEqual(sw.step(window(1)).event_type, "switch")
        return sw

    def test_small_cohort_defers_and_global_errors_take_precedence(self):
        for errors, expected in ((.05, None), (.051, "rollback")):
            sw = self.switcher()
            stats = CompletionStats(**window(2, observed_ttft_p99_ms=800).to_dict(), completed=4, valid_samples=4)
            event = sw.step(stats, window(2, error_rate=errors))
            self.assertEqual(event.event_type if event else None, expected)
            if not event:
                self.assertEqual(sw.observing_remaining, 1)
                self.assertEqual(sw.step(window(3), window(3, observed_ttft_p99_ms=10000)).event_type, "verified")

    def test_effective_latency_trips_at_five(self):
        sw = self.switcher()
        stats = CompletionStats(**window(2, observed_ttft_p99_ms=501).to_dict(), completed=5, valid_samples=5)
        self.assertEqual(sw.step(stats, window(2)).event_type, "rollback")

    @unittest.skipUnless(replay_b is not None and FINAL.is_dir(), "requires full historical experiment archive")
    def test_b_ack_and_completion_cohorts(self):
        replay = replay_b()
        _, _, _, current, total, effective, all_ttft, *_ = replay["windows"][2]
        self.assertEqual((current, total), (27, 41))
        self.assertAlmostEqual(effective, 193.49, places=2)
        self.assertGreater(all_ttft, 12000)
        self.assertGreater(replay["windows"][3][6], 21500)
        self.assertEqual(sum(r[4] for r in replay["windows"]) + replay["drain"], 600)


class ThermalTests(unittest.TestCase):
    @unittest.skipUnless(FINAL.is_dir(), "requires full historical experiment archive")
    def test_real_six_columns(self):
        path = FINAL / "agg8192-waves/bench/gpu-3.csv"
        audit = thermal_gate(path, min_sm_mhz=1250, nominal_sm_mhz=1410)
        self.assertTrue(audit["passed"])
        self.assertFalse(thermal_gate(path, min_sm_mhz=1250)["passed"])
        self.assertEqual((audit["busy_samples"], audit["median_sm_mhz"], audit["max_temp_c"]), (184, 1410, 75))
        self.assertEqual((audit["power_cap_only_low_samples"], audit["unknown_reason_low_samples"]), (0, 4))
        self.assertEqual(audit["low_clock_ratio"], 4/184)

    def test_clock_mask_temperature_and_ratio_boundaries(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.csv"
            def check(temp=75, median=1410, low=3, mask=4, extra=""):
                path.write_text(f"1,90,78000,406,{temp},{median},0x04\n" * (100-low)
                                + f"2,90,78000,406,{temp},1230,{hex(mask)}\n" * low + extra)
                return thermal_gate(path, min_sm_mhz=1250, nominal_sm_mhz=1410)
            self.assertEqual(check()["power_cap_only_low_samples"], 3)
            self.assertTrue(check(median=1339.5)["passed"])
            for values in (dict(temp=85), dict(temp=88), dict(median=1260), dict(low=4), dict(mask=0),
                           dict(mask=12), dict(mask=0x40), dict(mask=0x80), dict(extra="3,0,0,80,30,700,8\n")):
                with self.subTest(values=values):
                    self.assertFalse(check(**values)["passed"])
            self.assertEqual(len(list(busy_samples(path))), 100)
            self.assertEqual(list(_gpu_rows(path))[-1].throttle_mask, 8)
            path.write_text("1,0,0,80,88,700,0x0\n")
            self.assertFalse(thermal_gate(path, nominal_sm_mhz=1410, allow_idle=True)["passed"])


class WarmupTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)

    async def backend(self, mode="ok"):
        mock = MockEngine()
        async def metrics(req):
            if mode == "missing":
                return web.Response(text="")
            n = mock.remote_decodes
            return web.Response(text=f'vllm:nixl_xfer_time_seconds_count{{engine="0"}} {n}\n'
                                     f'vllm:nixl_num_failed_transfers_total {int(mode == "fail" and mock.queries > 0)}\n')
        app = web.Application()
        app.router.add_get("/metrics", metrics)
        app.router.add_post("/v1/chat/completions", mock.chat)
        server = TestServer(app, host="127.0.0.1")
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return mock, server

    async def test_aggregated_receipt_excludes_business_files(self):
        mock, server = await self.backend()
        url = str(server.make_url("/v1/chat/completions"))
        report = await warmup_cluster(url, model="mock", num_replicas=3, out=self.folder)
        self.assertEqual((mock.queries, len(report["requests"])), (3, 3))
        self.assertTrue(all(r["output_tokens"] == 1 and r["input_tokens"] == 1 for r in report["requests"]))
        self.assertEqual(list(self.folder.iterdir()), [self.folder / "warmup.json"])
        self.assertTrue(read(self.folder / "warmup.json")["passed"])

    async def test_nixl_zero_missing_and_failed(self):
        for mode, error in (("missing", ValueError), ("fail", RuntimeError), ("ok", TimeoutError)):
            with self.subTest(mode=mode):
                _, server = await self.backend(mode)
                with self.assertRaises(error):
                    await warmup_cluster(str(server.make_url("/v1/chat/completions")), model="mock",
                                         prefill_replicas=1, decode_replicas=1, timeout_s=.4, out=self.folder,
                                         decoder_metrics_urls=[str(server.make_url("/metrics"))])
                self.assertFalse(read(self.folder / "warmup.json")["passed"])

    @unittest.skipUnless((OUT / "bin/pd-sidecar").is_file() or shutil.which("pd-sidecar"), "requires native pd-sidecar binary")
    async def test_native_sidecar_prefill_and_remote_decode(self):
        binary = os.getenv("PD_SIDECAR_BIN") or shutil.which("pd-sidecar")
        if not binary:
            binary = self.folder / "pd-sidecar"
            subprocess.run(["go", "build", "-mod=readonly", "-o", binary, "./cmd/pd-sidecar"],
                           cwd=ROOT.parent / "llm-d-router", check=True)
        providers = [await self.backend() for _ in range(2)]
        dec, backend = await self.backend()
        port = unused_port()
        with (self.folder / "sidecar.log").open("w") as log:
            proc = subprocess.Popen([binary, f"--port={port}", f"--model-server-port={backend.port}",
                                     "--kv-connector=nixlv2", "--secure-serving=false"], stdout=log, stderr=log)
            try:
                await asyncio.wait_for(wait_backends([proc], [port]), timeout=10)
                active = self.folder / "active"
                active.mkdir()
                prefills = [server.port for _, server in providers]
                json_file(active / "vllm_launch_plan.json", dict(model="mock", replicas=[
                    *(dict(role="prefill", port=p) for p in prefills), dict(role="decode", port=backend.port)]))
                endpoints = [dict(address="127.0.0.1", port=p) for p in (*prefills, port)]
                (active / "endpoints.yaml").write_text("\n".join(yaml_lines(dict(endpoints=endpoints))))
                report = await warmup_bundle(active, self.folder)
            finally:
                proc.terminate()
                proc.wait(timeout=10)
        self.assertEqual([p.prefills for p, _ in providers], [1, 1])
        self.assertEqual(dec.remote_decodes, 2)
        self.assertEqual(next(iter(report["decoder_deltas"].values())),
                         dict(nixl_xfer_time_seconds_count=2, nixl_num_failed_transfers_total=0))
        self.assertEqual([r["input_tokens"] for r in report["requests"]], [2048, 2048])
