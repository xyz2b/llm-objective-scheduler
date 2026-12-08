import csv
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from apply.thermal import thermal_gate
from cost_model.profile import ROOT
from sweep.results import json_file
from . import stage9b_cloud_run as run
from .stage8c_prepare import read


class Stage9BTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_first_scene_keeps_one_engine_and_attempts_second_once(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            prep = out / "prep"
            prep.mkdir()
            json_file(prep / "historical-wave.json", {})
            json_file(prep / "validation.json", {})
            opened = []

            @asynccontextmanager
            async def engines(bundle, _prep, _logs):
                opened.append(bundle.name)
                yield

            replay = AsyncMock(side_effect=[RuntimeError("thermal"), {}])
            with (patch.object(run.cloud, "engines", engines), patch.object(run.cloud, "replay", replay),
                  patch.object(run, "check_scene"), patch.object(run.cloud, "plot_waves"),
                  self.assertRaisesRegex(RuntimeError, "单场验收失败")):
                await run.batches(prep, out, None)
            self.assertEqual(opened, ["2P2D"])
            calls = replay.await_args_list
            self.assertEqual([c.args[2] for c in calls], [s[0] + "-waves" for s in run.SCENES])
            self.assertTrue(all(c.kwargs == dict(warmup=True, exact_warmup=True) for c in calls))
            self.assertEqual([v["passed"] for v in read(out / "batch_status.json").values()], [False, True])

    def test_all_three_byte_counts_and_seven_columns_are_required(self):
        with TemporaryDirectory() as tmp:
            scene = Path(tmp)
            (scene / "bench").mkdir()
            for i in range(4):
                with (scene / f"bench/gpu-{i}.csv").open("w") as f:
                    csv.writer(f).writerow(["t", 100, 70000, 200, 60, 1410, "0x0"])
            n = 51539607552
            delta = {"2/nixl_xfer_time_seconds_count": 24, "2/nixl_bytes_transferred_sum": n,
                     "0/0/Tx": n, "2/0/Rx": n}
            result = {"classes": {k: {"ok": v} for k, v in dict(chat=360, batch=24, agent=0).items()}}
            json_file(scene / "transfer.json", delta)
            run.check_scene(scene, result, 24, n)
            json_file(scene / "transfer.json", delta | {"2/0/Rx": n - 1})
            with self.assertRaisesRegex(ValueError, "传输次数"):
                run.check_scene(scene, result, 24, n)
            (scene / "bench/gpu-2.csv").write_text("t,100,70000,200,60,1410\n")
            with self.assertRaisesRegex(ValueError, "GPU 2"):
                run.check_scene(scene, result, 24, n)

    @unittest.skipUnless((ROOT / "search/results/2026-12-08_stage9_a800_verify").is_dir(), "requires full historical experiment archive")
    def test_real_stage9b_prefill_tdp_without_low_clock_passes(self):
        base = ROOT / "search/results/2026-12-08_stage9_a800_verify"
        for scene in ("2P2D-always-warmup-waves", "2P2D-bypass512-warmup-waves"):
            for i in range(4):
                audit = thermal_gate(base / scene / f"bench/gpu-{i}.csv", max_temp_c=85,
                                     min_sm_mhz=1250, nominal_sm_mhz=1410, allow_idle=True)
                self.assertTrue(audit["passed"], (scene, i, audit))
                self.assertEqual(audit["low_clock_samples"], 0)
                self.assertEqual(audit["hardware_slowdown_samples"], 0)
