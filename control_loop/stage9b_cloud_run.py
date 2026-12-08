"""用冻结的 8C 输入启动一次 2P2D，复验两场预热后的 waves。"""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import traceback

from apply.epp_config import render_epp_config
from cost_model.profile import ROOT
from sweep.results import digest, json_file
from . import stage8c_cloud_run as cloud
from .stage8c_prepare import OUT, manifest, read, verify

RESULT = ROOT / "search/results/2026-12-08_stage9_a800_verify"
HISTORY = RESULT.with_name("2026-12-08_stage8c_a800_finale")
BYPASS = "2P2D-bypass512"
SCENES = (("2P2D-always-warmup", "2P2D", 384, 75698798592),
          ("2P2D-bypass512-warmup", BYPASS, 24, 51539607552))
WATCHDOG_SECONDS = 3600


def render_bypass(dest):
    base = OUT / "bundles/2P2D"
    if not base.is_dir():
        base = ROOT / "examples/fixtures/pd_bundles/2P2D"
    cloud.stage_bundle(base, dest)
    rec = read(dest / "recommendation.json")
    rec["recommended"]["epp"]["pd_prompt_tokens"] = 512
    json_file(dest / "recommendation.json", rec)
    config = render_epp_config(rec, endpoints_path="endpoints.yaml", include_priority_bands=True)
    (dest / "epp_config.yaml").write_text(config)


def prepare(dest):
    verify(OUT)
    release = read(ROOT / "reports/stage8c_a800_finale/release-audit.json")
    if digest(OUT / "sha256.json") != release["prep_sha256"]:
        raise ValueError("8C 输入与发布回执不符")
    shutil.copytree(OUT, dest)
    bundle = dest / "bundles" / BYPASS
    render_bypass(bundle)
    check = subprocess.run(
        ["go", "test", "-v", "-count=1", "-run", "^TestStage9BMeasuredConfig$", "./test/integration"],
        cwd=ROOT / "epp_plugins", env=os.environ | {"STAGE9B_BUNDLE": str(bundle.resolve())},
        capture_output=True, text=True)
    if check.returncode or "--- PASS: TestStage9BMeasuredConfig" not in check.stdout:
        raise RuntimeError(check.stdout + check.stderr)
    curve = HISTORY / "waves.json"
    if digest(HISTORY / "sha256.json") != release["local_manifest_sha256"] or digest(curve) != read(HISTORY / "sha256.json")[curve.name]:
        raise ValueError("8C 历史波形与发布回执不符")
    json_file(dest / "historical-wave.json", read(curve)["2P2D"])
    json_file(dest / "validation.json", dict(frozen_8c_sha256=release["prep_sha256"],
              bypass_config_sha256=digest(bundle / "epp_config.yaml"), trace_sha256=digest(dest / "loads/waves.jsonl"),
              validation=check.stdout))
    json_file(dest / "sha256.json", manifest(dest))


def check_scene(folder, result, count, nbytes):
    if {k: r["ok"] for k, r in result["classes"].items()} != dict(chat=360, batch=24, agent=0):
        raise ValueError("384 条业务请求未完整成功")
    for i in range(4):
        with (folder / f"bench/gpu-{i}.csv").open() as f:
            rows = list(csv.reader(f))
        if not rows or any(len(r) != 7 or not r[6].strip().startswith("0x") for r in rows):
            raise ValueError(f"GPU {i} 缺少七列实测数据")
    delta = read(folder / "transfer.json")
    def total(key):
        return sum(v for k, v in delta.items() if k.endswith("/" + key))
    actual = [total(k) for k in ("nixl_xfer_time_seconds_count", "nixl_bytes_transferred_sum", "Tx", "Rx")]
    if actual != [count, nbytes, nbytes, nbytes]:
        raise ValueError(f"传输次数、NIXL、Tx、Rx 实测 {actual}，预期 {count} 次、各 {nbytes} 字节")


async def batches(prep, out, _reviewer):
    shutil.copyfile(prep / "validation.json", out / "validation.json")
    status, curves = {}, []
    async with cloud.engines(prep / "bundles/2P2D", prep, out / "2P2D-engines"):
        for label, bundle, count, nbytes in SCENES:
            name = label + "-waves"
            folder = out / name
            try:
                result = await cloud.replay(prep, out, name, prep / "bundles" / bundle, prep / "loads/waves.jsonl",
                                            prep / "bin/epp-objective", cloud.LAB / "bin/envoy",
                                            cloud.LAB / "models/Qwen3-32B", warmup=True, exact_warmup=True)
                check_scene(folder, result, count, nbytes)
                outcome = dict(passed=True)
            except Exception as exc:
                outcome = dict(passed=False, error=str(exc), traceback=traceback.format_exc())
                if (folder / "bench/gpu-3.csv").exists() and not (folder / "bench/thermal.json").exists():
                    try:
                        cloud.gates(folder / "bench")
                    except Exception as gate_error:
                        outcome["thermal_error"] = str(gate_error)
            folder.mkdir(exist_ok=True)
            json_file(folder / "acceptance.json", outcome)
            status[name] = outcome
            json_file(out / "batch_status.json", status)
            if (folder / "bench/requests.jsonl").is_file():
                curves.append(label)
    cloud.plot_waves(out, curves, archived={"8C 2P2D": read(prep / "historical-wave.json")})
    if not all(r["passed"] for r in status.values()):
        raise RuntimeError("9B 单场验收失败，见 batch_status.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--host", required=True)
    run.add_argument("--port", type=int, required=True)
    run.add_argument("--out", type=Path, default=RESULT)
    worker = commands.add_parser("worker")
    worker.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "worker":
        cloud.worker(OUT, args.out.resolve(), None, batch_runner=batches, expected_sources=33011,
                     watchdog=cloud.WATCHDOG_SCRIPT.format(seconds=WATCHDOG_SECONDS))
    else:
        with TemporaryDirectory() as tmp:
            prep = Path(tmp) / "prep"
            prepare(prep)
            cloud.controller(args.host, args.port, args.out, None, prep,
                             worker_module="control_loop.stage9b_cloud_run", watchdog_seconds=WATCHDOG_SECONDS, audit_transfer=True)
