"""在已开机的实验卡上集中完成三目标对照，按配置合并服务，按速率复用基线。"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from cost_model.profile import DEFAULT_PROFILE, THERMAL_DEFAULTS, load_profile
from spec import evaluate_metrics, parse
from sweep import server
from sweep.results import BENCH, check_run, digest, json_file
from .deployer import deploy, plan, service_lock
from .thermal import ThermalFailure, measure

DATA = BENCH.parent / "sweep/datasets/mixed.jsonl"


def benchmark(dest, rate, count, model=None, dataset=DATA, *, gpu_ids=None, extended=False):
    if model is None:
        model = load_profile(DEFAULT_PROFILE).model["served_name"]
    data = dest / "data"
    salt = uuid.uuid4().hex
    cmd = [str(server.PY), str(BENCH / "benchmark.py"), "--base-url", server.URL, "--model", model,
           "--dataset", str(dataset), "--rates", str(rate), "--count", str(count), "--seed", "206", "--warmup", "3",
           "--cache-salt", salt, "--dataset-order", "--no-plot", "--out", str(data)]
    json_file(dest / "invocation.json", dict(cmd=cmd, seed=206, dataset_sha256=digest(dataset)))
    with (dest / "bench.log").open("w") as log, server.gpu_samples(dest / "gpu.csv", gpu_ids=gpu_ids, extended=extended):
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    spec = dict(model=model, workload="mixed", rate=rate, count=count, seed=206,
                ttft_slo_ms=1000, tpot_slo_ms=50)
    os.link(dest / "gpu.csv", data / "gpu.csv")
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    metrics = check_run(data, spec, rows)
    (data / "gpu.csv").unlink()
    (data / f"rate_{rate}.jsonl").rename(dest / "requests.jsonl")
    return metrics


def experiments(paths, dataset=DATA, profile=None):
    groups = {}
    names = set()
    sha = digest(dataset)
    with dataset.open("rb") as stream:
        dataset_count = sum(1 for _ in stream)
    for path in paths:
        report = json.loads(path.read_text())
        obj = parse(report["objective"])
        workload = obj.workload
        source = report.get("input", {})
        count = workload.get("count", dataset_count)
        if (report.get("deployable_only") is not True or workload.get("name") != "mixed" or
                source.get("sha256") != sha or source.get("seed") != 206 or
                not 0 < count <= dataset_count or count != source.get("count") or obj.name in names):
            raise ValueError("真机实验需要独立命名、冻结 mixed 输入且口径一致的可部署搜索结果")
        names.add(obj.name)
        for role in ("recommended", "baseline"):
            p = plan(report, baseline=role == "baseline", profile=profile)
            if "replicas" in p:
                raise ValueError("多副本推荐请使用 apply --dry-run 核验")
            group, jobs = groups.setdefault((tuple(p["cmd"]), json.dumps(p["profile"], sort_keys=True)), (p, {}))
            job = jobs.setdefault((float(workload["rate"]), count), [])
            job.append((path, obj, role))
    return groups.values()


def source_hashes():
    root = server.PY.parent.parent
    files = {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*.py")) if p.is_file()}
    if not files:
        raise ValueError("未找到环境中的 Python 源文件")
    return files


def check_gpu(gpu, cfg):
    devices = [line.split(",")[0].strip() for line in gpu.splitlines()]
    if len(devices) != cfg["count"] or any(cfg["name_match"] not in device for device in devices):
        raise ValueError(f"设备与标定档不符，预期 {cfg['count']} × {cfg['name_match']}，实际 {devices}")


def validate(paths, out, *, dataset=DATA, profile=None, gpu_ids=None):
    groups = experiments(paths, dataset, profile)
    for p, _ in groups:
        server.normalize_gpu_ids(gpu_ids, count=p.get("gpu_count", p["profile"]["gpu"]["count"]))
    selection = {"gpu_ids": gpu_ids} if gpu_ids is not None else {}
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version",
                                   "--format=csv,noheader,nounits", *server.gpu_selector(gpu_ids)], text=True).strip()
    for p, _ in groups:
        check_gpu(gpu, p["profile"]["gpu"] | {"count": p.get("gpu_count", p["profile"]["gpu"]["count"])})
    json_file(out / "hardware.json", dict(gpu=gpu, started_utc=started))
    for i, path in enumerate(paths, 1):
        folder = out / f"objective-{i}"
        folder.mkdir()
        shutil.copyfile(path, folder / "recommendation.json")
    before = source_hashes()
    json_file(out / "venv_before.json", before)
    cases = []
    try:
        for i, (p, jobs) in enumerate(groups, 1):
            engine = out / f"engine-{i}"
            deploy(p, engine, **selection)
            for (rate, count), objectives in jobs.items():
                run = engine / f"rate-{rate}-n{count}"
                try:
                    cfg = p["profile"]["gpu"]
                    limits = {k: cfg[k] for k in (*THERMAL_DEFAULTS, "nominal_sm_mhz", "max_power_cap_low_ratio") if k in cfg}
                    kwargs = {} if limits == THERMAL_DEFAULTS else {"thermal_cfg": limits}
                    sampling = selection | ({"extended": True} if "nominal_sm_mhz" in limits else {})
                    record = measure(run, lambda dest: benchmark(dest, rate, count, p["model"], dataset, **sampling),
                                     **kwargs, **selection)
                except ThermalFailure as exc:
                    json_file(run / "excluded.json", dict(reason=str(exc)))
                    continue
                for _, obj, role in objectives:
                    cases.append(dict(name=obj.name, role=role, run=str(run.relative_to(out)),
                                      **record, evaluation=evaluate_metrics(record["metrics"], obj)))
                json_file(out / "measurements.json", cases)
        if len(cases) != 2 * len(paths):
            raise RuntimeError("部分测点未通过热门禁，见各场 excluded.json")
    finally:
        try:
            server.stop(gpu_count=len(gpu.splitlines()), **selection)
        finally:
            after = source_hashes()
            json_file(out / "venv_after.json", after)
            changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
            json_file(out / "source_audit.json", dict(count=len(before), changed=changed,
                                                    finished_utc=datetime.now(timezone.utc).isoformat()))
            with (out / "SHA256SUMS").open("w") as hashes:
                for path in sorted(out.rglob("*")):
                    if path.is_file() and path != out / "SHA256SUMS":
                        hashes.write(f"{digest(path)}  {path.relative_to(out)}\n")
            if changed:
                raise RuntimeError("云端 Python 源文件发生变化，见 source_audit.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recommendations", nargs="+", type=Path)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--gpu-ids", help="按顺序选用的物理 GPU 卡号，逗号分隔")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    with service_lock():
        validate(args.recommendations, args.out, dataset=args.dataset, profile=args.profile, gpu_ids=args.gpu_ids)
