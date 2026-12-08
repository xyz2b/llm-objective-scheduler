"""核验逐请求记录与采样，发布可复查的断点和汇总。"""
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(BENCH))
from benchmark import summarize, summarize_metrics

REPRO = ("requests_s", "output_tokens_s", "ttft_ms_p50", "ttft_ms_p99",
         "tbt_ms_p50", "tbt_ms_p99", "tpot_ms_p50", "tpot_ms_p99")
METRICS = ("num_requests_running_peak", "kv_cache_usage_perc_peak", "num_preemptions_total_delta",
           "prefix_cache_hits_total_delta")
GPU_FIELDS = ("timestamp", "utilization.gpu", "memory.used", "power.draw", "temperature.gpu", "clocks.current.sm")


GPU_FIELDS_EXTENDED = (*GPU_FIELDS, "clocks_throttle_reasons.active")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_file(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def csv_file(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def expected_count(task, seed, size):
    if "count" in task:
        n = task["count"]
    else:
        rng = random.Random(seed + 1)
        n, t = 0, 0.0
        while n <= size:
            t += rng.expovariate(task["rate"])
            if t >= task["duration"]:
                break
            n += 1
    if not 0 < n <= size:
        raise ValueError(f"预计发送 {n} 条，独立输入共 {size} 条，请调整采样数或时长")
    return n


def check_run(path, spec, items):
    rate = str(spec["rate"])
    raw = path / f"rate_{rate}.jsonl"
    metrics = path / f"rate_{rate}_metrics.jsonl"
    with (path / "summary.csv").open() as f:
        summary, = csv.DictReader(f)
    rows = sorted(map(json.loads, raw.read_text().splitlines()), key=lambda r: r["index"])
    count = expected_count(spec, spec["seed"], len(items))
    if (len(rows) != count or int(summary["sent"]) != count or int(summary["ok"]) != count
            or summary["rate"] != rate or summary["model"] != spec["model"]):
        raise ValueError("请求明细数量、成功数、速率或模型不符")
    for i, r in enumerate(rows):
        item = items[i]
        if (r["id"] != item["id"] or r["index"] != i or r["error"]
                or r["input_tokens"] != item["input_tokens"]
                or r["output_tokens"] != item["request"]["max_completion_tokens"]
                or len(r["token_s"]) != len(r["token_ids"]) or len(r["token_s"]) != r["output_tokens"]):
            raise ValueError(f"请求 {i} 的 ID、usage 或 token 明细不符")
    seconds = float(summary["seconds"])
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("计时无效")
    stats = summarize(rows, seconds, spec["ttft_slo_ms"], spec["tpot_slo_ms"])
    samples = list(map(json.loads, metrics.read_text().splitlines()))
    server = summarize_metrics(samples)
    if len(samples) < 2 or server["metrics_errors"] or any(server[k] is None for k in METRICS):
        raise ValueError("服务端指标缺失")
    if any(not all(k in sample["values"] for k in ("num_preemptions_total", "prefix_cache_hits_total"))
           for sample in (samples[0], samples[-1])):
        raise ValueError("缺少首末计数器样本")
    for key, value in (stats | server).items():
        if value is not None and not math.isclose(float(summary[key]), value, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError(f"明细与 summary.csv 的 {key} 不符")
    with (path / "gpu.csv").open() as f:
        gpu = list(csv.reader(f, skipinitialspace=True))
    if not gpu or any(len(r) not in (len(GPU_FIELDS), len(GPU_FIELDS_EXTENDED)) or not r[0]
                      or any(not math.isfinite(float(v)) for v in r[1:6])
                      or len(r) == 7 and int(r[6], 0) < 0 for r in gpu):
        raise ValueError("GPU 采样缺失或有无效行")
    extra = {}
    if spec["workload"] == "mixed":
        for kind in ("short", "long"):
            subset = [r for r, item in zip(rows, items) if item["kind"] == kind]
            split = summarize(subset, seconds)
            for field in ("sent", "ttft_ms_p50", "ttft_ms_p99", "tbt_ms_p50", "tbt_ms_p99"):
                extra[f"{kind}_{field}"] = split[field]
    return stats | server | extra | {"gpu_samples": len(gpu)}


def key_for(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def verified(path, spec=None):
    try:
        rec = json.loads((path / "complete.json").read_text())
        checksum = rec.pop("checksum")
        if key_for(rec) != checksum:
            return None
        if (spec is not None and rec["spec"] != spec) or key_for(rec["spec"]) != path.name:
            return None
        if not rec["files"] or any(digest(path / f) != sha for f, sha in rec["files"].items()):
            return None
        return rec["spec"] | rec["summary"] | {"run_dir": str(path.name + "/" + rec["attempt"])}
    except (OSError, KeyError, TypeError, ValueError):
        return None


def collect(root):
    rows = []
    for path in sorted((root / "runs").glob("*/complete.json")):
        row = verified(path.parent)
        if row is None:
            raise ValueError(f"断点校验失败 {path}")
        rows.append(row)
    return rows


def repro(rows):
    if len(rows) != 2:
        raise ValueError("需要两次独立的 mixed 复跑")
    a, b = sorted(rows, key=lambda r: r["phase"])
    if {a["phase"], b["phase"]} != {"repeat1", "repeat2"} or a["workload"] != "mixed":
        raise ValueError("需要 mixed 的 repeat1 和 repeat2")
    for key in ("model", "config_id", "default", "workload", "rate", "count", "duration", "seed",
                "dataset_sha256", "max_num_seqs", "max_num_batched_tokens", "kv_cache_dtype",
                "engine_id", "protocol_sha256"):
        if a.get(key) != b.get(key):
            raise ValueError(f"复跑条件 {key} 不一致")
    if not a["default"] or a["salt"] == b["salt"]:
        raise ValueError("复跑需要默认配置及独立 cache_salt")
    return {k: abs(b[k] - a[k]) / abs(a[k]) if a[k] else (0 if not b[k] else math.inf) for k in REPRO}

