"""在已经就绪的单卡服务上顺序运行一个测点，保存独立预热和正式回放。"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .schema import objects, write_row
from .workloads import ROOT, prepare

URL = "http://127.0.0.1:18002"


def run_case(root, label, case, rate, count):
    inputs = root / "inputs"
    inputs.mkdir(exist_ok=True, parents=True)
    dataset = inputs / f"{label}.jsonl"
    prepare(case, label, dataset, ROOT / "models/Qwen3-32B")
    warm = inputs / f"{label}-warm.jsonl"
    with warm.open("x") as f:
        for i, item in enumerate(list(objects(dataset))[-3:]):
            name = f"warm-{label}-{i}"
            write_row(f, dict(item, id=name, request=dict(item["request"], request_id=name, cache_salt=name)))
    for data, target, speed, n in ((warm, root / "warm" / label, "serial", 3),
                                   (dataset, root / "raw" / label, rate, count)):
        cmd = [sys.executable, str(ROOT / "bench/benchmark.py"), "--base-url", URL,
               "--model", "qwen3-32b", "--rates", speed, "--dataset", str(data),
               "--count", str(n), "--warmup", "0", "--dataset-order", "--seed", "206", "--timeout", "600",
               "--no-plot", "--out", str(target)]
        subprocess.run(cmd, check=True)
        rows = list(objects(target / f"rate_{speed}.jsonl"))
        expected = list(objects(data))[:n]
        for row, item in zip(sorted(rows, key=lambda r: r["index"]), expected, strict=True):
            if (row["error"] or row["id"] != item["id"] or row["output_tokens"] != item["request"]["max_completion_tokens"]
                    or row["input_tokens"] != item["input_tokens"]):
                raise ValueError(f"请求 {item['id']} 校验失败：{row['error']}, usage "
                                 f"{row['input_tokens']}/{row['output_tokens']}，预期 "
                                 f"{item['input_tokens']}/{item['request']['max_completion_tokens']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("label")
    ap.add_argument("case")
    ap.add_argument("rate")
    ap.add_argument("count", type=int)
    a = ap.parse_args()
    run_case(a.root, a.label, a.case, a.rate, a.count)
