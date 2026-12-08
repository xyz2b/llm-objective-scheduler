#!/usr/bin/env python3
"""Zero-GPU Quickstart 1: Single-GPU objective-driven parameter search.

Given the exact same mixed workload on Qwen3-32B (RTX PRO 6000 96GB), declare
two different SLO objectives (Smooth Chat vs High-Throughput Batch) and watch
the simulator automatically pick completely different vLLM engine settings.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apply.deployer import plan
from observer.schema import objects
from search.grid import search
from simulator import RequestSpec
from spec import parse

TRACE = ROOT / "sweep/datasets/mixed.jsonl"
SPECS = [
    ROOT / "spec/examples/obj1_smooth_chat.json",
    ROOT / "spec/examples/obj3_high_throughput_batch.json",
]


def main():
    raw = list(objects(TRACE))[:250]
    requests = [
        RequestSpec(
            req_id=r["id"],
            arrival_s=i / 1.5,
            input_tokens=r["input_tokens"],
            output_tokens=r["request"]["max_completion_tokens"],
        )
        for i, r in enumerate(raw)
    ]
    print(f"Loaded {len(requests)} mixed requests (arrival rate = 1.5 req/s)\n")
    for path in SPECS:
        spec = parse(json.loads(path.read_text(encoding="utf-8")))
        res = search(spec, requests)
        base = res["baseline"]
        rec = res["recommended"]
        launch = plan(res)
        print(f"=== Objective: {spec.name} ({spec.description}) ===")
        print(
            f"  Baseline (default {base['params']['max_num_batched_tokens']}/{base['params']['max_num_seqs']}): "
            f"ITL P99 = {base['metrics']['tbt_ms_p99']:.1f} ms | "
            f"TTFT P99 = {base['metrics']['ttft_ms_p99']:.1f} ms | "
            f"Throughput = {base['metrics']['output_tokens_s']:.1f} tok/s"
        )
        print(
            f"  Recommended ({rec['params']['max_num_batched_tokens']}/{rec['params']['max_num_seqs']}): "
            f"ITL P99 = {rec['metrics']['tbt_ms_p99']:.1f} ms | "
            f"TTFT P99 = {rec['metrics']['ttft_ms_p99']:.1f} ms | "
            f"Throughput = {rec['metrics']['output_tokens_s']:.1f} tok/s"
        )
        print(f"  Generated vLLM diff vs default: {launch['diff_from_default']}\n")


if __name__ == "__main__":
    main()
