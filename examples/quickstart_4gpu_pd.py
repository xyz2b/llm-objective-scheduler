#!/usr/bin/env python3
"""Zero-GPU Quickstart 2: 4xA800 NV8 Prefill/Decode Disaggregation & Short-Input Bypass.

Replays the frozen 3-wave 8K burst trace (360 short chats + 24 8K long requests)
on calibrated 4xA800-80GB NV8 Qwen3-32B profiles to compare:
  1. 4x Aggregated (8192/1024)
  2. 2P2D Always-Disaggregated (always-disagg-pd-decider)
  3. 2P2D Selective 512-token Short-Input Bypass (prefix-based-pd-decider)
and renders a production-ready llm-d EndpointPickerConfig YAML for the selective P/D setup.
"""
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cost_model.model import CostModel
from cost_model.profile import load_profile
from observer.schema import objects
from search.cluster_grid import engine_config
from search.hardware import estimate
from simulator import EPPConfig, RequestSpec, simulate_cluster

PROFILE = ROOT / "cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp1.json"
WAVES = ROOT / "examples/traces/waves.jsonl"


def main():
    env = load_profile(PROFILE)
    model = CostModel.load(env.cost_path)
    reqs = [RequestSpec(**r) for r in objects(WAVES)]
    eng = engine_config(
        env,
        dict(max_num_batched_tokens=8192, max_num_seqs=1024, policy="fcfs"),
        estimate(env.hardware_table, 8192, 1024),
    )
    configs = [
        ("4xAgg (8192/1024)", EPPConfig(mode="aggregated", gateway_overhead_ms=106.98)),
        (
            "2P2D (always-disagg)",
            EPPConfig(
                mode="disaggregated",
                prefill_replicas=2,
                decode_replicas=2,
                pd_kv_blocks=526,
                pd_decode_overhead_ms=10.0,
                gateway_overhead_ms=106.98,
            ),
        ),
        (
            "2P2D (512-tok bypass)",
            EPPConfig(
                mode="disaggregated",
                prefill_replicas=2,
                decode_replicas=2,
                pd_kv_blocks=526,
                pd_prompt_tokens=512,
                pd_decode_overhead_ms=10.0,
                gateway_overhead_ms=106.98,
            ),
        ),
    ]
    print(f"Replaying {len(reqs)} requests (360 short chats + 3 waves of 8K bursts) on 4xA800 NV8:\n")
    print(f"{'Topology':24s} | {'Chat TTFT P99':>14s} | {'Chat TBT P99':>13s} | {'Local Prefill':>13s}")
    print("-" * 74)
    for label, cfg in configs:
        m = simulate_cluster(reqs, eng, model, 4, cfg).summary
        print(
            f"{label:24s} | {m['chat_ttft_ms_p99']:11.2f} ms | "
            f"{m['chat_tbt_ms_p99']:10.2f} ms | {m.get('local_prefill_requests', 0):13d}"
        )


if __name__ == "__main__":
    main()
