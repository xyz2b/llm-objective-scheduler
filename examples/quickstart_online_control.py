#!/usr/bin/env python3
"""Zero-GPU Quickstart 3: Online Regime Switching, Auto-Rollback & Audit Hash-Chain.

Demonstrates the Stage 8B/9 fast control loop locally without any GPU:
  1. Detects workload regime transitions with hysteresis (confirm_windows=2).
  2. Atomically hot-reloads only `schedulingProfiles` in `epp_config.yaml`.
  3. Automatically rolls back a degraded route on the first observation window,
     blacklists the faulty plan, and writes a tamper-evident SHA-256 `audit.jsonl`.
"""
import copy
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apply.epp_config import render_epp_config
from control_loop.hot_reload import FileHotReloadApplier, JsonlAuditNotificationSink, read_audit_log
from control_loop.interfaces import ApplyPlan
from control_loop.regime import RegimeDetector, WindowStats
from control_loop.switcher import OnlineSwitcher, SwitcherPolicy


def make_window(end_s: float, *, arrival_rps: float, ttft_p99: float, tbt_p99: float,
                prefix_reuse: float = 0.0, share_agent: float = 0.0) -> WindowStats:
    return WindowStats(
        window_start_s=end_s - 15.0,
        window_end_s=end_s,
        request_count=30,
        arrival_rps=arrival_rps,
        input_tokens_p50=512.0,
        input_tokens_p95=1024.0,
        output_tokens_p50=32.0,
        long_ratio=0.0,
        prefix_reuse_rate=prefix_reuse,
        class_shares={"agent": share_agent, "chat": 1.0 - share_agent},
        observed_ttft_p99_ms=ttft_p99,
        observed_tbt_p99_ms=tbt_p99,
        error_rate=0.0,
        shed_rate=0.0,
    )


def render_weights(base_rec: dict, **weights) -> str:
    doc = copy.deepcopy(base_rec)
    doc["recommended"]["epp"].update(weights)
    return render_epp_config(doc, endpoints_path="endpoints.yaml")


def main():
    with TemporaryDirectory() as tmp:
        work = Path(tmp) / "active"
        shutil.copytree(ROOT / "examples/fixtures/mixed_bundle", work)
        rec = json.loads((work / "recommendation.json").read_text(encoding="utf-8"))
        (work / "epp_config.yaml").write_text(
            render_weights(rec, w_prefix=2.0, w_queue=2.0, w_kv=5.0), encoding="utf-8"
        )
        applier = FileHotReloadApplier(work / "epp_config.yaml")
        sink = JsonlAuditNotificationSink(work / "audit")

        ts = "2026-12-08T00:00:00+00:00"
        plans = {
            "light": ApplyPlan(
                "queue", "demo", "epp_routing_only", "auto_hot_reload", ts,
                rendered_epp_yaml=render_weights(rec, w_prefix=0.5, w_queue=3.0, w_kv=2.0),
                diff={"current_epp.w_prefix": [2.0, 0.5], "current_epp.w_queue": [2.0, 3.0], "current_epp.w_kv": [5.0, 2.0]},
            ),
            "agent_prefix": ApplyPlan(
                "bad_route", "demo", "epp_routing_only", "auto_hot_reload", ts,
                rendered_epp_yaml=render_weights(rec, w_prefix=6.0, w_queue=1.0, w_kv=1.0),
                diff={"current_epp.w_prefix": [0.5, 6.0], "current_epp.w_queue": [3.0, 1.0], "current_epp.w_kv": [2.0, 1.0]},
            ),
        }
        initial = applier.apply(plans["light"])
        switcher = OnlineSwitcher(
            RegimeDetector(),
            SwitcherPolicy(confirm_windows=2, cooldown_s=0.0, observe_windows=1,
                           blacklist_ttl_s=60.0, rollback_ttft_p99_ms=1500.0),
            plans, applier, sink, active_receipt=initial, current_regime="light",
        )

        # Simulate: 2 agent windows trigger switch -> 1 degraded window triggers rollback -> retry blocked
        windows = [
            make_window(15.0, arrival_rps=2.0, ttft_p99=180.0, tbt_p99=45.0, prefix_reuse=0.95, share_agent=1.0),
            make_window(30.0, arrival_rps=2.0, ttft_p99=185.0, tbt_p99=46.0, prefix_reuse=0.95, share_agent=1.0),
            make_window(45.0, arrival_rps=2.0, ttft_p99=3800.0, tbt_p99=95.0, prefix_reuse=0.95, share_agent=1.0),
            make_window(60.0, arrival_rps=2.0, ttft_p99=190.0, tbt_p99=45.0, prefix_reuse=0.95, share_agent=1.0),
            make_window(75.0, arrival_rps=2.0, ttft_p99=185.0, tbt_p99=45.0, prefix_reuse=0.95, share_agent=1.0),
        ]
        for w in windows:
            ev = switcher.step(w)
            if ev:
                print(f"[t={w.window_end_s:4.0f}s] {ev.event_type:18s} | {ev.from_state} -> {ev.to_state} | {ev.reason}")

        verified_events = read_audit_log(work / "audit/audit.jsonl")
        print(f"\nVerified SHA-256 audit hash-chain cleanly ({len(verified_events)} events).")


if __name__ == "__main__":
    main()
