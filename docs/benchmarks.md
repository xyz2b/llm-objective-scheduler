# Real-GPU Benchmarks & Honest Engineering Boundaries

**English** | [中文实测数据](benchmarks_zh.md)

This document summarizes all real-GPU validation results collected across **RTX PRO 6000 (Blackwell 96 GB)**, **H800 PCIe 80 GB**, and **4×A800-SXM4-80GB NV8**, including explicit engineering caveats and tradeoffs observed on hardware.

---

## 1. Single-GPU Multi-Objective Tuning (RTX PRO 6000 · Qwen3-32B)

On the exact same 250-request mixed workload (`vLLM 0.34.0`), declaring three different SLO objectives yields three distinct engine configurations, all meeting real-GPU targets with **1.4%–3.9%** simulator prediction error:

| Objective | Recommended (`budget/seqs`) | Real ITL P99 vs Default (`8192/1024`) | Real TTFT P99 vs Default | Real Throughput vs Default |
|---|---:|---:|---:|---:|
| Smooth Chat | `512 / 32` | **`122.0 ms` (−84.51%)** | **−15.78%** | −1.2% |
| Balanced Interactive | `1024 / 128` | **`267.4 ms` (−82.69%)** | −10.4% | **+0.56%** |
| High-Throughput Batch | `4096 / 128` | −18.1% | **−19.18%** | **+1.35%** |

---

## 2. Cross-GPU & Cross-Architecture Transfer (H800 · MoE · MLA)

- **H800 PCIe 80 GB · `Qwen3-14B` (FA3)**: 4-anchor calibration finished in **6 min 16 s**; unseen 250-request `8192/64` prediction errors: **TTFT `−3.14%`**, **ITL `−3.88%`**, **output throughput `+1.16%`** (default `8192/1024` throughput error **`+0.25%`**).
- **A800 80 GB · `DeepSeek-V2-Lite-Chat` (MLA + MoE)**: `TRITON_MLA` measured **`30.375 KiB/tok`** KV cache (`11.87%` of `Qwen3-32B`, fitting 1.605M tokens on a single card); unseen 200-request throughput error **`−0.54%`**, TTFT P99 **`−4.66%`**, TPOT P99 **`+2.85%`** (ITL P99 optimistic/overestimated by `+23.63%`).
- **4×A800 NV8 · `Qwen3-32B` (`TP=1/2/4`)**: KV capacity scaled super-linearly (`49,664 → 344,064 → 937,984` tokens; estimator error `+1.51% / +1.12%`). Cold-start & measured search both selected Chat winner `TP4×DP1 (512/32)` (**ITL P99 −68.67%**) and Batch winner `TP2×DP2 (8192/128)` (**`768.37 tok/s`**, sim error `+1.1%`, outperforming both `TP4` `699.90` and `DP4` `556.28 tok/s`).
- **4×A800 NV8 · `Qwen3-30B-A3B` (MoE `TP=1/4` + `EP`)**: Coupon-collector active-expert term cut holdout WAPE from `16.84% → 10.12%` (isolated decode `15.65% → 6.76%`), and bidirectional `mixed_graph_term ∈ {piecewise, eager}` cut 4-GPU Prefill WAPE from `~20% → 3.50% / 3.94%`.

---

## 3. 4×A800 NV8 All-5-Topology P/D Ranking (`block3_load.jsonl`, 48 Requests)

All 5 topologies ran the identical frozen workload (32× `4096→128` + 16× `256→128`, total `135,168` input tokens × `262,144 B/tok` = **`35,433,480,192 B` = 33.000 GiB**). Ranked by `TBT P99 ≤ 100 ms` feasibility first, then descending output throughput:

| Rank | Topology & Budget | Measured TBT P99 | Predicted TBT P99 (0-offset / +10 ms) | Measured tok/s | 100 ms SLO | NVLink Tx = Rx = NIXL Rx (Failures) |
|---:|---|---:|---:|---:|---|---:|
| **1** | **`2P2D` · 8192/1024** | **62.99 ms** | 50.81 / 60.81 ms | **203.46** | **PASS** | `35,433,480,192 B` / 33 GiB (0) |
| **2** | **`3P1D` · 8192/1024** | **64.00 ms** | 50.93 / 60.96 ms | **174.08** | **PASS** | `35,433,480,192 B` / 33 GiB (0) |
| **3** | **`1P3D` · 8192/1024** | **58.15 ms** | 49.97 / 60.76 ms | **142.33** | **PASS** | `35,433,480,192 B` / 33 GiB (0) |
| 4 | `4×Agg` · 1024/16 | 316.70 ms | 313.31 ms | 224.71 | FAIL | 0 B |
| 5 | `4×Agg` · 8192/1024 | 1,192.96 ms | 1,116.49 ms | 215.58 | FAIL | 0 B |
| *8A Approved* | *`2P2D` · 1024/16* | *58.94 ms* | *50.73 / 60.81 ms* | *207.70* | *PASS* | *`35,433,480,192 B` / 33 GiB (0)* |

---

## 4. 3-Wave 8K Burst Impact & 512-Token Short-Input Bypass (`waves.jsonl`, 384 Requests)

360 background short chats (`256→128`) hit by 3 waves of 8× `8192→16` long bursts at `t = 30, 90, 150 s`:

| Metric | `4×Agg 8192/1024` | `2P2D` Always-Disagg (No Warmup) | `2P2D` Always-Disagg (+ Warmup) | `2P2D` 512-Tok Bypass (+ Warmup) |
|---|---:|---:|---:|---:|
| Business OK / Sent | 384 / 384 | 384 / 384 | 384 / 384 | 384 / 384 |
| Short-Chat TTFT P99 | `221.06 ms` | `11,807.89 ms` | `14,519.97 ms` | **`241.43 ms` (−98.34%)** |
| Short-Chat TBT P99 | `108.79 ms` | **`53.86 ms`** | **`53.63 ms`** | `112.68 ms` (+110.1%) |
| Wave 1 / 2 / 3 Per-Sec TBT P99 Peak | `2,364 / 2,428 / 2,464 ms` | `209 / 61 / 66 ms` | `141 / 101 / 72 ms` | `255 / 137 / 125 ms` |
| NVLink Tx = Rx = NIXL Rx (xfers / fails) | 0 B | `70.5 GiB` (384 / 0) | `70.5 GiB` (384 / 0) | **`48.0 GiB` (24 / 0)** |

---

## 5. Online Closed-Loop Control Plane Scenarios (4×A800 NV8, 7,575 Live Requests)

| Scenario | Traffic | Real-GPU Outcome |
|---|---|---|
| **Priority Bands (`7.9`)** | 144 mixed reqs (no shedding) | EPP fallback warnings **`132 → 0`**; Chat TTFT P99 **`14.824 s → 4.024 s`** (−72.85%; still > 1 s without admitter shedding) |
| **Dual-Cycle Tidal (`A`)** | 1,650 dynamic vs 1,650 static (20×25 s windows) | **1,650/1,650 HTTP 200** both sides; 6 zero-downtime hot-reloads; **0 false switches** on 2 single-window spikes; prefix hit rate **`+7.37 pp`** (`78.95%` vs `71.58%`) |
| **Fault Rollback + TTL (`B`)** | 600 Agent reqs | `bad_route` detected at `10,608 ms` on first window → rolled back in `0.25 s` → **3 retries blocked** by blacklist → recovered to `prefix` at **`60.02 s`**; 7-entry SHA-256 `audit.jsonl` verified |
| **Live Scaling (`C`)** | 1,275 mixed reqs (`2→4→2` replicas) | Continuous 2-window 100% Batch 429 triggered single `+2` `ScaleOutSignal` → hot-expanded `endpoints.yaml` → **429 dropped to 0**, Batch Goodput **`6.00–6.04 req/s`** |
| **Hotspot & Eviction (`D`)** | 1,200 Chat + 41 background hotspot reqs | **1,200/1,200 HTTP 200**; GPU 3 routed share across Normal / Hotspot / Evicted / Recovered phases: **`75 → 2 → 0 → 75`** per 300 requests |

| Live Scaling (`2→4→2`) | GPU 3 Hotspot Bypass, Eviction & Recovery |
| :---: | :---: |
| ![Live Scaling](assets/a800_live_scaling.png) | ![Hotspot Routing](assets/a800_hotspot_eviction.png) |

---

## 6. Honest Engineering Boundaries

1. **Short-Input Bypass is a Real TTFT-vs-TBT Tradeoff**: Routing short chats locally on Decode GPUs cuts TTFT P99 by 60× (`14.52 s → 241 ms`), but mixed batching pushes TBT P99 from `53.63 ms → 112.68 ms`. Never hardcode it — let `search/cluster_grid.py` (`pd_prompt_tokens_grid`) choose based on SLO targets.
2. **Priority Scheduling Alone Cannot Survive Severe Overload**: Even with `priorityBands=[10,0,-10]` eliminating EPP FIFO fallback, Chat TTFT P99 stayed at `4.02 s` when 96 Batch requests flooded 4 GPUs without `objective-slo-admitter` shedding.
3. **In-Flight Tail After Rollback**: Fast routing rollback stops *new* requests from entering a degraded path (`193.49 ms` effective TTFT P99), while already-queued in-flight requests still drain over the next 1–2 windows (`12.42 s / 21.52 s` user-facing ledger).
4. **Live Scaling Scope**: Scenario `C` used pre-warmed vLLM workers to validate signaling, `PlannerAllocationEvent`, and live `endpoints.yaml` hot updates without modeling 30–90 s Kubernetes container cold-start weight loading.
5. **Prefill vs Decode TDP Clock Regimes**: On A800-SXM4, memory-bound Decode runs at `1,410 MHz` while compute-bound 8K BF16 Tensor Core Prefill hits the 400 W `sw_power_cap` (`0x04`) and settles at `1,275–1,290 MHz` at `61–69 °C`. `apply/thermal.py` accounts for this while keeping zero tolerance for hardware thermal slowdowns (`0x08/0x40/0x80` or `≥ 85 °C`).
