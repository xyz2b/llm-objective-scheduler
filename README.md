# LLM Objective Scheduler

[![CI](https://github.com/xyz2b/llm-objective-scheduler/actions/workflows/ci.yml/badge.svg)](https://github.com/xyz2b/llm-objective-scheduler/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/xyz2b/llm-objective-scheduler)](https://github.com/xyz2b/llm-objective-scheduler/releases)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB.svg)](pyproject.toml)
[![Go](https://img.shields.io/badge/Go-EPP_Plugins-00ADD8.svg)](epp_plugins/)
[![Zero Kernel Changes](https://img.shields.io/badge/vLLM-Unmodified_0.34.0-brightgreen.svg)](#architecture)

**English** | [中文文档](README_zh.md)

An **objective-driven tuning, routing, Prefill/Decode (P/D) disaggregation, and closed-loop control plane** built atop **unmodified** [vLLM](https://github.com/vllm-project/vllm) and [llm-d EPP](https://github.com/llm-d/llm-d-router) (Gateway API Inference Extension).

Instead of hand-tuning `max_num_batched_tokens`, `max_num_seqs`, TP/DP/EP parallelism, P/D split ratios, and EPP scorer/admission YAML by trial and error, operators declare **high-level workload SLO objectives** (e.g., *"Maximize throughput subject to Chat TTFT P99 ≤ 1 s and ITL P99 ≤ 100 ms"*). The control plane simulates candidates in milliseconds using physics-informed, hardware-calibrated cost models, synthesizes production configs, and closes the loop with daily offline approval + real-time online hot-reload, auto-rollback, and scale-out signaling.

<p align="center">
  <img src="docs/assets/demo.gif" alt="LLM Objective Scheduler 24-second CLI demo" width="880" />
</p>

---

## Highlights & Real-GPU Validation

Validated end-to-end across **3 NVIDIA GPU generations** (RTX PRO 6000 Blackwell 96 GB, H800 PCIe 80 GB, 4×A800-SXM4-80GB NV8) and **4 distinct model architectures** (Dense GQA `Qwen3-32B` / `Qwen3-14B`, Hybrid Linear+Full Attention `Qwen3.5-4B`, Sparse MoE `Qwen3-30B-A3B`, and MLA+MoE `DeepSeek-V2-Lite`):

| Capability | Hardware & Model | Measured Real-GPU Result |
|---|---|---|
| **Single-GPU Multi-Objective Tuning** | RTX PRO 6000 · `Qwen3-32B` | Same mixed trace → 3 distinct configs (`512/32`, `1024/128`, `4096/128`): Smooth Chat **ITL P99 −84.51%** (`787.8 → 122.0 ms`, sim error `1.59%`), Batch throughput **+1.35%** |
| **Cross-GPU & Cross-Arch Calibration** | H800 PCIe · `Qwen3-14B` · DeepSeek MLA · MoE `30B-A3B` | Zero-core-change 4-anchor calibration in 6 min; unseen H800 250-req error **`−3.14%` TTFT / `−3.88%` ITL / `+1.16%` tok/s**; MLA KV `30.375 KiB/tok` (`−0.54%` tok/s error) |
| **4-GPU Parallel Topology Search** | 4×A800 NV8 · `Qwen3-32B` | Blindly picks Chat winner `TP4×DP1 (512/32)` (**ITL P99 −68.67%**) and Batch winner `TP2×DP2 (8192/128)` (**`768.37 tok/s`**, sim error `+1.1%`, beating both `TP4` and `DP4`) |
| **4-GPU All-5-Topology P/D Ranking** | 4×A800 NV8 · `Qwen3-32B` + NIXL 1.5.2 | Under ITL ≤ 100 ms, exact real-GPU ranking **`2P2D` (`62.99 ms / 203.46 tok/s`) > `3P1D` (`64.00 ms / 174.08 tok/s`) > `1P3D` (`58.15 ms / 142.33 tok/s`)**; both Aggregated configs fail (`316.7 / 1,193.0 ms`). **NVLink Tx == Rx == NIXL Rx = `35,433,480,192 B` (33.000 GiB, 0 failures)** across all P/D runs |
| **8K Burst Isolation & 512-Token Bypass** | 4×A800 NV8 · 3-wave 8K burst + 360 short chats | Aggregated short-chat TBT spikes to **`2.36–2.46 s`**; `2P2D` keeps TBT P99 at **`53.86 ms`** (but queues short chats at `11.8–14.5 s` TTFT). Enabling upstream `prefix-based-pd-decider (promptTokens=512)` drops short-chat TTFT P99 by **98.34% (`14.52 s → 241.43 ms`, 60× faster)** and drops NVLink/NIXL bytes from `70.5 GiB` (384 xfers) to **`48.0 GiB` (24 xfers, exact to the byte)**, while quantifying the mixed-batch TBT tradeoff (`53.63 → 112.68 ms`) |
| **Live Closed-Loop Control Plane** | 4×A800 NV8 · Envoy 1.40.2 + Go `epp-objective` | 7,575 live requests, **0 unexpected errors**, **0 hand-edited YAMLs**: 6 zero-downtime hot-reloads with 0 false spike switches; fault rollback in 0.25 s + blacklist + 60.02 s TTL recovery (SHA-256 hash-chained `audit.jsonl`); non-stop `2→4→2` live scaling (`429 → 0`, Batch Goodput `0 → 6.04 req/s`); GPU 3 hotspot bypass (`75 → 2 → 0 → 75` per 300 reqs) |

> See [docs/benchmarks.md](docs/benchmarks.md) for full real-GPU benchmark tables, honest boundaries, and experimental methodology.

---

## Architecture

```text
                        ┌────────────────────────────────────┐
                        │   Operator SLO Objective (spec/)   │
                        │  primary goal + per-class SLOs     │
                        └─────────────────┬──────────────────┘
                                          ▼
┌─────────────────────────┐    ┌──────────────────────┐    ┌──────────────────────────┐
│  Physics Cost Model     │───▶│  Discrete-Event Sim  │───▶│  Multi-Layer Search      │
│  (cost_model/)          │    │  (simulator/)        │    │  (search/)               │
│ • Dense/Hybrid/MoE/MLA  │    │ • V1 AsyncScheduler  │    │ • Engine (budget/seqs)   │
│ • TP/EP comm + KV scale │    │ • Prefix & preemption│    │ • Parallel (TP/DP/EP)    │
│ • Auto-CV ridge & graph │    │ • Multi-replica EPP  │    │ • Cluster P/D & bypass   │
│ • 4-anchor calibration  │    │ • NIXL P/D transfer  │    │ • EPP scorer & admitter  │
└─────────────────────────┘    └──────────────────────┘    └────────────┬─────────────┘
                                                                        ▼
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                        Zero-Kernel-Change Deployment & Control                      │
│  apply/        → vLLM launch plans + llm-d EndpointPickerConfig YAML + warmup/gates │
│  epp_plugins/  → Custom Go EPP plugins (objective-classifier, objective-slo-admitter)│
│  control_loop/ → Slow Loop (daily archive, topology-aware advisor, human approval)  │
│                → Fast Loop (hysteresis regime switch, atomic hot-reload, rollback,  │
│                             SHA-256 audit chain, Dynamo SLA Planner scale signals)  │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### Real-GPU Telemetry Snapshots (4×A800 NV8)

| Dual-Cycle Tidal Hot-Reload (Dynamic vs Static) | Live Fault Injection, Rollback & 60s Blacklist Recovery |
| :---: | :---: |
| ![Tidal Hot Reload](docs/assets/a800_tidal_hot_reload.png) | ![Fault Rollback](docs/assets/a800_fault_rollback.png) |

| 3-Wave 8K Burst: `4×Agg` vs `2P2D` Isolation | `2P2D` Always-Disagg vs `512`-Token Short-Input Bypass |
| :---: | :---: |
| ![8K Burst Agg vs PD](docs/assets/a800_8k_burst_agg_vs_pd.png) | ![8K Burst Bypass 512](docs/assets/a800_8k_burst_bypass512.png) |

---

## 3-Minute Zero-GPU Quickstart

The entire core stack (`spec`, `cost_model`, `simulator`, `search`, `apply`, `control_loop`) runs on **Python 3.12 + NumPy** — no GPU required to run the quickstarts.

```bash
git clone https://github.com/xyz2b/llm-objective-scheduler.git
cd llm-objective-scheduler
./scripts/install.sh --skip-go && source .venv/bin/activate

# 1. Single-GPU multi-objective search (Smooth Chat vs High-Throughput Batch on Qwen3-32B)
python3 examples/quickstart_single_gpu.py

# 2. 4xA800 NV8 P/D disaggregation & 512-token short-input bypass on 3-wave 8K bursts
python3 examples/quickstart_4gpu_pd.py

# 3. Online regime switching, fault auto-rollback, blacklist & SHA-256 audit hash-chain
python3 examples/quickstart_online_control.py
```

### Running the Full Test Suites

```bash
# Install optional deps for HTTP benchmarking & plotting tests
pip install -e ".[all]"

# Python unit & integration tests
python3 -m unittest discover -s . -p 'test_*.py' -v
PYTHONPATH=.:bench:sweep python3 -m unittest discover -s bench -p 'test_*.py' -v
PYTHONPATH=.:bench:sweep python3 -m unittest discover -s sweep -p 'test_*.py' -v

# Go llm-d EPP plugins (with race detector, standalone against upstream llm-d-router)
cd epp_plugins && go test -count=1 -race ./...
```

---

## Production Rollout in 3 Commands

Use the one-command installer and unified operator CLI (`llm-obj-ctl`) — full Greenfield & Brownfield step-by-step instructions are in the **[Production Deployment Playbook](docs/production-deployment.md)**:

```bash
# 1. One-command install (Python venv + llm-obj-ctl + Go epp-objective + preflight doctor)
./scripts/install.sh && source .venv/bin/activate

# 2a. Brand-new cluster (Greenfield): initialize, search, validate YAML & generate startup scripts
llm-obj-ctl init --mode greenfield --dir ./my-deploy \
  --profile cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json --replicas 4
llm-obj-ctl plan --objective ./my-deploy/objective.json \
  --profile cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json --replicas 4 --out ./my-deploy/bundle
# Then launch: ./my-deploy/bundle/ops/start_vllm.sh -> start_gateway.sh -> warmup.sh

# 2b. Existing cluster (Brownfield, zero downtime): attach read-only & generate daily cron script
llm-obj-ctl init --mode brownfield --dir ./my-prod --replicas 4 --scope epp_routing_only
./my-prod/run_daily.sh 2026-12-08 /var/log/llm/requests.jsonl
```

---

## Documentation

- **[Production Deployment Playbook](docs/production-deployment.md)** — Chronological SRE guide: one-command install (`./scripts/install.sh`), Greenfield 4-step launch, Brownfield zero-downtime rollout (`llm-obj-ctl init → daily → approve → rollback`), and Day-2 cheat sheet.
- **[System Architecture, Internals & Advanced Guide](docs/architecture-and-advanced.md)** — Intuitive mental models of how calibration, simulation, data-plane routing, selective P/D bypass, and dual-speed safety guardrails work, plus power-user playbooks (`TP/DP/EP`, `exact_kv`, `backtest` drift detection, `DynamoBridge`).
- **[Configuration Files & Schema Reference](docs/configuration-reference.md)** — Field-by-field reference for Objective JSON, Environment Profile JSON, Deployed Topology JSON, `epp_config.yaml`, `endpoints.yaml`, `vllm_launch_plan.json`, online `catalog.json`, telemetry formats, and K8s/Envoy manifests.
- **[API, Data Structures & Developer Reference](docs/api-reference.md)** — Complete definitions of all 5 SPI `Protocol`s, `ValueObject` data structures, Python SDKs, Go EPP plugin hooks, HTTP wire contract, and runnable developer examples.
- **[Real-GPU Benchmarks & Honest Boundaries](docs/benchmarks.md)** — Full RTX PRO 6000, H800 PCIe, and 4×A800 NV8 benchmark tables, NVLink/NIXL byte-exact accounting, and production caveats.

---

## Repository Layout

| Directory | Purpose |
|---|---|
| `spec/` | Declarative SLO objective schema, per-class constraints, and evaluator (`examples/` included) |
| `cost_model/` | Physics-informed cost model (`dense`/`hybrid`/`moe`/`mla`), TP/EP comm modeling, 4-anchor calibrator, and 10 real-GPU calibrated profiles (`profiles/`) |
| `simulator/` | Pure-Python discrete-event simulator reproducing vLLM V1 `AsyncScheduler`, chunked prefill, KV preemption, prefix cache, multi-replica EPP, and NIXL P/D transfer |
| `search/` | Single-GPU, parallel (`TP/DP/EP`), and cluster (`Agg`/`P-D`/`pd_prompt_tokens`/EPP weights/admitter) grid search + infeasibility Pareto diagnosis |
| `apply/` | Unified operator CLI (`llm-obj-ctl` in `ops_cli.py`), vLLM launch-plan generator, `llm-d` EPP YAML renderer, pre-traffic P/D warmup probe, and GPU thermal/clock gate |
| `scripts/` | One-command installer (`install.sh`) automating venv setup, CLI installation, Go build, and preflight doctor checks |
| `epp_plugins/` | Standalone Go module implementing `objective-classifier` and `objective-slo-admitter` atop upstream `llm-d-router`, plus `ext_proc` & K8s CRD tests |
| `control_loop/` | Slow loop (daily archiving, topology auto-discovery, approval/atomic apply, walk-forward backtest) & fast loop (hysteresis regime detector, hot-reload, auto-rollback, SHA-256 audit chain, Dynamo SLA Planner bridge) |
| `observer/` | Zero-kernel-change vLLM V1 scheduler subclass plugin for per-iteration trace capture |
| `bench/` & `sweep/` | Token-ID-accurate OpenAI SSE benchmarking client, cluster replay harness, and automated sweep runner |
| `deploy/` | Kubernetes `kind` InferencePool/InferenceObjective CRD manifests and standalone Envoy configs |
| `examples/` | Runnable zero-GPU quickstart scripts, demo traces, and unit-test fixtures |

---

## License

Licensed under the [Apache License 2.0](LICENSE). Upstream projects (`vLLM`, `llm-d-router`, `gateway-api-inference-extension`) remain completely unmodified.
