# Production Deployment Playbook

**English** | [中文指南](production-deployment_zh.md)

> Deep references: [System Architecture & Advanced Guide](architecture-and-advanced.md) · [Configuration Files & Schema Reference](configuration-reference.md) · [API & Developer Reference](api-reference.md) · [Real-GPU Benchmarks](benchmarks.md)

This playbook is written in the **exact chronological order** an SRE / MLOps engineer follows to get **LLM Objective Scheduler** running in production — with a one-command installer (`./scripts/install.sh`) and a single unified operator CLI (`llm-obj-ctl`) so you do not have to hand-write JSON files or copy-paste vLLM flags.

---

## 30-Second Overview

### How the Pieces Fit Together
```text
Client (optional header: x-request-class: chat|agent|batch)
   │
   ▼
Envoy Gateway (:8080) ── gRPC ext_proc (:9002) ──▶ epp-objective (routing + priority + 429 shedding)
   │
   ▼
Unmodified vLLM Replicas (:8000..8003, plus pd-sidecar for P/D Decode)
   ▲
   │  (offline daily optimization OR live weight hot-reload via --watch-config-file)
llm-obj-ctl (unified CLI: init → plan → daily → approve / rollback)
```
- **Nothing in vLLM or `llm-d` is forked or patched.**
- You only ever interact with **`./scripts/install.sh`** and **`llm-obj-ctl`**.

### Pick Your Scenario

| Your Situation | Go To | Time to First Result | Risk to Live Traffic |
|---|---|---:|---|
| **Scenario A · Brand-New Environment** (new GPU node / new model / fresh K8s pool) | [Path A: Brand-New Deployment](#path-a--brand-new-environment-greenfield) | ~5 min *(+8 min if calibrating a brand-new GPU/model)* | None (new cluster) |
| **Scenario B · Already-Running Cluster** (live vLLM / Envoy / K8s traffic today) | [Path B: Existing Cluster Adoption](#path-b--already-running-cluster-brownfield) | ~3 min (read-only shadow mode first) | **Zero** in Stage 1 & 2 |

---

## Step 0 · One-Command Install (1 Minute — Both Scenarios)

Clone the repository and run the installer:

```bash
git clone https://github.com/xyz2b/llm-objective-scheduler.git
cd llm-objective-scheduler
./scripts/install.sh
```

What `./scripts/install.sh` does automatically:
1. Creates `.venv/` and installs `llm-objective-scheduler` + the **`llm-obj-ctl`** CLI (pass `--all` if you also want `aiohttp`/`PyYAML`/`matplotlib`, or `--no-venv` to use your current Python).
2. Compiles the Go gateway binary **`epp_plugins/bin/epp-objective`** (if `go` is installed; on Linux servers without Go, download the prebuilt `epp-objective-v2.0.0-linux-amd64.tar.gz` from GitHub Releases).
3. Runs **`llm-obj-ctl doctor`** to confirm Python, NumPy, calibrated profiles, and optional host tools (`envoy`, `vllm`, `nvidia-smi`).

Activate the virtual environment in subsequent shells:
```bash
source .venv/bin/activate
```

---

## Path A · Brand-New Environment (Greenfield)

Follow these **4 steps in order**:

### Step A1 · Initialize Your Workspace (`init`)

First check whether your GPU + model is already among our 10 pre-calibrated profiles:
```bash
llm-obj-ctl profiles
```

- **Case 1 — Your GPU & model are already listed** (e.g., RTX PRO 6000 / A800 / H800 with Qwen3 / DeepSeek):
  ```bash
  llm-obj-ctl init \
    --mode greenfield \
    --dir ./my-deploy \
    --profile cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json \
    --preset cluster-mixed-slo \
    --replicas 4
  ```
  This creates a validated `./my-deploy/objective.json` matching the bundled sample trace (swap `--profile` to your A800/H800 profile from `llm-obj-ctl profiles` and pass `--trace` for your own production trace; see [Configuration Reference §1](configuration-reference.md#1-objective-specification-json-specexamplesjson)).

- **Case 2 — Brand-new GPU or model (needs 1-time 8-minute calibration on 1 GPU)**:
  ```bash
  # 1) Auto-generate a schema-valid meta.json + objective.json (no hand-editing required)
  llm-obj-ctl init \
    --mode greenfield \
    --dir ./my-deploy \
    --model-name qwen3-14b \
    --weights Qwen/Qwen3-14B \
    --arch dense \
    --gpu-match H800 \
    --min-sm-mhz 950 \
    --replicas 4

  # 2) Preview commands first (--dry-run), then remove --dry-run to run 4-anchor calibration on GPU 0
  LLM_LAB_DIR=/opt/vllm-lab python3 -m cost_model.calibrate_profile \
    --run-cloud --meta ./my-deploy/meta.json \
    --workdir ./my-deploy/calib \
    --out ./my-deploy/env_profile.json \
    --gpu-ids 0 --dry-run
  ```

---

### Step A2 · Search Optimal Configs & Auto-Generate Startup Scripts (`plan`)

Run **one command** to find the best engine + EPP + P/D configuration, validate `epp_config.yaml` with `epp-objective --validate-config`, and generate ready-to-run startup scripts:

```bash
# For Standalone (Bare-Metal / Docker / Single Multi-GPU Server):
llm-obj-ctl plan \
  --objective ./my-deploy/objective.json \
  --profile cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json \
  --replicas 4 \
  --out ./my-deploy/bundle
```
> **Using Kubernetes?** Add `--discovery-mode k8s` to the exact same command — it switches `epp_config.yaml` to Kubernetes discovery and generates `./my-deploy/bundle/k8s/epp-configmap.yaml`.
> **Want to compare Aggregated vs P/D splits automatically?** Pass `--preset cluster-pd-auto` in Step A1!

Inspect what `./my-deploy/bundle/` now contains:
- `vllm_launch_plan.json` — exact per-replica `vllm serve` & `pd-sidecar` commands
- `epp_config.yaml` & `endpoints.yaml` — validated `llm-d.ai/v1` gateway config
- `ops/start_vllm.sh`, `ops/start_gateway.sh`, `ops/warmup.sh`, `ops/stop_all.sh` — **executable operator scripts** (zero manual flag copying)

---

### Step A3 · Launch Services & Warm Up

#### Option 1: Standalone Multi-GPU Host
Run the 3 generated scripts in order:
```bash
# 1. Start all vLLM replicas (and pd-sidecar for P/D Decode replicas)
./my-deploy/bundle/ops/start_vllm.sh
# Wait until vLLM logs in ./my-deploy/bundle/ops/logs/ show "Application startup complete"

# 2. Start epp-objective (with --watch-config-file hot-reload) + Envoy on :8080
./my-deploy/bundle/ops/start_gateway.sh

# 3. Pre-warm CUDA Graphs & NIXL KV connections before opening external traffic (~1 second)
./my-deploy/bundle/ops/warmup.sh
```

#### Option 2: Kubernetes (Gateway API Inference Extension)
```bash
kubectl apply -f ./my-deploy/bundle/k8s/epp-configmap.yaml
kubectl apply -f deploy/kind/inferencepool.yaml
kubectl apply -f deploy/kind/inferenceobjectives.yaml
```
Mount `epp-objective-config` at `/etc/epp/epp_config.yaml` in your `epp-objective` Deployment with `--watch-config-file`.

---

### Step A4 · Verify Live Traffic & Enable Daily Control Loop

Send a quick smoke request through the gateway (`:8080`):
```bash
curl --noproxy "*" -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "x-request-class: chat" \
  -d '{"model":"qwen3-32b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":32}'
```
Once traffic is flowing, run the daily closed-loop advisor on your gateway logs whenever you want to track drift or tune parameters safely:
```bash
llm-obj-ctl daily \
  --bundle ./my-deploy/bundle \
  --objective ./my-deploy/objective.json \
  --requests /var/log/llm/requests.jsonl \
  --archive-root ./my-deploy/archive \
  --date 2026-12-08 \
  --out ./my-deploy/advisories/2026-12-08
```

---

## Path B · Already-Running Cluster (Brownfield)

If you already serve live production traffic on vLLM / Envoy / Kubernetes, **do not replace your cluster all at once**. Roll out across 4 safe, reversible stages:

```text
Stage 1: Shadow Observe    → Zero traffic impact. Archive logs, check 429s & SLO gaps.
Stage 2: Routing Only      → Zero vLLM restarts. Tune EPP weights with approval + 1-cmd rollback.
Stage 3: Overload + Auto   → Protect chat SLOs (priorityBands + 429 shedding) & online hot-switch.
Stage 4: Engine / P-D      → Scheduled rolling upgrades for vLLM flags or P/D disaggregation.
```

### Stage 1 · Attach Read-Only (Zero Impact on Production)

Generate a Brownfield workspace pointing at your current replica count and vLLM settings. If you have not calibrated a GPU profile yet, simply omit `--profile` — the advisor stays in safe `observing_only` mode:

```bash
llm-obj-ctl init \
  --mode brownfield \
  --dir ./my-prod \
  --topology-id prod-qwen3-32b \
  --replicas 4 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 256 \
  --policy fcfs \
  --scope epp_routing_only \
  --profile cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp1.json
```

Run the generated daily script on yesterday's gateway log (nothing in production is touched):
```bash
./my-prod/run_daily.sh 2026-12-08 /var/log/llm/requests.jsonl /var/log/llm/metadata.jsonl /var/log/llm/gpu.csv
```
> **Tip**: Passing `metadata.jsonl` lets the archiver backfill token counts for `429`-rejected requests so overload demand is never under-counted; passing 7-column `gpu.csv` automatically skips tuning on days with GPU overheating or hardware throttling.

Open `./my-prod/advisories/2026-12-08/advisory.md` to inspect the predicted vs. current SLO table.

---

### Stage 2 · Zero-Restart Routing Tuning (`epp_routing_only`)

Once you confirm the daily simulation matches your real cluster (you can verify accuracy over 3–7 days with `llm-obj-control backtest`):

1. Deploy `epp-objective` in front of your existing vLLM replicas with `--watch-config-file` (vLLM pods do **not** need to restart).
2. Whenever `advisory.md` recommends a routing weight change (`action: recommend_change`, `risk_tier: routing_hot_reload`), approve and apply it atomically:
   ```bash
   llm-obj-ctl approve \
     --advisory ./my-prod/advisories/2026-12-08/advisory.json \
     --reviewer oncall-alice \
     --target-dir /etc/epp
   ```
3. Not happy with the result? Roll back to the exact previous file (SHA-256 verified) in **one command**:
   ```bash
   llm-obj-ctl rollback --advisory ./my-prod/advisories/2026-12-08/advisory.json
   ```

---

### Stage 3 · Overload Protection & Online Sub-Minute Switching (`epp_full`)

When burst traffic threatens interactive Chat latency:
1. Re-render `epp_config.yaml` with `priorityBands` (`[10, 0, -10]`), `objective-classifier`, and `objective-slo-admitter`, and raise `--scope` in `topology.json` from `epp_routing_only` to `epp_full`.
2. For diurnal / bursty workloads (e.g., alternating Chat, Agent prefix-heavy, and Batch), wire `RegimeDetector` → `OnlineSwitcher` → `FileHotReloadApplier` → `JsonlAuditNotificationSink` (complete copy-paste code in [API Reference Example 2](api-reference.md#example-2-online-regime-detection-hot-reload-switching--audit-verification)).
   - `FileHotReloadApplier` guarantees **only `schedulingProfiles` weights can change**.
   - If post-switch P99 latency or error rate regresses, `OnlineSwitcher` **automatically rolls back**, blacklists the bad plan for `blacklist_ttl_s`, and writes a tamper-evident SHA-256 hash chain to `audit.jsonl`.

---

### Stage 4 · Scheduled Engine Tuning, P/D Split & Autoscalers (`engine_and_epp` / `full_topology`)

During a maintenance window or rolling deployment:
- **`engine_and_epp`**: Lets `llm-obj-ctl daily` recommend `max_num_batched_tokens`, `max_num_seqs`, and `--scheduling-policy priority` (exported as `vllm_launch_plan.json`).
- **`full_topology`**: Unlocks automatic Aggregated ↔ P/D split recommendations (`1P3D`/`2P2D`/`3P1D`) and selective short-prompt bypass (`prefix-based-pd-decider`).
- **Co-existing with HPA / KEDA / NVIDIA Dynamo Planner**: Connect `DynamoBridge` ([API Reference Example 3](api-reference.md#example-3-connecting-dynamobridge-to-an-external-autoscaler)) so sustained GPU shortages emit quantitative `ScaleOutSignal`s while `llm-objective-scheduler` optimizes intra-cluster routing and P/D allocation.

---

## Day-2 Operations Cheat Sheet

| Task | Command |
|---|---|
| Check host environment & tools | `llm-obj-ctl doctor` |
| List built-in calibrated GPU/model profiles | `llm-obj-ctl profiles` |
| Stop all standalone vLLM + gateway processes | `./my-deploy/bundle/ops/stop_all.sh` |
| Reject an advisory with audit reason | `llm-obj-ctl reject --advisory <advisory.json> --reviewer <name> --reason "..."` |
| Instant rollback of last approved apply | `llm-obj-ctl rollback --advisory <advisory.json>` |
| Validate any `epp_config.yaml` before deploy | `./epp_plugins/bin/epp-objective --validate-config --config-file=<path> --tracing=false` |
| Verify SHA-256 hash chain of online `audit.jsonl` | `python3 -c "from control_loop.hot_reload import read_audit_log; print(len(read_audit_log('audit.jsonl')), 'events verified')"` |

### Verification Scope (Honest Notes)
- **Verified on real multi-GPU Linux servers (RTX PRO 6000, H800 PCIe, 4×A800-SXM4 NV8)**: 4-anchor calibration, offline search & bundle rendering, full Envoy + `epp-objective` + `vLLM 0.34.0` + `pd-sidecar` + NIXL/NVLink P/D serving, `--watch-config-file` hot-reload, auto-rollback, and `warmup_cluster()`.
- **Verified on a clean Ubuntu Linux RTX PRO 6000 host**: `./scripts/install.sh`, prebuilt Linux `epp-objective`, `llm-obj-ctl` (`doctor`, `profiles`, `init`, `plan`, `daily`, `approve`, `rollback`), real Envoy 1.40.2 + real `epp-objective` via generated `ops/start_vllm.sh`, `ops/start_gateway.sh`, `ops/warmup.sh`, `ops/stop_all.sh`, live `HTTP 429` shedding (`x-llm-d-request-dropped-reason: rejected-saturated`), live `--watch-config-file` hot-reload, and 7-column `nvidia-smi` thermal auditing.
- **Verified on a live Kubernetes (`kind` v1.37.0) cluster**: `./deploy/kind/smoke_kind.sh` installing vendored CRDs + applying `inferencepool.yaml`, `inferenceobjectives.yaml`, and generated `k8s/epp-configmap.yaml`.
- **Verify on your target cluster before production cutover**: `VLLM_BIN` / `SIDECAR_BIN` / `ENVOY_BIN` paths on your GPU hosts, and full multi-node Kubernetes Gateway Controller + GPU vLLM Pod wiring in your K8s environment.

### Where to Go Next
- Want to understand how the cost model, data plane, selective P/D bypass, safety guardrails, and advanced features (`TP/DP/EP`, `backtest`, `exact_kv`) work? → [System Architecture, Internals & Advanced Guide](architecture-and-advanced.md)
- Need to customize fields in `objective.json`, `topology.json`, or `epp_config.yaml`? → [Configuration Reference](configuration-reference.md)
- Need to integrate with ClickHouse, Prometheus, ArgoCD, Slack, or Dynamo Planner? → [API, Data Structures & Developer Reference](api-reference.md)
- Want to review real-GPU numbers and honest caveats before rolling out? → [Real-GPU Benchmarks](benchmarks.md)
