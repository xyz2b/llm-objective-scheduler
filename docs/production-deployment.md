# Production Deployment & Operations Guide

**English** | [中文指南](production-deployment_zh.md)

> See also: [API, Data Structures & Developer Reference](api-reference.md) · [Configuration Files & Schema Reference](configuration-reference.md)

This guide explains how to deploy **LLM Objective Scheduler** in real production environments — both for **Greenfield deployments** (a brand-new GPU cluster or newly onboarded model) and **Brownfield adoption** (attaching safely to an already-running vLLM / `llm-d` service with zero downtime).

---

## Choosing Your Path

| Starting Point | Recommended Path | First Step |
|---|---|---|
| **Greenfield** (new GPU type, new model, or fresh cluster) | Calibrate → Search → Render Bundle → Deploy → Enable Control Loop | [Part 1: Greenfield Deployment](#part-1-greenfield-deployment-new-environment) |
| **Brownfield** (existing vLLM / Envoy / K8s cluster serving live traffic) | Start in `observing_only` → unlock `mutable_scope` tier by tier (`epp_routing_only` → `epp_full` → `engine_and_epp` → `full_topology`) | [Part 2: Brownfield Adoption](#part-2-brownfield-adoption-existing-cluster) |
| **Custom Enterprise Stack** (Prometheus/ClickHouse, ArgoCD, Slack, Dynamo/HPA) | Implement the 5 strongly-typed SPI `Protocol`s in `control_loop/interfaces.py` | [Part 3: Custom SPI Integrations](#part-3-extending-via-spi-interfaces) |

---

## Part 1: Greenfield Deployment (New Environment)

### Step 1 · Calibrate Your GPU & Model Profile

Before searching parameters on a new GPU or model, collect a **4-anchor calibration profile** using our zero-kernel-modification `observer/` plugin (takes ~6–10 minutes on 1 GPU; no changes to vLLM source code).

1. **Create a metadata JSON (`my_meta.json`)** describing your model architecture, GPU hardware, and default vLLM baseline (see `cost_model/profiles/env_qwen3_14b_h800.json` for a complete template):
   ```json
   {
     "version": 1,
     "profile_id": "qwen3-14b-h800-tp1",
     "model": {
       "served_name": "qwen3-14b",
       "weights_path": "Qwen/Qwen3-14B",
       "architecture": "dense",
       "max_model_len": 32768,
       "num_hidden_layers": 40,
       "num_heads": 40,
       "num_kv_heads": 8,
       "hidden_size": 5120,
       "head_dim": 128
     },
     "gpu": {
       "name_match": "H800",
       "count": 1,
       "usable_vram_gib": 72.0,
       "cool_below_c": 60,
       "max_temp_c": 85,
       "min_sm_mhz": 950,
       "max_low_clock_samples": 3
     },
     "baseline": {
       "max_num_batched_tokens": 8192,
       "max_num_seqs": 1024,
       "kv_cache_dtype": "auto",
       "policy": "fcfs"
     }
   }
   ```

2. **Preview and run 4-anchor calibration** on a GPU host running `vLLM 0.34.0`:
   ```bash
   # Preview exact vLLM + observer + benchmark commands without touching GPUs
   python3 -m cost_model.calibrate_profile \
     --run-cloud --meta my_meta.json \
     --workdir ./calib_run --out cost_model/profiles/my_env.json \
     --gpu-ids 0 --dry-run

   # Execute calibration on the GPU host (remove --dry-run)
   LLM_LAB_DIR=/opt/vllm-lab python3 -m cost_model.calibrate_profile \
     --run-cloud --meta my_meta.json \
     --workdir ./calib_run --out cost_model/profiles/my_env.json \
     --gpu-ids 0 --rates 12 --count 32
   ```
   > Already have vLLM `service.log` + `observer` `iterations.jsonl` + `gpu.csv` collected separately? Fit offline with:
   > ```bash
   > python3 -m cost_model.calibrate_profile \
   >   --from-traces --meta my_meta.json \
   >   --traces ./calib_run/default ./calib_run/b512-s32 ./calib_run/b1024-s64 ./calib_run/b4096-s128 \
   >   --out cost_model/profiles/my_env.json
   > ```
   The calibrator automatically runs leave-one-out cross-validation to select the optimal `prefill_ridge` and `mixed_graph_term` (`piecewise` vs `eager`), refuses collapsed prefill slopes, and writes a SHA-256-locked `EnvironmentProfile` + `CostModel` pair.

---

### Step 2 · Declare Your Workload SLO Objective

Write a declarative JSON file (see `spec/examples/` for ready-to-edit templates):

- **Single-GPU**: `spec/examples/obj1_smooth_chat.json`, `obj2_balanced_interactive.json`, `obj3_high_throughput_batch.json`
- **Multi-class Cluster / P/D**: `spec/examples/cluster_mixed_slo.json`

Key optional knobs for 4-GPU+ clusters in `objective.json`:
```json
{
  "cluster": {
    "replicas": 4,
    "mode": "auto",
    "pd_kv_blocks": 526,
    "pd_decode_overhead_ms": 10.0,
    "gateway_overhead_ms": 107.0,
    "metrics_scrape_interval_s": 0.1,
    "flow_control": true
  },
  "search_space": {
    "max_num_batched_tokens": [512, 1024, 8192],
    "max_num_seqs": [16, 64, 1024],
    "policies": ["fcfs", "priority"],
    "pd_prompt_tokens_grid": [0, 256, 512],
    "safety_margin_pct": 5.0
  }
}
```
- `mode: "auto"` evaluates both Aggregated (`4×Agg`) and all P/D splits (`1P3D`, `2P2D`, `3P1D`) on the exact same trace.
- `pd_prompt_tokens_grid: [0, 256, 512]` lets the searcher automatically choose between `always-disagg-pd-decider` (`0`) and upstream `prefix-based-pd-decider` (`> 0`, routing short prompts directly to Decode GPUs when TTFT matters more than strict TBT isolation).

---

### Step 3 · Search & Synthesize Production Configs

```bash
# Single-GPU or Multi-GPU parallel (TP / DP / EP) search:
python3 -m search.cli spec/examples/obj1_smooth_chat.json \
  --profile cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp1.json \
  --gpu-count 4 --interconnect nvlink \
  --out ./out/parallel_rec.json

# Multi-replica Cluster / P/D search + export production EPP & vLLM bundle:
python3 -m search.cli spec/examples/cluster_mixed_slo.json \
  --profile cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp1.json \
  --dataset examples/traces/business.jsonl \
  --cluster-replicas 4 \
  --render-epp-dir ./bundle \
  --out ./bundle/recommendation.json
```

This outputs a complete, zero-hand-editing deployment bundle in `./bundle/`:
- `vllm_launch_plan.json` — exact per-replica `vllm serve` CLI commands, `CUDA_VISIBLE_DEVICES`, NIXL `kv_transfer_config`, and `pd-sidecar` commands (for P/D Decode replicas).
- `epp_config.yaml` — strict `llm-d.ai/v1` `EndpointPickerConfig` (validates against upstream `yaml.UnmarshalStrict` and `epp-objective --validate-config`).
- `endpoints.yaml` — file-discovery endpoint inventory with `llm-d.ai/role: prefill|decode` labels and `watchFile: true`.

Verify the generated launch plan before touching any server:
```bash
python3 -m apply.cli ./bundle/recommendation.json --dry-run
```

---

### Step 4 · Deploy the Data Plane

Build `epp-objective` (or download the prebuilt Linux/amd64 tarball from GitHub Releases):
```bash
cd epp_plugins
go build -o bin/epp-objective ./cmd/epp-objective
./bin/epp-objective --validate-config --config-file=../bundle/epp_config.yaml --tracing=false
```

#### Option A: Standalone Deployment (Bare-Metal / Docker / Single Multi-GPU Node)
1. Launch each vLLM engine (and `pd-sidecar` on Decode replicas for P/D mode) using the exact commands in `bundle/vllm_launch_plan.json`.
2. Start `epp-objective` with live config hot-reload enabled:
   ```bash
   ./epp-objective \
     --config-file=./bundle/epp_config.yaml \
     --watch-config-file \
     --grpc-port=9002 \
     --grpc-health-port=9003 \
     --health-checking \
     --refresh-metrics-interval=100ms \
     --secure-serving=false
   ```
3. Start Envoy (`deploy/standalone/envoy_epp.yaml`) pointing its `ext_proc` filter to `127.0.0.1:9002`.
4. **Run pre-traffic warmup** before attaching production ingress (pre-warms CUDA Graphs, `pd-sidecar` connections, and NIXL memory registration in ~1 second):
   ```python
   import asyncio
   from apply.deployer import warmup_cluster

   asyncio.run(warmup_cluster(
       "http://127.0.0.1:8080/v1/chat/completions",
       model="qwen3-32b",
       prefill_replicas=2,
       decode_replicas=2,
       decoder_metrics_urls=["http://127.0.0.1:8002/metrics", "http://127.0.0.1:8003/metrics"],
       out="./warmup_receipt",
   ))
   ```

#### Option B: Kubernetes Deployment (Gateway API Inference Extension)
Use the validated CRD manifests in `deploy/kind/` as your starting templates:
1. Apply `InferencePool` (`deploy/kind/inferencepool.yaml`) pointing `endpointPickerRef` to your `epp-objective` Service (`port: 9002`).
2. Apply per-class `InferenceObjective` resources (`deploy/kind/inferenceobjectives.yaml`) declaring priorities (`chat: 10`, `agent: 0`, `batch: -10`).
3. Mount `bundle/epp_config.yaml` via a `ConfigMap` into the `epp-objective` Deployment with `--watch-config-file` enabled (and switch `discovery_mode="k8s"` when rendering `epp_config.yaml` via `apply.epp_config.render_cluster_bundle(..., discovery_mode="k8s")`).

---

## Part 2: Brownfield Adoption (Existing Cluster)

For teams already serving production traffic on vLLM / Envoy / `llm-d`, **never jump straight to autonomous engine restarts or topology rewrites**. Use our built-in **5-phase progressive trust ladder** controlled by `--scope` (`mutable_scope`):

```text
Phase 0: observing_only   → Zero mutations. Archive traces + backfill 429s + check drift.
Phase 1: epp_routing_only → Zero-restart routing weight tuning (approval or --watch-config-file hot-reload).
Phase 2: epp_full         → Priority bands + objective-classifier + overload shedding (admitter).
Phase 3: engine_and_epp   → Scheduled rolling restart for vLLM budget / concurrency / policy.
Phase 4: full_topology    → P/D disaggregation + horizontal autoscaler (Dynamo / HPA) bridge.
```

### Phase 0 · Shadow Archiving & Cold-Start Validation (Zero Risk)
Attach `FileBundleTopologyProvider` directly to your existing deployment directory (containing `epp_config.yaml`, `endpoints.yaml`, and `vllm_launch_plan.json`) — **no hand-written topology JSON needed**. If you have not calibrated a `CostModel` profile yet (`profile_path: null`), `run-daily` safely archives traffic and returns `action: "observing_only"`:

```bash
python3 -m control_loop.cli run-daily \
  --requests /var/log/llm/2026-12-08_requests.jsonl \
  --metadata /var/log/llm/2026-12-08_metadata.jsonl \
  --gpu-csv /var/log/llm/2026-12-08_gpu.csv \
  --archive-root ./control_archive \
  --date 2026-12-08 \
  --bundle /etc/llm-bundle \
  --scope epp_routing_only \
  --objective ./my_objective.json \
  --out ./advisories/2026-12-08
```
> **Why `--metadata` matters**: Under overload, rejected `HTTP 429` requests lack response bodies. Passing gateway request metadata allows `archive.py` to backfill 100% of dropped demand; without it, `survivorship_bias_warning: true` is automatically flagged so the advisor never underestimates traffic.

### Phase 1 · Zero-Restart Routing Optimization (`epp_routing_only`)
1. **Daily Offline Approval Loop**: Review `./advisories/2026-12-08/advisory.md` (predicted vs baseline SLOs, exact diff, risk tier). Approve or reject with full audit receipts:
   ```bash
   # Approve and atomically export updated config (with rollback snapshot & tamper check)
   python3 -m control_loop.cli approve \
     --advisory ./advisories/2026-12-08/advisory.json \
     --reviewer oncall-alice \
     --target-dir /etc/llm-bundle \
     --note "Verified in staging"

   # Or reject with audit trail
   python3 -m control_loop.cli reject \
     --advisory ./advisories/2026-12-08/advisory.json \
     --reviewer oncall-alice \
     --reason "Traffic anomaly due to one-off backfill job"
   ```
2. **Walk-Forward Backtest & Drift Detection**: After 3–7 days of archived traffic, run `backtest` to check whether yesterday's recommendations actually hold on today's traffic and whether real-GPU anchor errors exceed your recalibration threshold:
   ```bash
   python3 -m control_loop.cli backtest \
     --bundle /etc/llm-bundle \
     --scope epp_routing_only \
     --objective ./my_objective.json \
     --days ./control_archive/days/2026-12-06 ./control_archive/days/2026-12-07 ./control_archive/days/2026-12-08 \
     --anchors ./anchors.json \
     --recalibration-error-pct 15 \
     --out ./backtest_report.json
   ```
3. **Enable Online Fast Loop (Sub-Minute Regime Switching + Auto-Rollback)**:
   Once `epp-objective` runs with `--watch-config-file`, wire `RegimeDetector` → `OnlineSwitcher` → `FileHotReloadApplier` → `JsonlAuditNotificationSink`:
   - `FileHotReloadApplier` enforces upstream `llm-d` safety invariants: **only `schedulingProfiles` may change**; static `plugins`, `flowControl`, and profile names are locked and tamper-checked before atomic `os.replace()`.
   - `OnlineSwitcher` uses **dual-cohort observation** (`effective_stats` filtered by `config_revision` & `send_s >= active_since_s` so stale in-flight requests never poison recovery checks, plus a global error-rate redline that triggers immediate rollback + temporary plan blacklisting + SHA-256 hash-chained `audit.jsonl`).

### Phase 2 · Priority Bands & Overload Protection (`epp_full`)
When traffic bursts exceed cluster capacity (as shown in our benchmarks, priority queuing alone cannot hold a 1 s Chat TTFT SLO under severe overload):
- Render `epp_config.yaml` with `include_priority_bands=True` (`[10, 0, -10]`) + `objective-classifier` + `objective-slo-admitter`.
- Upgrade `--scope` to `epp_full` during scheduled gateway reloads.

### Phase 3 & 4 · Engine Tuning, P/D Disaggregation & Autoscaler Co-Existence (`engine_and_epp` / `full_topology`)
- **`engine_and_epp`**: Allows the daily advisor to recommend `max_num_batched_tokens`, `max_num_seqs`, and `--scheduling-policy priority`, applied via rolling restart.
- **`full_topology`**: Unlocks automatic P/D split recommendations (`1P3D` / `2P2D` / `3P1D`) and selective short-input bypass (`prefix-based-pd-decider`).
- **Co-existing with NVIDIA Dynamo SLA Planner / KEDA / HPA**:
  - **Clean separation of responsibilities**: External planners own *horizontal GPU replica count* (minute-scale scale-out/in); LLM Objective Scheduler owns *intra-fleet configuration* (parallelism, engine budgets, P/D split, routing weights, millisecond-scale shedding).
  - Use `control_loop.dynamo_bridge.DynamoBridge`: when sustained capacity deficits persist even under protection (e.g., low-priority 429 shedding exceeds tolerance for `confirm_windows` consecutive windows), `DynamoBridge` emits a quantitative `ScaleOutSignal` (`bottleneck`, `deficit_pct`, `suggested_delta_gpus`) to your scaler sink. Once new GPUs are provisioned and warmed up, call `on_planner_allocation(PlannerAllocationEvent(...))` to update topology and safely relax overload shedding.

---

## Part 3: Extending via SPI Interfaces

`control_loop/interfaces.py` defines **5 zero-dependency `@runtime_checkable Protocol`s** so you can integrate with any production infrastructure without modifying core control-loop logic:

| SPI Protocol | Built-In Local Adapter | Production Replacement Examples |
|---|---|---|
| `TopologyProvider` | `FileBundleTopologyProvider`, `StaticTopologyProvider` | Kubernetes API watcher reading `InferencePool` + `Deployment` specs |
| `TraceSource` (`BaseTraceSource`) | `LocalFileTraceSource` | ClickHouse / S3 / OpenTelemetry request log reader + Prometheus GPU metrics |
| `ApplyAdapter` | `BundleExportApplier`, `FileHotReloadApplier` | GitOps PR creator (ArgoCD/Flux) or K8s `ConfigMap` atomic patcher |
| `NotificationSink` | `JsonlAuditNotificationSink` | Slack / PagerDuty / Kafka audit stream publisher |
| `ScalerSignalSink` | `JsonlScalerSignalSink` | NVIDIA Dynamo SLA Planner webhook, KEDA external metric server, or K8s HPA adapter |

Minimal example implementing a custom `ScalerSignalSink` and `NotificationSink`:

```python
from control_loop.interfaces import (
    AdvisoryNotice, NotificationSink, ScaleOutSignal, ScalerSignalSink, SwitchAuditEvent,
)

class WebhookScalerSink:
    def emit(self, signal: ScaleOutSignal) -> None:
        # Forward quantitative GPU deficit to Dynamo Planner / KEDA / autoscaler
        payload = signal.to_dict()
        print(f"POST /scale-out -> +{signal.suggested_delta_gpus} GPUs ({signal.bottleneck}: {signal.reason})")

class SlackAuditSink:
    def notify_advisory(self, notice: AdvisoryNotice) -> None:
        print(f"[Slack] Daily advisory {notice.action}: {notice.summary}")

    def notify_switch(self, event: SwitchAuditEvent) -> None:
        print(f"[Slack] Online {event.event_type}: {event.from_state} -> {event.to_state} ({event.reason})")

assert isinstance(WebhookScalerSink(), ScalerSignalSink)
assert isinstance(SlackAuditSink(), NotificationSink)
```

---

## Part 4: Production Safety & Operational Checklist

Before promoting any tier to production, verify:
- [ ] **No uncalibrated mutations**: Every active `EnvironmentProfile` passes `load_profile()` SHA-256 verification against its `CostModel`.
- [ ] **Strict YAML validation in CI**: All rendered `epp_config.yaml` files pass `epp-objective --validate-config` before rollout.
- [ ] **Watch-config safety**: When `--watch-config-file` is active, only `FileHotReloadApplier` (never manual edits) updates `epp_config.yaml` via atomic rename.
- [ ] **Audit chain integrity**: Periodically verify `control_loop.hot_reload.read_audit_log("audit.jsonl")` to ensure zero tampering or missing switch events.
- [ ] **Thermal & clock hygiene during calibration**: Always capture 7-column GPU telemetry (`sweep.results.GPU_FIELDS_EXTENDED`, including `clocks_throttle_reasons.active`) and gate calibration runs with `apply.thermal.thermal_gate()` so overheated or hardware-throttled GPUs never poison your cost model.
