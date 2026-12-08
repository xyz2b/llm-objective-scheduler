# System Architecture, Internals & Advanced Guide

**English** | [中文文档](architecture-and-advanced_zh.md)

> New to the project? Start with the [Production Deployment Playbook](production-deployment.md).
> Need exact schemas or code snippets? Jump to the [Configuration Reference](configuration-reference.md) or [API & Developer Reference](api-reference.md).

This guide is written for **platform engineers, architects, and advanced operators** who want a clear mental model of how **LLM Objective Scheduler** works under the hood, why its safety guarantees hold, and how to unlock advanced capabilities (Selective P/D bypass, TP/DP/EP parallel search, multi-class priority & shedding, online regime switching, autoscaler synergy, and drift detection).

---

## 1. How the System Works (Mental Model)

Instead of hard-coding static vLLM flags or running expensive trial-and-error GPU sweeps for every workload change, the system operates as a **4-stage closed-loop control plane** sitting cleanly above unmodified `vLLM` and `llm-d` EPP:

```mermaid
flowchart LR
    A["1. Declare Goal<br/>(ObjectiveSpec JSON)"] --> B["2. Predict & Simulate<br/>(CostModel + Event Simulator)"]
    B --> C["3. Synthesize Native Configs<br/>(vLLM Plan + EPP YAML)"]
    C --> D["4. Dual-Speed Control Loop<br/>(Daily Offline + Sub-Min Online)"]
    D -->|Real Traffic & Drift| B
```

### 1.1 Why Search Takes Seconds Instead of Days (Grey-Box Cost Model + Event Simulator)

Traditional LLM tuning launches dozens of real GPU configurations and benchmarks each one. We replace brute-force GPU sweeps with two lightweight abstractions:

1. **4-Anchor Hardware Calibration (`cost_model/`)**:
   - On a new GPU + model, you only measure **4 operating points** (~6–10 minutes on 1 GPU) using our zero-kernel-change `observer/` scheduler subclass.
   - Instead of treating the GPU as a black box, the model separates two physical regimes:
     - **Memory-bandwidth-bound Decode steps** (dominated by reading model weights + KV cache, quantized by CUDA Graph capture sizes).
     - **Compute-bound Prefill / Mixed steps** (linear token projection + quadratic causal attention, plus a roofline knee `prefill_ridge` where compute saturates).
   - For **MoE** models it adds active-expert fraction; for **Hybrid** attention models (Mamba / DeltaNet) it tracks fixed per-sequence state overhead; for **TP/EP** multi-GPU layouts it layers NVLink/PCIe communication latency on top.
2. **Discrete-Event Engine & Cluster Simulator (`simulator/`)**:
   - Replays your actual request trace (arrival timestamps, prompt/output lengths, shared prefix block hashes, traffic classes) step by step through a faithful model of vLLM V1 `AsyncScheduler` (chunked prefill, KV block allocation & preemption, automatic prefix caching) plus multi-replica EPP routing and NIXL P/D KV transfer.
   - Evaluating **hundreds of engine + routing + shedding + P/D combinations** takes a few seconds on a CPU, and every constraint is checked with an explicit **safety margin** (e.g. `10%` tighter than your SLA) before anything is recommended.

#### Visual Intuition: Why a Naive Linear Model Fails (Real-GPU Curves vs. Our Fit)

![Real-GPU Cost Model Fitting Curves](assets/cost_model_fitting_curves.png)

*Real measurements (black) vs. our grey-box fit (colored) vs. a naive straight line (grey dashed):*
1. **Compute Saturation Knee** *(top-left)*: Small prompts under-utilize GPU compute; past the roofline knee (~512 tokens), step time bends sharply steeper.
2. **Long-Context Attention Curve** *(top-right)*: At 8K tokens, attention work bends upward quadratically — ignoring it underestimates a single Prefill step by ~270 ms.
3. **CUDA Graph Staircase** *(bottom-left)*: Decode batches are padded to discrete CUDA Graph capture sizes, creating flat latency plateaus with small jumps instead of a smooth line.
4. **MoE Expert Saturation** *(bottom-right)*: On sparse MoE (`Qwen3-30B-A3B`, A800), growing concurrency activates more experts until nearly all experts are already loaded, flattening latency into a concave curve where a linear model overestimates by +60%.

Plugging these step-time curves into our discrete-event simulator reproduces real-GPU TTFT, ITL, and throughput across short, long, and mixed workloads without running brute-force GPU sweeps:

![Simulator vs Real GPU Curves](assets/simulator_vs_real_curves.png)

---

### 1.2 Inside the Request Data Plane (Envoy + `epp-objective` + vLLM)

Every live inference request passes through a clean, zero-fork pipeline:

```mermaid
flowchart LR
    Req["HTTP Request<br/>(optional x-request-class)"] --> Envoy["Envoy (:8080)<br/>strips spoofed dst header"]
    Envoy -->|gRPC ext_proc| Cls["1. objective-classifier<br/>assigns class + priority"]
    Cls --> Adm["2. objective-slo-admitter<br/>429 shed if class over watermark"]
    Adm --> FC["3. FlowControl PriorityBands<br/>isolates high-prio queue"]
    FC --> Dec["4. Optional P/D Decider<br/>always-disagg or prefix-based"]
    Dec --> Score["5. Weighted Scorers<br/>prefix + queue + kv + running"]
    Score --> Pick["6. max-score-picker<br/>injects dst endpoint header"]
    Pick --> vLLM["vLLM Replica<br/>(or Prefill -> NIXL -> Decode)"]
```

- **Classification (`objective-classifier`)**: Reads `x-request-class` (`chat` / `agent` / `batch`). If the client omits the header, it falls back automatically using prompt byte size (`shortMaxInputTokens` / `longMinInputTokens`), then attaches both `objective-request-class` and `PriorityKey` (`chat: 10`, `agent: 0`, `batch: -10`).
- **Admission / Shedding (`objective-slo-admitter`)**: Checks average pool KV utilization, waiting queue depth, and concurrency saturation. When a low-priority class breaches its watermark, EPP immediately rejects it with `HTTP 429` (`x-llm-d-request-dropped-reason: rejected-saturated`) before it can clog GPU memory or starve `chat` traffic.
- **Priority Isolation (`flowControl.priorityBands` + `propagatePriority`)**: Keeps `chat` requests in their own queue band inside EPP and forwards priority to vLLM `--scheduling-policy priority` so `batch` bursts never head-of-line block interactive users.
- **Weighted Routing (`schedulingProfiles`)**: Combines prefix-cache affinity (`prefix-cache-scorer`), queue length (`queue-scorer`), KV pressure (`kv-cache-utilization-scorer`), and active count (`running-requests-size-scorer`) to pick the best replica.

---

### 1.3 How P/D Disaggregation & Selective Short-Prompt Bypass Work

Why do long prompts destroy interactive latency on aggregated clusters, and how does selective P/D solve both sides of the tradeoff?

| Mode | What Happens When an 8K Prompt Arrives Alongside Short Chats | Tradeoff |
|---|---|---|
| **Aggregated (`4×Agg`)** | Long prefill chunks share the same GPU step as ongoing decodes. Short chat ITL spikes into multi-second stalls. | Simplest deployment; worst tail ITL under long-context bursts. |
| **Pure P/D (`2P2D`, `always-disagg-pd-decider`)** | Prefill GPUs absorb 8K compute; KV cache transfers over NVLink/NIXL to Decode GPUs. Decode ITL stays rock-solid (~54 ms P99). | Short chats also wait behind 8K bursts in the Prefill pool (high short-chat TTFT during waves). |
| **Selective P/D (`2P2D`, `prefix-based-pd-decider`, `promptTokens=512`)** | Prompts `< 512` tokens **bypass remote Prefill** and execute locally on Decode GPUs; prompts `>= 512` tokens still disaggregate via Prefill → NIXL → Decode. | Short-chat TTFT drops **98.3%** (~60× faster) and NVLink traffic drops sharply; mild mixed-batch TBT increase on Decode (~54 → 113 ms). |

Because every workload weights TTFT vs. TBT differently, you never have to guess — set `mode: "auto"` and `pd_prompt_tokens_grid: [0, 256, 512]` in your objective JSON and let the searcher prove which topology meets your exact constraints.

---

### 1.4 How the Dual-Speed Control Loop Guarantees Safety

Production traffic changes on two timescales — **gradual daily shifts** and **sudden minute-level bursts**. The control plane separates them into two loops with strict guardrails:

```mermaid
flowchart TB
    subgraph Slow["Slow Loop · Daily (Human-Gated)"]
      S1["Archive Logs + 429 Backfill"] --> S2["7-Col GPU Thermal/Clock Gate"]
      S2 --> S3["Scope-Bound Advisor<br/>(mutable_scope whitelist)"]
      S3 --> S4["Approve / Reject +<br/>Atomic Snapshot Export"]
    end
    subgraph Fast["Fast Loop · Sub-Minute (Autonomous, Bounded)"]
      F1["Sliding Window Stats"] --> F2["Hysteresis Regime Detector<br/>(enter/exit + confirm_windows)"]
      F2 --> F3["FileHotReloadApplier<br/>(schedulingProfiles ONLY)"]
      F3 --> F4["Dual-Cohort Health Check<br/>(Auto-Rollback + TTL Blacklist + SHA-256 Chain)"]
    end
```

Five built-in safety mechanisms prevent autonomous control from causing incidents:
1. **Four-Tier `mutable_scope` Sandbox**: `ApplyPlan` enforces scope boundaries in code (`epp_routing_only` < `epp_full` < `engine_and_epp` < `full_topology`). Out-of-scope field diffs raise an error and cannot even be constructed.
2. **Hysteresis & Spike Confirmation**: Switching regimes requires crossing a higher `enter_*` threshold (while staying only needs `> exit_*`) **for `confirm_windows` consecutive windows**, eliminating flapping on single-window spikes.
3. **Strict Hot-Reload Lock (`FileHotReloadApplier`)**: Before atomically replacing `epp_config.yaml`, the applier parses both active and candidate YAML with duplicate-key rejection and verifies that **only `schedulingProfiles` changed**, profile names are preserved, and file size is `<= 1 MiB`.
4. **Dual-Cohort Post-Switch Observation**: After switching weights, old in-flight requests launched under the previous config may still finish with high latency. `OnlineSwitcher.step(effective_stats, global_stats)` judges latency recovery using **only post-switch cohort requests** while keeping a global error-rate redline — preventing false rollbacks from stale stragglers while still catching broken routes within seconds.
5. **Auto-Rollback, TTL Blacklist & Hash-Chained Audit**: Any SLO breach or degradation triggers immediate rollback to the verified pre-switch snapshot, blacklists the bad `plan_id` for `blacklist_ttl_s`, and appends a SHA-256 hash-chained record (`prev_sha256` → `sha256`) to `audit.jsonl`.

---

## 2. Advanced Features & Power-User Playbooks

### 2.1 Automatic Aggregated vs. P/D & Selective Bypass Search
Configure `cluster.mode: "auto"` with `search_space.pd_prompt_tokens_grid` in your objective JSON (see [Configuration Reference §1.4–1.5](configuration-reference.md#14-cluster-fields)):
- Evaluates `N×Agg` and every `P+D=N` split (`1P(N-1)D`, ..., `(N-1)P1D`) across all configured bypass thresholds (`0` = always disaggregate, `> 0` = `prefix-based-pd-decider`).
- For **Hybrid** architectures (`architecture: "hybrid"`), the renderer automatically sets `excludeDecodeWhenDisaggregated: true` on `approx-prefix-cache-producer` so Decode prefix caching stays consistent with upstream `llm-d` requirements.

### 2.2 Multi-GPU Parallelism Search (`TP / DP / EP`)
When a single GPU cannot hold the model or cannot hit your latency target, use parallel search to jointly evaluate Tensor Parallelism (`TP`), Data Parallelism (`DP`), and MoE Expert Parallelism (`EP`):
```bash
llm-obj-ctl plan \
  --objective spec/examples/obj1_smooth_chat.json \
  --profile cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp1.json \
  --extra-profiles cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp2.json \
                   cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp4.json \
  --gpu-count 4 --interconnect nvlink \
  --out ./parallel_bundle
```
- When an exact calibrated profile for `(TP, EP)` is supplied via `--extra-profiles`, the searcher uses the **measured** model (`source: "measured"`).
- For uncalibrated `(TP, EP)` layouts, it falls back cleanly to physics-based NVLink/PCIe AllReduce/AllToAll estimation (`source: "estimated"`) using `interconnect` (`"nvlink"`, `"pcie"`, or custom `{"alpha_us": ..., "bw_gb_s": ...}`).

### 2.3 Multi-Class Isolation, Shedding & Scale-Out Auto-Relaxation
Under heavy mixed traffic (`chat` + `agent` + `batch`), combine three complementary levers:
1. **`classes` + `sacrifice_order`**: Declares per-class priorities and the exact order in which classes are shed (`1` = shed first).
2. **`flowControl.priorityBands`**: Enabled automatically by `llm-obj-ctl plan` when `classes` is defined (or `render_cluster_bundle(..., include_priority_bands=True)`), separating queued requests by priority inside EPP.
3. **`protect_up_to` (`maxEndpoints` on `objective-slo-admitter`)**: If you run a 2-GPU baseline that sheds `batch` under surge and scales out to 4 GPUs on demand, set `protect_up_to=2` when rendering `epp_config.yaml`. As soon as `file-discovery` or Kubernetes sees `> 2` healthy endpoints, `objective-slo-admitter` automatically stops shedding without even reloading `epp_config.yaml`.

### 2.4 Choosing `approx_lru` vs. `exact_kv` Prefix Tracking
- **`approx_lru` (Default — Recommended for most clusters)**: Zero extra network ports; gateway tracks recently routed prompt block hashes per replica in memory (`lruCapacityPerServer`). Works cleanly for both aggregated and selective P/D routing.
- **`exact_kv`**: Subscribes EPP to live vLLM ZMQ KV-cache eviction/insertion events (`zmqPort` per replica + `token-producer` + `precise-prefix-cache-producer`). Use this when prompt prefixes churn heavily across many tenants and you want exact replica KV visibility at the cost of running ZMQ side-channels.

### 2.5 Walk-Forward Backtesting & Model Drift Detection
Before trusting autonomous daily changes on a new cluster — or as a weekly health check — run `backtest` across consecutive archived days:
```bash
llm-obj-control backtest \
  --bundle ./my-deploy/bundle \
  --scope epp_routing_only \
  --objective ./my-deploy/objective.json \
  --days ./my-deploy/archive/2026-12-06 ./my-deploy/archive/2026-12-07 ./my-deploy/archive/2026-12-08 \
  --anchors ./real_anchors.json \
  --recalibration-error-pct 15 \
  --out ./backtest_report.json
```
- **Walk-forward verification**: Locks Day `t`'s recommendation and evaluates it blindly on Day `t+1`'s traffic, measuring SLO fulfillment rate, direction-hit rate, and degradation rate.
- **Anchor drift check**: Compares predicted vs. real observed metrics in `real_anchors.json`; if error exceeds `--recalibration-error-pct` (e.g., after a vLLM upgrade or driver change), flags `needs_recalibration: true`.

### 2.6 Autoscaler Synergy (`DynamoBridge`) & Heterogeneous Groups
- **Clean boundary with HPA / KEDA / NVIDIA Dynamo Planner**: External autoscalers adjust *how many GPUs* you have (minute-scale); LLM Objective Scheduler optimizes *how those GPUs run* (engine budgets, P/D split, routing weights, millisecond-scale shedding).
- **Quantitative handoff**: When `objective-slo-admitter` is already protecting high-priority traffic yet low-priority `429` shedding or high-priority latency stays above tolerance for `confirm_windows`, `DynamoBridge` emits a `ScaleOutSignal` specifying the exact bottleneck (`prefill` / `decode` / `kv` / `concurrency`) and linear `suggested_delta_gpus`. Once provisioning completes, feeding `PlannerAllocationEvent` back into `on_planner_allocation()` updates topology cleanly.
- **Grouped topologies (`groups` + `links`)**: `DeployedTopology` already models multi-group clusters and inter-group NVLink/RDMA/TCP links for platform integration. *(Note: Current offline joint replay flattens homogeneous groups and explicitly rejects heterogeneous GPU mixes rather than guessing inaccurate cross-SKU latencies.)*

### 2.7 Extending the Platform (Custom SPIs & Go Plugins)
- **Custom Enterprise Python SPIs**: Swap any of the 5 `@runtime_checkable Protocol`s (`TopologyProvider`, `TraceSource`, `ApplyAdapter`, `NotificationSink`, `ScalerSignalSink`) to connect ClickHouse, Prometheus, ArgoCD, Slack/Feishu, or custom autoscalers — full contracts & runnable examples in [API & Developer Reference](api-reference.md).
- **Custom Go EPP Plugins**: Register additional `llm-d-router` plugins alongside `objective-classifier` and `objective-slo-admitter` in `epp_plugins/pkg/plugins/register.go`, reusing `common.RequestClassKey` and `fwkrh.PriorityKey` without touching upstream `llm-d-router`.
- **Deep Config Tuning**: Every field, default, and validation bound across all 9 configuration formats is documented in the [Configuration Files & Schema Reference](configuration-reference.md).
