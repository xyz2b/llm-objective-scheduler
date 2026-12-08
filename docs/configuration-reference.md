# Configuration Files & Schema Reference

**English** | [中文文档](configuration-reference_zh.md)

This manual documents every configuration file used by **LLM Objective Scheduler**, including exact schemas, field types, defaults, validation rules, and annotated examples.

> Looking for Python/Go interfaces and runnable SDK examples? See the [API & Developer Reference](api-reference.md).
> Looking for deployment workflows? See the [Production Deployment Guide](production-deployment.md).

---

## Configuration Files Overview

| # | File | Format | Produced / Consumed By | Purpose |
|---|---|---|---|---|
| 1 | Objective Spec (`spec/examples/*.json`) | JSON | Authored by user → `search.cli`, `control_loop.cli` | Declares optimization goal, SLO constraints, traffic classes, cluster boundaries, and search space |
| 2 | Environment Profile & Calibration Meta (`cost_model/profiles/**/*.json`) | JSON | `cost_model.calibrate_profile` → `search`, `simulator`, `apply`, `control_loop` | Portable model/GPU hardware table, thermal limits, and SHA-256-pinned `CostModel` |
| 3 | Deployed Topology (`cluster_topology.json`) | JSON | Authored by user or discovered from bundle → `control_loop` | Describes live cluster state, `mutable_scope` authorization, and P/D or parallel boundaries |
| 4 | EPP Gateway Config (`epp_config.yaml`) | YAML (`llm-d.ai/v1`) | Rendered by `apply.epp_config` → loaded by `epp-objective` | Configures Envoy `ext_proc` routing scorers, classifier, SLO admitter, P/D decider, and flow control |
| 5 | File-Discovery Endpoints (`endpoints.yaml`) | YAML | Rendered by `apply.epp_config` → watched by `file-discovery` | Lists vLLM / `pd-sidecar` endpoints and role labels in non-K8s standalone mode |
| 6 | vLLM Launch Plan (`vllm_launch_plan.json`) | JSON | Rendered by `apply.deployer` → `apply.cli`, ops scripts | Exact per-replica `vllm serve` and `pd-sidecar` commands, `CUDA_VISIBLE_DEVICES`, and NIXL ports |
| 7 | Online Switcher Catalog (`catalog.json`) | JSON | Authored / generated → `control_loop.cli replay-online` / `OnlineSwitcher` | Regime hysteresis thresholds, rollback/cooldown policy, and pre-rendered hot-reload plans |
| 8 | Input Traces & GPU Telemetry (`requests.jsonl`, `metadata.jsonl`, `gpu.csv`, `iterations.jsonl`) | JSONL / CSV | Gateway / vLLM `observer` / `nvidia-smi` → `control_loop` & calibration | Daily replay input, 429 metadata backfill, and thermal/clock audit data |
| 9 | Gateway & Kubernetes Manifests (`deploy/standalone/envoy_epp.yaml`, `deploy/kind/*.yaml`) | YAML | Envoy / Kubernetes Gateway API Inference Extension | Ingress `ext_proc` wiring, `InferencePool`, and `InferenceObjective` CRDs |

---

## 1. Objective Specification JSON (`spec/examples/*.json`)

Validated strictly by [`spec/parser.py`](../spec/parser.py). Unknown fields are rejected.

### 1.1 Top-Level Fields

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `name` | `string` | Yes | — | Non-empty objective name (used in reports and output directories). |
| `description` | `string` | Yes | — | Human-readable explanation of the workload & goal. |
| `model` | `string` | No | `"qwen3-32b"` | Must match `EnvironmentProfile.model.served_name`. |
| `workload` | `object` | Yes | — | Either `{"trace": "relative_or_abs.jsonl"}` or `{"name": "mixed", "rate": <float>, "count": <int>}`. |
| `primary` | `object` | Yes | — | `{"metric": "<metric_name>", "direction": "maximize" \| "minimize"}`. |
| `default_safety_margin` | `float` | No | `0.0` | Default fractional margin in `[0, 1)` applied to constraints without an explicit `safety_margin`. |
| `constraints` | `list[object]` | No | `[]` | Hard SLO constraints: `{"metric", "op", "threshold", "safety_margin"?}`. `op` is `"<="`, `"<"`, `">="`, or `">"`. For upper bounds (`<=`/`<`), strict limit = `threshold * (1 - margin)`; for lower bounds (`>=`/`>`), strict limit = `threshold * (1 + margin)`. |
| `classes` | `object` | No | `{}` | Map `{class_name: {priority?, ttft_slo_ms?, tpot_slo_ms?, sacrifice_order?}}`. |
| `cluster` | `object` | No | `{}` | Enables multi-replica cluster / P/D search when present. |
| `search_space` | `object` | No | `{}` | Candidate parameter grid and EPP presets. |

### 1.2 Valid Metric Names (`primary.metric` & `constraints[].metric`)

- **Global latency / throughput**: `requests_s`, `output_tokens_s`, `goodput_rps`, `ttft_ms_p50`, `ttft_ms_p99`, `tbt_ms_p50`, `tbt_ms_p99`, `tpot_ms_p99`, `e2e_ms_p99`, `short_ttft_ms_p99`, `short_tbt_ms_p99`.
- **Global rates**: `admit_rate`, `shed_rate`, `prefix_cache_hit_rate`.
- **Per-class metrics**: `<cls>_<suffix>` where `<cls>` is any declared class name (plus built-ins `chat`, `agent`, `batch`, `short`, `long`) and `<suffix>` is one of `requests_s`, `output_tokens_s`, `goodput_rps`, `ttft_ms_p50`, `ttft_ms_p99`, `tbt_ms_p50`, `tbt_ms_p99`, `tpot_ms_p99`, `e2e_ms_p99`, `admit_rate`, `shed_rate`, `prefix_cache_hit_rate`.

### 1.3 `classes.<name>` Fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `priority` | `int` | `0` | Priority mapped to EPP `objective-classifier` and vLLM `priority` scheduling (higher = more urgent). |
| `ttft_slo_ms` | `float` | `1000` | TTFT SLO (ms) used for per-class `goodput_rps` evaluation (`> 0`). |
| `tpot_slo_ms` | `float` | `50` | TPOT SLO (ms) used for per-class `goodput_rps` evaluation (`> 0`). |
| `sacrifice_order` | `int` | `1` | Positive integer ordering shedding rules in `objective-slo-admitter` (`1` = shed first). |

### 1.4 `cluster` Fields

| Field | Type | Default | Constraints & Meaning |
|---|---|---|---|
| `replicas` | `int` | `1` | Positive integer replica count (`>= 2` required for `disaggregated` or `auto`). |
| `mode` | `string` | `"aggregated"` | `"aggregated"`, `"disaggregated"`, or `"auto"` (searches Agg + all `P+D=replicas` splits). |
| `prefill_replicas` | `int` | `None` | Fixed Prefill replica count in `disaggregated` mode (`1 <= P < replicas`). |
| `decode_replicas` | `int` | `None` | Fixed Decode replica count (`P + D == replicas`). |
| `prefix_source` | `string` | `"approx_lru"` | `"approx_lru"` (gateway LRU estimator) or `"exact_kv"` (vLLM ZMQ KV events). |
| `metrics_scrape_interval_s` | `float` | `0.0` | Gateway metrics scrape period in seconds (`>= 0`; e.g. `0.1`). |
| `gateway_overhead_ms` | `float` | `0.0` | Measured Envoy + EPP fixed round-trip latency offset (ms). |
| `nixl_ctrl_ms` | `float` | `63.51` | NIXL control-plane / handshake latency per P→D transfer (ms). |
| `nixl_bw_gb_s` | `float` | `20.59` | Effective KV transfer bandwidth in decimal GB/s (`> 0`). |
| `kv_bytes_per_token` | `int` | auto-derived | Bytes of KV cache per token; auto-computed from model dimensions if omitted (required for `hybrid` models). |
| `pd_kv_blocks` | `int` | `None` | Measured per-replica KV block cap when `NixlConnector` is enabled (`>= 2`). |
| `flow_control` | `bool` | `false` | Enables EPP `flowControl` FIFO queuing under pool concurrency cap. |
| `pd_prompt_tokens` | `int` | `0` | Selective P/D bypass threshold (`0` = always disaggregate; `> 0` = requests with `input_tokens < pd_prompt_tokens` bypass remote Prefill and run locally on Decode via `prefix-based-pd-decider`). |
| `pd_non_cached_tokens` | `int` | `0` | Uncached token threshold for `prefix-based-pd-decider` (defaults to `pd_prompt_tokens` when `0`). |
| `pd_decode_overhead_ms` | `float` | `0.0` | Calibrated per-step Decode overhead intercept under P/D (`10.0` ms calibrated on 4×A800). |

### 1.5 `search_space` Fields & Built-in EPP Presets

| Field | Type | Default | Meaning |
|---|---|---|---|
| `max_num_batched_tokens` | `list[int]` | from `hardware_table` | Unique positive integers (vLLM token budget per step). |
| `max_num_seqs` | `list[int]` | from `hardware_table` | Unique positive integers (vLLM max concurrent sequences). |
| `policies` | `list[str]` | `["fcfs"]` or `["fcfs","priority"]` | Deployable: `"fcfs"`, `"priority"`. Research simulator also supports `"sjf"`, `"aging"`, `"slack"`, `"vtc"`. |
| `deployable_only` | `bool` | `true` | Restricts policies to unmodified vLLM (`fcfs`, `priority`). |
| `pd_prompt_tokens_grid` | `list[int]` | `[cluster.pd_prompt_tokens]` | Grid of selective P/D prompt length thresholds (`>= 0`, e.g. `[0, 512, 1024]`). |
| `safety_margin_pct` | `float` | `0` | Optional extra search safety margin in `[0, 100)`. |
| `epp.scorer_profiles` | `list[str] \| dict` | all 5 presets | Names from built-in `SCORERS` or custom dict `{name: {w_prefix, w_queue, w_kv, w_running, match_length_weight}}`. |
| `epp.shed_profiles` | `list[str] \| dict` | all 4 presets | Names from built-in `SHEDDING` or custom dict `{name: {concurrency_factor?, max_concurrency?, shed_enabled?, shed_rules?}}`. |

Built-in `SCORERS` presets ([`search/cluster_grid.py`](../search/cluster_grid.py)):

| Preset Name | `w_prefix` | `w_queue` | `w_kv` | `w_running` | `match_length_weight` |
|---|---:|---:|---:|---:|---:|
| `llm_d_default` | `3.0` | `2.0` | `2.0` | `0.0` | `0.0` |
| `prefix_dominant` | `6.0` | `1.0` | `1.0` | `0.0` | `0.0` |
| `prefix_length_aware` | `6.0` | `1.0` | `1.0` | `0.0` | `0.5` |
| `load_balanced` | `0.0` | `3.0` | `2.0` | `1.0` | `0.0` |
| `kv_protective` | `2.0` | `2.0` | `5.0` | `0.0` | `0.0` |

Built-in `SHEDDING` presets ([`search/cluster_grid.py`](../search/cluster_grid.py)):

| Preset Name | `concurrency_factor` | `shed_enabled` | Rules (`class`, `max_priority`, `kv`, `waiting`, `saturation`) |
|---|---:|---|---|
| `no_shed` | `1.0` | `false` | None |
| `conservative_shed` | `0.85` | `true` | `batch` (`<= -1`): KV `>= 0.85`, queue `>= 8`, sat `>= 0.90` |
| `moderate_shed` | `0.70` | `true` | `batch` (`<= -1`): KV `>= 0.70`, queue `>= 4`, sat `>= 0.75` |
| `aggressive_shed` | `0.55` | `true` | `batch` (`<= -1`): `0.55 / 2 / 0.60`; `agent` (`<= 0`): `0.92 / 16 / 0.95` |

---

## 2. Environment Profile & Calibration Metadata JSON

Validated by [`cost_model/profile.py`](../cost_model/profile.py).
- **Calibration `--meta` JSON** contains the 5 metadata keys: `version`, `profile_id`, `model`, `gpu`, `baseline`.
- **Full `EnvironmentProfile` JSON** adds `cost_model` and `hardware_table`.

### 2.1 `model` Section

| Field | Type | Required | Description |
|---|---|---|---|
| `served_name` | `string` | Yes | Logical model name exposed by vLLM (`--served-model-name`) and referenced by `ObjectiveSpec.model`. |
| `weights_path` | `string` | Yes | Hugging Face repo ID (e.g. `"Qwen/Qwen3-32B"`) or local weights directory. |
| `architecture` | `string` | Yes | One of `"dense"`, `"hybrid"`, `"moe"`. |
| `max_model_len` | `int` | Yes | Positive integer context length (`--max-model-len`). |
| `num_heads`, `num_kv_heads`, `hidden_size`, `num_hidden_layers`, `head_dim` | `int` | Optional | Model dimensions used for TP validation, KV-bytes computation, and interconnect cost modeling. |
| `hybrid_align_tokens` | `int` | `hybrid` only | State-alignment block size for hybrid architectures (e.g. `576`). |
| `num_experts`, `top_k` | `int` | `moe` only | MoE routing parameters (`num_experts >= 2`, `1 <= top_k <= num_experts`). |
| `tool_call_parser`, `reasoning_parser` | `string` | Optional | Passed through to `vllm serve` (enables `--enable-auto-tool-choice` when `tool_call_parser` is set). |
| `default_chat_template_kwargs` | `object` | Optional | JSON object passed to `--default-chat-template-kwargs`. |
| `extra_serve_args` | `object` | Optional | Extra snake_case `vllm serve` flags (cannot override scheduler-controlled flags such as `max_num_seqs`, `max_num_batched_tokens`, `tensor_parallel_size`, `port`, `host`, `kv_cache_dtype`, `scheduling_policy`, etc.). |

### 2.2 `gpu` Section

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `name_match` | `string` | Yes | — | Substring matched against `nvidia-smi` GPU name (e.g. `"A800"`, `"H800"`). |
| `count` | `int` | No | `1` | GPU count for this profile (`>= 1`). |
| `min_sm_mhz` | `float` | Yes (in profile) | — | Minimum healthy SM clock (MHz) for `thermal_gate()` (`> 0`). |
| `cool_below_c` | `float` | No | `60` | Cool-down target temperature between retries (`0 < cool_below_c < max_temp_c`). |
| `max_temp_c` | `float` | No | `85` | Hard temperature ceiling (°C) for `thermal_gate()`. |
| `max_low_clock_samples` | `int` | No | `3` | Maximum busy samples (`util >= 80%`) allowed below `min_sm_mhz` (`>= 0`). |
| `nominal_sm_mhz` | `float` | Optional | `None` | Nominal SM clock (MHz). When set alongside 7-column `gpu.csv`, `thermal_gate()` passes if `low == 0` OR (`median >= 0.95 * nominal_sm_mhz` and `low_ratio <= max_power_cap_low_ratio` and all low samples are power-cap `0x04` only, with zero `0xc8` hardware slowdowns). |
| `max_power_cap_low_ratio` | `float` | Optional | `0.03` | Allowed fraction `[0, 1]` of busy samples below `min_sm_mhz` when caused solely by `0x04` TDP cap. |
| `interconnect` | `string \| object` | Optional | — | `"nvlink"` (`alpha_us=8, bw_gb_s=400`), `"pcie"` (`alpha_us=30, bw_gb_s=30`), or custom `{"alpha_us": ..., "bw_gb_s": ..., "kind"?, "c_fixed_ms"?, "imbalance_factor"?}`. |
| `usable_vram_gib`, `weight_gib` | `float` | Optional | — | Used for TP KV-cache scaling estimates (`weight_gib < usable_vram_gib`). |

### 2.3 `baseline`, `cost_model`, and `hardware_table`

- **`baseline`**: Required keys `max_num_batched_tokens`, `max_num_seqs` (`seqs <= budget <= max_model_len`), `kv_cache_dtype` (`[a-z][a-z0-9_]*`). Optional: `policy` (must be `"fcfs"`), `tensor_parallel_size` (default `1`), `enable_expert_parallel` (default `false`).
- **`cost_model`**: `{"path": "cost_model/profiles/...cost-<sha>.json", "sha256": "<64-hex>"}`. Verified against disk file SHA-256, model architecture, and TP/EP parallel config at load time.
- **`hardware_table`**: Map keyed by `"<max_num_batched_tokens>/<max_num_seqs>"` (must include the baseline key). Each entry contains:
  - `kv_blocks` (`int >= 2`), `block_size` (`int >= 1`), `decode_capture_limit` (`0` or valid CUDA graph capture size), `prefill_capture_limit` (`0` or valid capture size), `attention_backend` (`string`, e.g. `"FLASH_ATTN"`), optional `engine_id` (`string`).

---

## 3. Deployed Topology JSON (`cluster_topology.json`)

Validated by [`control_loop/topology.py`](../control_loop/topology.py).

### 3.1 Four-Tier `mutable_scope` Authorization Matrix

| `mutable_scope` | Risk Tier | What Advisor Can Change | Requires Engine Restart? |
|---|---|---|---|
| `epp_routing_only` | `routing_hot_reload` | Scorer weights (`w_prefix`, `w_queue`, `w_kv`, `w_running`, `match_length_weight`) | **No** (live hot-reload) |
| `epp_full` | `gateway_admission` | Above + `max_concurrency`, `shed_enabled`, `shed_rules` | **No** (EPP config update) |
| `engine_and_epp` | `engine_restart` | Above + `current_engine.*` + `propagate_priority` | Yes (rolling vLLM restart) |
| `full_topology` | `topology_change` | Above + Agg ↔ P/D split (`prefill_replicas`/`decode_replicas`), TP/DP/EP | Yes (cluster re-layout) |

### 3.2 Flat Mode vs Grouped Mode (Mutually Exclusive)

**Flat mode fields**: `version` (`1`), `topology_id`, `mutable_scope`, `profile_path`, `extra_profiles`, `deployment_mode` (`"single"` | `"parallel"` | `"cluster_aggregated"` | `"cluster_disaggregated"`), `gpu_count` (`== replicas * tp * dp`), `replicas`, `tp`, `dp`, `ep`, `prefill_replicas`, `decode_replicas`, `pd_supported`, `interconnect`, `max_tp_domain`, `current_engine` (`EngineParams`), `current_epp` (`EPPConfig` gateway subset), `pd_kv_blocks`, `kv_bytes_per_token`, `nixl_ctrl_ms`, `nixl_bw_gb_s`, `gateway_overhead_ms`, `metrics_scrape_interval_s`, `flow_control`, `endpoints_path` (default `"/etc/epp/endpoints.yaml"`), `epp_template`, `endpoint_template`.

**Grouped mode fields** (cannot be mixed with flat fields): `version`, `topology_id`, `mutable_scope`, `groups` (`list[ReplicaGroup]`), `links` (`list[GroupLink]`), `current_epp`, `epp_template`, `endpoint_template`, `endpoints_path`.
- Each `ReplicaGroup`: `group_id`, `profile_path`, `gpu_count`, `interconnect`, `max_tp_domain`, `role` (`"aggregated"` | `"prefill"` | `"decode"`), `replicas`, `tp`, `dp`, `ep`, `current_engine`.
- Each `GroupLink`: `from_group`, `to_group`, `transport` (`"nvlink"` | `"rdma"` | `"tcp"`), `pd_supported`, `ctrl_ms`, `bw_gb_s`.

### 3.3 `current_epp` (`EPPConfig` & `ShedRule`)

| Field | Type | Default | Description |
|---|---|---|---|
| `routing_mode` | `string` | `"epp"` | `"epp"` or `"round_robin"` (baseline comparison). |
| `class_priorities` | `dict[str, int]` | `{"chat": 10, "agent": 0, "batch": -10}` | Class → integer priority mapping. |
| `default_class` | `string` | `"agent"` | Fallback class when header is missing and length falls between short/long thresholds. |
| `short_max_input_tokens` | `int` | `512` | Upper token threshold for auto-classifying as `chat` (`0 <= short < long`). |
| `long_min_input_tokens` | `int` | `2048` | Lower token threshold for auto-classifying as `batch`. |
| `propagate_priority` | `bool` | `true` | Forward request priority to vLLM `--scheduling-policy priority`. |
| `w_prefix`, `w_queue`, `w_kv`, `w_running` | `float` | `3.0, 2.0, 2.0, 0.0` | Non-negative scorer weights (`>= 0`). |
| `match_length_weight` | `float` | `0.0` | Prefix match length bonus weight in `[0, 1]`. |
| `match_length_scale_tokens` | `int` | `8192` | Normalization scale (tokens) for prefix match length (`> 0`). |
| `prefix_source` | `string` | `"approx_lru"` | `"approx_lru"` or `"exact_kv"`. |
| `lru_capacity_per_server` | `int` | `31250` | Approximate prefix LRU entries per replica (`> 0`). |
| `max_concurrency` | `int` | `100` | Concurrency detector cap per replica (`> 0`). |
| `shed_enabled` | `bool` | `false` | Enables `objective-slo-admitter`. |
| `shed_rules` | `list[ShedRule]` | `[]` | Each rule: `req_class`, `max_priority`, optional `kv_usage_threshold` `(0,1]`, `waiting_queue_threshold` `>= 0`, `concurrency_saturation_threshold` `> 0`. |

---

## 4. EPP Gateway Configuration YAML (`epp_config.yaml`)

Rendered by [`apply/epp_config.py`](../apply/epp_config.py) and loaded by `epp-objective --config-file /etc/epp/epp_config.yaml --watch-config-file`.

### 4.1 Top-Level Structure

| Key | Description |
|---|---|
| `apiVersion` | `"llm-d.ai/v1"` |
| `kind` | `"EndpointPickerConfig"` |
| `featureGates` | `["flowControl"]` |
| `requestHandler.propagatePriority` | `true` / `false` — forwards EPP priority to vLLM. |
| `plugins` | List of `{name, type, parameters?}` plugin declarations. |
| `schedulingProfiles` | List of `{name, plugins: [{pluginRef, weight?}]}`. Aggregated uses a single `"default"` profile; P/D uses `"prefill"` and `"decode"` profiles. |
| `flowControl.saturationDetector.pluginRef` | References `"concurrency-detector"`. |
| `flowControl.priorityBands` | Optional list `[{priority: 10}, {priority: 0}, {priority: -10}]` — prevents low-priority `batch` requests from head-of-line blocking `chat` requests inside EPP FlowControl. |
| `dataLayer.sources` | Metric and KV-event extractors (`metrics-data-source` → `core-metrics-extractor`; `endpoint-notification-source` → `precise-prefix-cache-producer`). |
| `dataLayer.discovery.endpoints.pluginRef` | `"file-discovery"` in standalone mode (omitted when Kubernetes `InferencePool` discovery is used). |

### 4.2 Plugin Reference

| Plugin `type` | Key `parameters` | Behavior |
|---|---|---|
| `objective-classifier` *(custom Go)* | `classHeader` (default `"x-request-class"`), `defaultClass` (`"agent"`), `classPriorities` (map `string -> int`), `tokenThresholds: {shortMaxInputTokens, longMinInputTokens}` | Reads header or estimates prompt tokens (`bytes / 4`), sets `objective-request-class` and `PriorityKey`. |
| `objective-slo-admitter` *(custom Go)* | `saturationDetectorRef` (required), `maxEndpoints` (optional `>= 1`), `rules[]`: `{class, maxPriority, kvUsageThreshold?, waitingQueueThreshold?, concurrencySaturationThreshold?}` | Evaluates pool average KV/queue + detector saturation; returns HTTP `429` (`x-llm-d-request-dropped-reason: rejected-saturated`) when matched. Disabled automatically when live endpoint count exceeds `maxEndpoints` (useful during scale-out). |
| `approx-prefix-cache-producer` | `autoTune: false`, `blockSizeTokens`, `lruCapacityPerServer`, `maxPrefixTokensToMatch`, `excludeDecodeWhenDisaggregated` (`true` for `hybrid` models with selective P/D) | Tracks approximate prompt prefix placement per replica in gateway memory. |
| `precise-prefix-cache-producer` + `token-producer` + `endpoint-notification-source` | `token-producer`: `{modelName, vllm: {url}}`; `precise-prefix-cache-producer`: `{tokenProcessorConfig: {blockSizeTokens}}` | Subscribes to exact vLLM ZMQ KV cache events (`prefix_source: exact_kv`). |
| `prefix-cache-scorer` | Optional `prefixMatchInfoProducerName`, `matchLengthWeight`, `matchLengthScaleTokens` | Scores endpoints by prefix cache overlap. |
| `queue-scorer` / `kv-cache-utilization-scorer` / `running-requests-size-scorer` / `max-score-picker` | *(none)* | Upstream load-aware scorers and argmax picker. |
| `always-disagg-pd-decider` | *(none)* | Routes every request through Prefill → Decode. |
| `prefix-based-pd-decider` | `promptTokens`, `nonCachedTokens`, `prefixMatchInfoProducerName: "approx-prefix-cache-producer"` | Bypasses remote Prefill when `prompt_tokens < promptTokens` (strict `<`) or uncached tokens `< nonCachedTokens`, running short prompts directly on Decode. |
| `disagg-profile-handler` | `deciders: {prefill: "<decider_plugin_name>"}` | Coordinates `"prefill"` and `"decode"` scheduling profiles. |
| `prefill-filter` / `decode-filter` | *(none)* | Filters endpoints by `llm-d.ai/role: prefill` or `decode`. |
| `concurrency-detector` | `maxConcurrency`, `concurrencyMode: "requests"` | Tracks per-endpoint concurrency saturation for FlowControl and `objective-slo-admitter`. |
| `metrics-data-source` + `core-metrics-extractor` | `interval` (e.g. `"0.100000000s"`) | Scrapes vLLM `/metrics` for KV usage and waiting queue length. |
| `file-discovery` | `path` (e.g. `"/etc/epp/endpoints.yaml"`), `watchFile: true` | Watches `endpoints.yaml` for live endpoint addition/removal (zero-downtime scaling / hotspot eviction). |

> **Hot-Reload Safety Boundary**: When `FileHotReloadApplier` updates `epp_config.yaml`, it enforces that **only `schedulingProfiles`** (weights and plugin references) changed, the set of profile names is unchanged, all referenced plugins exist in `plugins`, no duplicate YAML keys exist, and file size is `<= 1 MiB`.

---

## 5. File-Discovery Endpoints YAML (`endpoints.yaml`)

Used in standalone (non-Kubernetes) deployments with `file-discovery`:

```yaml
endpoints:
  - name: vllm-0
    namespace: default
    address: "127.0.0.1"
    port: "8000"            # Prefill points directly to vLLM port; Decode points to pd-sidecar port!
    zmqPort: 8004           # Optional: only when prefix_source == "exact_kv"
    labels:
      llm-d.ai/engine-type: vllm
      llm-d.ai/role: prefill  # "prefill" or "decode" (omitted in aggregated mode)
```

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | `string` | Yes | Unique endpoint name. |
| `namespace` | `string` | Yes | Namespace identifier (default `"default"`). |
| `address` | `string` | Yes | IPv4 address of the backend host. |
| `port` | `string` | Yes | Quoted TCP port string. In P/D mode, **Prefill** uses the vLLM port (e.g. `"8000"`), while **Decode** uses the `pd-sidecar` port (e.g. `"8010"`), NOT the raw Decode vLLM port. |
| `zmqPort` | `int` | Optional | ZMQ KV-event publisher port when `prefix_source: "exact_kv"`. |
| `labels` | `map[string]string` | Yes | Must include `llm-d.ai/engine-type: vllm`; P/D mode requires `llm-d.ai/role: prefill` or `decode`. |

---

## 6. vLLM Launch Plan JSON (`vllm_launch_plan.json`)

Generated by `apply.deployer.plan()` / `render_cluster_bundle()`. Key fields:

| Field | Description |
|---|---|
| `model`, `selection` | Model served name and `"recommended"` (or `"baseline"`). |
| `params` | Winning `max_num_batched_tokens`, `max_num_seqs`, `kv_cache_dtype`, optional `policy`. |
| `profile`, `expected_hardware`, `diff_from_default` | Pinned profile summary (with `hardware_sha256`), expected KV blocks / capture limits, and diff from default vLLM flags. |
| `num_replicas`, `gpu_count` | Total replicas and GPUs. |
| `control_loop` | Optional persisted physical calibration boundaries (`nixl_ctrl_ms`, `nixl_bw_gb_s`, `kv_bytes_per_token`, `gateway_overhead_ms`, etc.) so `FileBundleTopologyProvider` can round-trip them cleanly. |
| `replicas[]` | Per-replica launch specification: `port` (vLLM HTTP port), `env` (`CUDA_VISIBLE_DEVICES`, and `VLLM_NIXL_SIDE_CHANNEL_PORT` in P/D mode), `role` (`"prefill"` / `"decode"` in P/D mode), `expected_kv_blocks`, `cmd` (full `vllm serve` argv including `--kv-transfer-config` for `NixlConnector` in P/D mode), and `sidecar_cmd` (Decode replicas only: `pd-sidecar --port=... --model-server-port=... --kv-connector=nixlv2 --secure-serving=false`). |

---

## 7. Online Switcher Catalog JSON (`catalog.json`)

Used by `control_loop.cli replay-online` and `OnlineSwitcher` (see [`examples/fixtures/stage8b/catalog.json`](../examples/fixtures/stage8b/catalog.json)).

### Top-Level Keys
- `current_regime`: Starting regime name (`"light"`, `"agent_prefix"`, `"long_prefill"`, or `"mixed_overload"`).
- `plan_evidence`: Optional `{plan_id: "offline search summary string"}` recorded into `SwitchAuditEvent.reason`.
- `thresholds`: `RegimeThresholds` object (below).
- `policy`: `SwitcherPolicy` object (below).
- `regime_plans`: Map `{regime_name: ApplyPlan_dict}` where every plan has `mutable_scope == "epp_routing_only"` and shares the same `topology_id`.

### `thresholds` (`RegimeThresholds` — Hysteresis Enter/Exit Watermarks)

Classification priority order: **`mixed_overload` > `agent_prefix` > `long_prefill` > `light`**.
To **enter** a regime, metrics must be `>= enter_*`; to **stay** in that regime, metrics only need to stay `> exit_*` (`0 <= exit_* < enter_*`).

| Field | Default | Meaning |
|---|---:|---|
| `enter_overload_rps` / `exit_overload_rps` | `8.0` / `6.0` | Mixed-traffic arrival rate (req/s) to enter/exit `mixed_overload`. |
| `enter_concurrency` / `exit_concurrency` | `32` / `24` | Mixed-traffic `peak_inflight` to enter/exit `mixed_overload`. |
| `enter_shed_rate` / `exit_shed_rate` | `0.15` / `0.05` | HTTP 429 shed rate `[0, 1]` to enter/exit `mixed_overload` (triggers even without `batch_share`). |
| `batch_share` | `0.2` | Minimum `batch` share (or `>= 2` classes each `>= batch_share`) to count as mixed traffic. |
| `enter_prefix_reuse` / `exit_prefix_reuse` | `0.40` / `0.25` | Prefix block reuse rate `[0, 1]` to enter/exit `agent_prefix`. |
| `agent_share` | `0.5` | Minimum `agent` class share to qualify for `agent_prefix` without token-shape gate. |
| `prefix_min_input` / `prefix_max_output` | `512` / `128` | Alternative shape gate (`input_p50 >= 512` and `output_p50 <= 128`) for `agent_prefix`. |
| `enter_long_ratio` / `exit_long_ratio` | `0.6` / `0.4` | Fraction of long prompts (`>= 2048` tok) to enter/exit `long_prefill`. |
| `enter_long_rps` / `exit_long_rps` | `2.0` / `1.0` | Minimum arrival rate (req/s) required alongside `long_ratio` for `long_prefill`. |

### `policy` (`SwitcherPolicy`)

| Field | Default | Constraints & Meaning |
|---|---:|---|
| `confirm_windows` | `2` | Consecutive windows (`>= 1`) a new regime must hold before triggering hot-reload (prevents spike flapping). |
| `cooldown_s` | `60.0` | Minimum seconds (`>= 0`) between consecutive switches. |
| `observe_windows` | `2` | Post-switch observation windows (`>= 1`) that must pass health checks before emitting `verified`. |
| `blacklist_ttl_s` | `300.0` | Seconds (`>= 0`) a rolled-back `plan_id` is blacklisted from re-entry. |
| `rollback_ttft_p99_ms` | `None` | Absolute TTFT P99 SLO ceiling (ms); exceeding triggers immediate rollback (`> 0`). |
| `rollback_tbt_p99_ms` | `None` | Absolute TBT P99 SLO ceiling (ms); exceeding triggers immediate rollback (`> 0`). |
| `rollback_error_rate` | `0.05` | Max tolerable non-429 error rate `[0, 1]` before immediate rollback. |
| `rollback_degradation_pct` | `20.0` | Max relative latency increase (%) over pre-switch baseline before rollback (`>= 0`). |
| `min_observe_samples` | `5` | Minimum valid post-switch completed requests (`>= 1`) required before judging an observation window. |

---

## 8. Input Traces & Telemetry Formats

### `requests.jsonl` (Trace & Daily Archive Input)
One JSON object per line. Accepts either `RawRequestRecord` keys (`req_id`, `arrival_s`, `input_tokens`, `output_tokens`, `first_token_s`, `end_s`, `http_status`, `req_class`, `error`, `prefix_tokens`, `block_hashes`, `tenant_id`, `priority`, `slo_ttft_ms`, `slo_e2e_ms`) or benchmark output aliases (`id` → `req_id`, `send_s` / `planned_s` → `arrival_s`, `first_s` → `first_token_s`).

### `metadata.jsonl` (Optional 429 Backfill)
One JSON object per line with `RequestMetadata` fields: `req_id`, `input_tokens`, `output_tokens`, optional `req_class`, `prefix_tokens`, `block_hashes`.

### `gpu.csv` (or per-GPU `gpu-0.csv`, `gpu-1.csv`, ...)
Supports headerless 6-column or 7-column `nvidia-smi` CSV, or headered CSV with column aliases (`timestamp` / `timestamp_s`, `index` / `gpu_index`, `utilization.gpu` / `util_pct`, `temperature.gpu` / `temp_c`, `clocks.current.sm` / `sm_mhz`, `clocks_throttle_reasons.active` / `throttle_mask`):

```bash
# Recommended 7-column collection command (enables sw_power_cap vs hardware slowdown distinction):
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.current.sm,clocks_throttle_reasons.active \
  --format=csv,noheader,nounits -l 1 > gpu.csv
```

---

## 9. Gateway & Kubernetes Manifests (`deploy/`)

- **Standalone Envoy ([`deploy/standalone/envoy_epp.yaml`](../deploy/standalone/envoy_epp.yaml))**:
  - `listeners[0].address.port_value`: Public OpenAI-compatible ingress port (default `8080`).
  - `http_filters`: Strips incoming `x-gateway-destination-endpoint`, forwards request/response headers & full-duplex bodies to `epp` (`127.0.0.1:9002`, HTTP/2 gRPC `ext_proc`), and routes to `original_destination_cluster` using the EPP-injected `x-gateway-destination-endpoint` header.
  - `route.timeout` / `idle_timeout` / `message_timeout`: `600s` (suitable for long-context SSE streams).
- **Kubernetes Gateway API Inference Extension ([`deploy/kind/inferencepool.yaml`](../deploy/kind/inferencepool.yaml), [`deploy/kind/inferenceobjectives.yaml`](../deploy/kind/inferenceobjectives.yaml))**:
  - `InferencePool` (`inference.networking.k8s.io/v1`): Selects vLLM pods via `spec.selector.matchLabels`, declares `spec.targetPorts`, and binds `spec.endpointPickerRef` to the `epp-objective` Service (gRPC port `9002`).
  - `InferenceObjective` (`llm-d.ai/v1`): Declares class priorities (`chat: 10`, `agent: 0`, `batch: -10`) referencing the target `InferencePool`.
