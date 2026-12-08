# API, Data Structures & Developer Reference

**English** | [中文文档](api-reference_zh.md)

This document is the complete programmatic reference for integrating **LLM Objective Scheduler** into custom platforms, building custom SPI adapters, embedding the simulator/searcher in Python pipelines, or extending the Go `epp-objective` gateway plugins.

> Looking for JSON/YAML file schemas and field explanations? See the [Configuration Reference](configuration-reference.md).
> Looking for step-by-step rollout procedures? See the [Production Deployment Guide](production-deployment.md).

---

## Table of Contents

1. [Architecture of Open Interfaces](#1-architecture-of-open-interfaces)
2. [Core Data Structures](#2-core-data-structures)
   - [2.1 ValueObject Serialization Contract](#21-valueobject-serialization-contract)
   - [2.2 Control-Loop & SPI Types (`control_loop.interfaces`)](#22-control-loop--spi-types-control_loopinterfaces)
   - [2.3 Topology Types (`control_loop.topology`)](#23-topology-types-control_looptopology)
   - [2.4 Online Regime & Switcher Types (`control_loop.regime`, `control_loop.switcher`, `control_loop.dynamo_bridge`)](#24-online-regime--switcher-types)
   - [2.5 Simulator & Spec Types (`simulator.types`, `simulator.cluster`, `spec.parser`)](#25-simulator--spec-types)
3. [Enterprise SPI Protocols (`control_loop.interfaces`)](#3-enterprise-spi-protocols-control_loopinterfaces)
   - [3.1 `TopologyProvider`](#31-topologyprovider)
   - [3.2 `TraceSource` & `BaseTraceSource`](#32-tracesource--basetracesource)
   - [3.3 `ApplyAdapter`](#33-applyadapter)
   - [3.4 `NotificationSink`](#34-notificationsink)
   - [3.5 `ScalerSignalSink`](#35-scalersignalsink)
4. [Programmatic Python Functions & Classes](#4-programmatic-python-functions--classes)
   - [4.1 Offline Daily Control Loop](#41-offline-daily-control-loop)
   - [4.2 Online Fast Control Loop & Hash-Chained Audit](#42-online-fast-control-loop--hash-chained-audit)
   - [4.3 Autoscaler / Planner Capacity Bridge](#43-autoscaler--planner-capacity-bridge)
   - [4.4 Spec, Search, Simulation & Bundle Rendering SDK](#44-spec-search-simulation--bundle-rendering-sdk)
5. [Gateway HTTP Wire Contract & Go EPP Plugin Interfaces](#5-gateway-http-wire-contract--go-epp-plugin-interfaces)
6. [Runnable Developer Examples](#6-runnable-developer-examples)
   - [Example 1: Custom SPI Adapters + Daily Closed Loop](#example-1-custom-spi-adapters--daily-closed-loop)
   - [Example 2: Online Regime Detection, Hot-Reload Switching & Audit Verification](#example-2-online-regime-detection-hot-reload-switching--audit-verification)
   - [Example 3: Connecting `DynamoBridge` to an External Autoscaler](#example-3-connecting-dynamobridge-to-an-external-autoscaler)
   - [Example 4: Programmatic Search & EPP Bundle Rendering](#example-4-programmatic-search--epp-bundle-rendering)
   - [Example 5: Calling the Gateway with Traffic Classes & Handling 429 Shedding](#example-5-calling-the-gateway-with-traffic-classes--handling-429-shedding)

---

## 1. Architecture of Open Interfaces

All platform-specific I/O is isolated behind five Python `typing.Protocol` interfaces in [`control_loop/interfaces.py`](../control_loop/interfaces.py). You can adopt built-in local implementations first and swap in enterprise backends one interface at a time:

| SPI Protocol | Responsibility | Built-in Reference Implementation | Typical Enterprise Replacement |
|---|---|---|---|
| `TopologyProvider` | Read current deployed topology & `mutable_scope` | `StaticTopologyProvider`, `FileBundleTopologyProvider` | Kubernetes CRD / ArgoCD / CMDB reader |
| `TraceSource` | Read daily request logs, metadata, iterations, GPU telemetry | `LocalFileTraceSource` | ClickHouse / OpenTelemetry / Prometheus query client |
| `ApplyAdapter` | Apply an approved `ApplyPlan` and roll back by `ApplyReceipt` | `BundleExportApplier`, `FileHotReloadApplier` | GitOps PR creator / Kubernetes ConfigMap patcher |
| `NotificationSink` | Deliver daily `AdvisoryNotice` and online `SwitchAuditEvent` | `JsonlAuditNotificationSink` | Slack / PagerDuty / Feishu / DingTalk / SIEM webhook |
| `ScalerSignalSink` | Emit quantitative `ScaleOutSignal` when physical capacity is exhausted | `JsonlScalerSignalSink` | NVIDIA Dynamo Planner / KEDA / Cluster Autoscaler client |

---

## 2. Core Data Structures

### 2.1 ValueObject Serialization Contract

Every control-loop dataclass inherits from `control_loop.interfaces.ValueObject` (all are `@dataclass(frozen=True)`):

- **Strict construction & deserialization validation**: `__post_init__` checks every field against its type annotation (`int` rejects `bool`, `float` rejects `NaN`/`Inf`, non-empty strings except `req_class`, valid ISO-8601 strings for `timestamp` / `created_at` / `applied_at`, valid enum values for `mutable_scope`).
- **Round-trip JSON helpers**:
  - `obj.to_dict() -> dict` — converts to a JSON-serializable dictionary.
  - `Cls.from_dict(data: dict) -> Cls` — recursively reconstructs nested `ValueObject`s and tuples, applying identical validation.
- **Units**: All timestamps and durations in `control_loop` are in **seconds** (except explicitly suffixed `*_ms` latency fields in milliseconds and `*_gb_s` bandwidth fields in decimal GB/s).

---

### 2.2 Control-Loop & SPI Types (`control_loop.interfaces`)

#### `EngineParams`
Deployed or candidate vLLM engine scheduling parameters.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `max_num_batched_tokens` | `int` | *required* | `>= max_num_seqs` |
| `max_num_seqs` | `int` | *required* | `>= 1` |
| `policy` | `str` | `"fcfs"` | `"fcfs"` or `"priority"` |
| `kv_cache_dtype` | `str` | `"auto"` | Non-empty string (e.g. `"auto"`, `"fp8"`) |

#### `RawRequestRecord`
A single gateway request observation. Failed or shed (`429`) records may omit token counts and `first_token_s`.

| Field | Type | Default | Constraints & Semantics |
|---|---|---|---|
| `req_id` | `str` | *required* | Unique non-empty request identifier |
| `arrival_s` | `float` | *required* | `>= 0`; request arrival timestamp in seconds |
| `input_tokens` | `int \| None` | `None` | `>= 1` when present; required for successful requests unless backfilled by `RequestMetadata` |
| `output_tokens` | `int \| None` | `None` | `>= 1` when present |
| `first_token_s` | `float \| None` | `None` | `>= arrival_s`; timestamp of first generated token |
| `end_s` | `float \| None` | `None` | `>= first_token_s` (or `>= arrival_s`); completion timestamp |
| `http_status` | `int \| None` | `None` | `100 <= status <= 599`; `429` is classified as shed |
| `req_class` | `str` | `""` | Traffic class (e.g. `"chat"`, `"agent"`, `"batch"`); empty string allowed |
| `error` | `str \| None` | `None` | Non-empty error message if request failed |
| `prefix_tokens` | `int` | `0` | `0 <= prefix_tokens <= input_tokens` |
| `block_hashes` | `tuple[str, ...]` | `()` | Chained prefix block hashes; no empty hash strings |
| `tenant_id` | `str` | `"default"` | Tenant identifier |
| `priority` | `int` | `0` | Integer request priority (higher = more urgent) |
| `slo_ttft_ms` | `float \| None` | `None` | `> 0` when present |
| `slo_e2e_ms` | `float \| None` | `None` | `> 0` when present |

#### `RequestMetadata`
Optional demand backfill keyed by `req_id`, primarily used to eliminate survivorship bias when `429`-shed requests did not reach vLLM tokenization.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `req_id` | `str` | *required* | Matches `RawRequestRecord.req_id` |
| `input_tokens` | `int` | *required* | `>= 1` |
| `output_tokens` | `int` | *required* | `>= 1` |
| `req_class` | `str` | `""` | Optional class backfill |
| `prefix_tokens` | `int` | `0` | `0 <= prefix_tokens <= input_tokens` |
| `block_hashes` | `tuple[str, ...]` | `()` | No empty strings |

#### `GpuSample`
Single GPU telemetry point used by the daily thermal/clock gate.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `timestamp_s` | `float` | *required* | `>= 0` (Unix epoch or relative seconds) |
| `gpu_index` | `int` | *required* | `>= 0` |
| `temp_c` | `float` | *required* | `>= 0` (°C) |
| `sm_mhz` | `float` | *required* | `>= 0` (SM clock MHz) |
| `util_pct` | `float` | *required* | `0 <= util_pct <= 100` |
| `throttle_mask` | `int \| None` | `None` | Optional `nvidia-smi` `clocks_throttle_reasons.active` bitmask (`0x04` = `sw_power_cap`; `0xc8` = hardware slowdown bits). Omitted from `to_dict()` when `None`. |

#### `ApplyPlan`
Concrete change bundle awaiting approval or hot-reload execution. Enforces `mutable_scope` boundaries at construction time!

| Field | Type | Default | Constraints |
|---|---|---|---|
| `plan_id` | `str` | *required* | Deterministic fingerprint or unique plan identifier |
| `topology_id` | `str` | *required* | Target deployment identifier |
| `mutable_scope` | `str` | *required* | One of `"epp_routing_only"`, `"epp_full"`, `"engine_and_epp"`, `"full_topology"` |
| `risk_tier` | `str` | *required* | Typically `"routing_hot_reload"`, `"gateway_admission"`, `"engine_restart"`, `"topology_change"` |
| `created_at` | `str` | *required* | ISO-8601 timestamp (e.g. `"2026-12-08T00:00:00+00:00"`) |
| `target_engine` | `EngineParams \| None` | `None` | **Forbidden** when `mutable_scope` is `epp_routing_only` or `epp_full` |
| `rendered_epp_yaml` | `str \| None` | `None` | Rendered `EndpointPickerConfig` YAML (`rendered_epp_yaml` or `launch_plan` must be non-`None`) |
| `rendered_endpoints_yaml` | `str \| None` | `None` | **Requires** `mutable_scope == "full_topology"` |
| `launch_plan` | `dict \| None` | `None` | Rendered vLLM launch plan; **forbidden** in `epp_routing_only` / `epp_full` |
| `diff` | `dict` | `{}` | Field-level `{field_path: {"before": ..., "after": ...}}`. Keys are strictly checked against `mutable_scope`! |

Allowed `diff` keys by `mutable_scope`:
- `epp_routing_only`: `current_epp.{w_prefix, w_queue, w_kv, w_running, match_length_weight}`
- `epp_full`: above + `current_epp.{max_concurrency, shed_enabled, shed_rules}`
- `engine_and_epp`: above + `current_engine.*` + `current_epp.propagate_priority`
- `full_topology`: unrestricted (includes `deployment_mode`, `prefill_replicas`, `decode_replicas`, `tp`, `dp`, `ep`)

#### `ApplyReceipt`
Cryptographically verifiable receipt returned by `ApplyAdapter.apply()` and `rollback()`.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `revision_id` | `str` | *required* | Unique applied revision ID |
| `plan_id` | `str` | *required* | Plan ID that produced this revision |
| `mutable_scope` | `str` | *required* | One of `SCOPES` |
| `target_dir` | `str` | *required* | Resolved deployment target directory / namespace path |
| `files_sha256` | `dict[str, str]` | *required* | Map `{filename: 64-char-lowercase-hex-sha256}` |
| `applied_at` | `str` | *required* | ISO-8601 timestamp |
| `rollback_from` | `str \| None` | `None` | Revision ID rolled back from, or `None` for forward apply |

#### `AdvisoryNotice`
Summary delivered to `NotificationSink.notify_advisory()`.

| Field | Type | Constraints |
|---|---|---|
| `advisory_id` | `str` | Unique identifier |
| `date` | `str` | ISO date `YYYY-MM-DD` |
| `topology_id` | `str` | Target topology ID |
| `action` | `str` | One of `"observing_only"`, `"skip_dirty_data"`, `"infeasible_in_scope"`, `"keep_current"`, `"recommend_change"` |
| `risk_tier` | `str` | Risk tier or `"none"` |
| `summary` | `str` | Human-readable summary |
| `markdown_path` | `str` | Path to rendered `advisory.md` |
| `json_path` | `str` | Path to full `advisory.json` |

#### `SwitchAuditEvent`
Emitted by `OnlineSwitcher` to `NotificationSink.notify_switch()`.

| Field | Type | Description |
|---|---|---|
| `event_id` | `str` | `"{topology_id}/{window_end_s}/{event_type}"` |
| `timestamp` | `str` | UTC ISO-8601 timestamp derived from `window_end_s` |
| `topology_id` | `str` | Target topology ID |
| `event_type` | `str` | `"switch"`, `"verified"`, `"rollback"`, `"regime_change"`, `"blocked_blacklist"`, `"blocked_cooldown"` |
| `from_state` | `str` | Previous regime name (`light`, `agent_prefix`, `long_prefill`, `mixed_overload`) |
| `to_state` | `str` | Target regime name |
| `from_revision` | `str` | Active `revision_id` before event |
| `to_revision` | `str` | Active `revision_id` after event |
| `reason` | `str` | Explanation including metrics, blacklist expiry, or cooldown elapsed |
| `window_metrics` | `dict[str, float]` | Numeric fields from `WindowStats` plus `share_<class>` |

#### `ScaleOutSignal`
Emitted by `DynamoBridge` to `ScalerSignalSink.emit()`.

| Field | Type | Constraints |
|---|---|---|
| `topology_id` | `str` | Target topology ID |
| `bottleneck` | `str` | `"prefill"`, `"decode"`, `"kv"`, or `"concurrency"` |
| `deficit_pct` | `float` | `>= 0`; estimated capacity gap percentage |
| `current_gpu_count` | `int` | `>= 1` |
| `suggested_delta_gpus` | `int` | `>= 1`; linear capacity increment clamped to `max_gpu_count` |
| `reason` | `str` | Triggering SLO or offline diagnosis detail |
| `timestamp` | `str` | UTC ISO-8601 timestamp |

---

### 2.3 Topology Types (`control_loop.topology`)

- **`ReplicaGroup`**: `(group_id, profile_path, gpu_count, interconnect, max_tp_domain, role, replicas, tp, dp, ep, current_engine)` where `role in ("aggregated", "prefill", "decode")` and `gpu_count == replicas * tp * dp`.
- **`GroupLink`**: `(from_group, to_group, transport, pd_supported, ctrl_ms, bw_gb_s)` where `transport in ("nvlink", "rdma", "tcp")`, `from_group != to_group`, `ctrl_ms >= 0`, `bw_gb_s > 0`.
- **`DeployedTopology`**: Supports either **flat** mode (`deployment_mode`, `gpu_count`, `replicas`, `current_engine`, `profile_path`, ...) or **grouped** mode (`groups`, `links`) — mutually exclusive. Full field-by-field documentation is in [Configuration Reference §3](configuration-reference.md#3-deployed-topology-json-cluster_topologyjson).
  - Key methods: `effective_groups() -> tuple[ReplicaGroup, ...]`, `is_heterogeneous -> bool`, `flat() -> DeployedTopology`.

---

### 2.4 Online Regime & Switcher Types

#### `WindowStats` (`control_loop.regime`)
Sliding-window traffic profile and observed latency/error metrics:

| Field | Type | Description |
|---|---|---|
| `window_start_s`, `window_end_s` | `float` | Half-open window `[start, end)` in seconds (`end > start`) |
| `request_count` | `int` | Number of requests arriving in the window |
| `arrival_rps` | `float` | `request_count / (window_end_s - window_start_s)` |
| `input_tokens_p50`, `input_tokens_p95`, `output_tokens_p50` | `float \| None` | Token length percentiles of arrivals |
| `long_ratio` | `float` | Fraction of arrivals with `input_tokens >= long_threshold_tokens` |
| `prefix_reuse_rate` | `float \| None` | `1 - unique(block_hashes) / total(block_hashes)` |
| `class_shares` | `dict[str, float]` | Fraction of arrivals per `req_class` |
| `observed_ttft_p99_ms` | `float \| None` | P99 TTFT (ms) of first-token events falling in the window |
| `observed_tbt_p99_ms` | `float \| None` | P99 TBT (ms) of completions falling in the window |
| `error_rate` | `float` | Non-429 failure fraction among completed responses `[0, 1]` |
| `shed_rate` | `float` | HTTP 429 fraction among completed responses `[0, 1]` |
| `peak_inflight` | `int \| None` | Maximum concurrent in-flight requests observed during the window |

#### `RegimeThresholds` (`control_loop.regime`) & `SwitcherPolicy` (`control_loop.switcher`)
See [Configuration Reference §7](configuration-reference.md#7-online-switcher-catalog-json-catalogjson) for every field, default, and hysteresis rule.

#### `PlannerAllocationEvent` (`control_loop.dynamo_bridge`)
Notification fed back into `DynamoBridge.on_planner_allocation()` after an external autoscaler finishes scaling or re-splitting P/D replicas:

| Field | Type | Constraints |
|---|---|---|
| `event_id` | `str` | Unique event ID (duplicate identical events are idempotent; same `event_id` with different payload is rejected) |
| `timestamp` | `str` | **Timezone-aware** ISO-8601 timestamp (must increase monotonically) |
| `topology_id` | `str` | Must match current topology |
| `gpu_count` | `int` | `>= 1` |
| `deployment_mode` | `str` | `"cluster_aggregated"` or `"cluster_disaggregated"` |
| `prefill_replicas` | `int \| None` | `None` for aggregated; `>= 1` for disaggregated |
| `decode_replicas` | `int \| None` | `None` for aggregated; `>= 1` for disaggregated (`P + D == gpu_count`) |
| `reason` | `str` | Human-readable allocation reason |

---

### 2.5 Simulator & Spec Types

- **`RequestSpec`** (`simulator.types`): `(req_id, arrival_s, input_tokens, output_tokens, block_hashes=(), prefix_tokens=0, tenant_id="default", slo_ttft_ms=None, slo_e2e_ms=None, req_class="", priority=0)`
- **`EngineConfig`** (`simulator.types`): `(max_num_batched_tokens, max_num_seqs, kv_blocks, block_size=64, enable_prefix_caching=False, decode_capture_limit=512, prefill_capture_limit=512, policy="fcfs", policy_params={}, architecture="dense", hybrid_align_tokens=576, measurement_duration_s=0.0, async_scheduling=False)`
- **`ShedRule`** (`simulator.cluster`): `(req_class, max_priority, kv_usage_threshold=None, waiting_queue_threshold=None, concurrency_saturation_threshold=None)`
- **`EPPConfig`** (`simulator.cluster`): Full cluster gateway simulation config (routing weights, prefix cache source, shedding rules, P/D split, NIXL transfer parameters, `pd_prompt_tokens`, `pd_non_cached_tokens`, `pd_decode_overhead_ms`). See [Configuration Reference §3.3](configuration-reference.md#33-current_epp-eppconfig--shedrule).
- **`ObjectiveSpec` / `Primary` / `Constraint`** (`spec.parser`): Parsed objective JSON; `evaluate_metrics(metrics, spec, *, apply_margin=False, allow_missing_samples=False)` returns `{"primary_value", "score", "feasible", "constraints"}`.

---

## 3. Enterprise SPI Protocols (`control_loop.interfaces`)

All five protocols are `@runtime_checkable` (`isinstance(obj, ApplyAdapter)` works at runtime).

### 3.1 `TopologyProvider`
```python
@runtime_checkable
class TopologyProvider(Protocol):
    def snapshot(self) -> DeployedTopology: ...
```
- **Contract**: Return a fresh, consistent `DeployedTopology` snapshot reflecting currently running replicas, engine parameters, EPP settings, and authorized `mutable_scope`.
- **Built-ins**:
  - `StaticTopologyProvider(source, **overrides)` — loads from a `DeployedTopology`, topology JSON path/dict, or `recommendation.json`.
  - `FileBundleTopologyProvider(bundle_dir, *, mutable_scope="engine_and_epp", **overrides)` — parses `vllm_launch_plan.json`, `endpoints.yaml`, and `epp_config.yaml`, verifying cross-file port/role/parameter consistency.

### 3.2 `TraceSource` & `BaseTraceSource`
```python
@runtime_checkable
class TraceSource(Protocol):
    def read_requests(self) -> list[RawRequestRecord]: ...
    def read_request_metadata(self) -> dict[str, RequestMetadata] | None: ...
    def read_iterations(self) -> list[dict] | None: ...
    def read_gpu_samples(self) -> list[GpuSample] | None: ...
```
- **Contract**: Inherit from `BaseTraceSource` if you only want to implement `read_requests()` (the other three methods default to returning `None`).
  - Returning `read_request_metadata()` lets `archive_day()` backfill token lengths for `429`-shed requests so `survivorship_bias_warning` stays `False`.
  - Returning `read_gpu_samples()` enables the automatic thermal/clock quality gate (`dirty=True` skips advising when GPUs suffered hardware throttling or overheating).
- **Built-in**: `LocalFileTraceSource(requests, *, metadata=None, iterations_path=None, gpu_csv=None)`.

### 3.3 `ApplyAdapter`
```python
@runtime_checkable
class ApplyAdapter(Protocol):
    def apply(self, plan: ApplyPlan, *, target_dir: Path | None = None) -> ApplyReceipt: ...
    def rollback(self, previous: ApplyReceipt) -> ApplyReceipt: ...
```
- **Contract**:
  - `apply()` **must be idempotent** for repeated calls with the same `plan_id` and identical payload, and **must fail** if the same `plan_id` carries conflicting content or if target files were manually tampered with.
  - `rollback(previous)` **must restore** the exact pre-apply state and reject stale receipts (`previous != current_head`).
- **Built-ins**:
  - `BundleExportApplier(target_dir=None)` — flock-serialized atomic writes with `.control_loop/` before/after snapshots and SHA-256 verification.
  - `FileHotReloadApplier(config_path: Path)` — subclass of `BundleExportApplier` restricted strictly to `mutable_scope == "epp_routing_only"`. Rejects any change outside `schedulingProfiles`, enforces the 1 MiB watcher limit, and atomically `rename()`s the watched file.

### 3.4 `NotificationSink`
```python
@runtime_checkable
class NotificationSink(Protocol):
    def notify_advisory(self, notice: AdvisoryNotice) -> None: ...
    def notify_switch(self, event: SwitchAuditEvent) -> None: ...
```
- **Contract**: Persist or forward daily recommendations and online switching events. `OnlineSwitcher` buffers `_unsent` events and retries delivery on the next `step()` if `notify_switch()` raises an exception, so your sink should handle duplicate `event_id`s idempotently.
- **Built-in**: `JsonlAuditNotificationSink(directory: Path)` — writes `notices.jsonl` and a SHA-256 hash-chained `audit.jsonl` (`prev_sha256` + `sha256` per line, verified on every append and readable via `read_audit_log()`).

### 3.5 `ScalerSignalSink`
```python
@runtime_checkable
class ScalerSignalSink(Protocol):
    def emit(self, signal: ScaleOutSignal) -> None: ...
```
- **Contract**: Forward quantitative scale-out signals to your cluster autoscaler or capacity planner.
- **Built-in**: `JsonlScalerSignalSink(directory: Path)` — appends JSON lines to `scale_signals.jsonl` under file lock with `fsync`.

---

## 4. Programmatic Python Functions & Classes

### 4.1 Offline Daily Control Loop

| Symbol | Module | Signature & Purpose |
|---|---|---|
| `archive_day` | `control_loop.archive` | `archive_day(source: TraceSource, archive_root, day_str: str, *, profile=None) -> Path` — builds an immutable `YYYY-MM-DD/` archive with `raw_requests.jsonl`, `replay_requests.jsonl`, optional `iterations.jsonl`/`gpu_samples.jsonl`, thermal audit, and SHA-256 `manifest.json`. |
| `load_day_archive` | `control_loop.archive` | `load_day_archive(day_dir, *, allow_dirty=False) -> tuple[dict, list[RequestSpec]]` — verifies every file's SHA-256 against `manifest.json` and rejects dirty thermal archives unless `allow_dirty=True`. |
| `advise` | `control_loop.advisor` | `advise(spec: ObjectiveSpec, topology: DeployedTopology, day_dir, *, min_gain_pct=3.0) -> dict` — replays current + scope-permitted candidates on the archived trace and returns the full advisory document (with `action`, `diff`, `apply_plan`, or `diagnosis`). |
| `write_advisory` | `control_loop.advisor` | `write_advisory(result: dict, out_dir) -> Path` — atomically writes `advisory.json` and `advisory.md`; refuses to overwrite an already `approved` or `rejected` directory. |
| `approve_advisory` | `control_loop.applier` | `approve_advisory(path, reviewer: str, *, note="", adapter: ApplyAdapter \| None = None, target_dir=None) -> dict` — validates `pending_approval`, executes `adapter.apply()`, embeds `receipt`, and transitions status to `approved`. |
| `reject_advisory` | `control_loop.applier` | `reject_advisory(path, reviewer: str, reason: str) -> dict` — records reviewer and mandatory reason, transitions status to `rejected`. |
| `backtest` | `control_loop.backtest` | `backtest(spec, topology, day_dirs, *, anchors=None, regimes=None, min_gain_pct=3.0, recalibration_error_pct=15.0) -> dict` — rolling day-`t` → day-`t+1` validation with optional real-GPU anchor drift checks. |

### 4.2 Online Fast Control Loop & Hash-Chained Audit

| Symbol | Module | Signature & Purpose |
|---|---|---|
| `extract_windows` | `control_loop.regime` | `extract_windows(records: list[RawRequestRecord], *, window_s: float, step_s: float, long_threshold_tokens: int = 2048) -> list[WindowStats]` — slices event-time sliding windows. |
| `RegimeDetector` | `control_loop.regime` | `RegimeDetector(thresholds=RegimeThresholds()).classify(stats: WindowStats, current_regime="light") -> tuple[str, str]` — classifies traffic with hysteresis (`mixed_overload` > `agent_prefix` > `long_prefill` > `light`). |
| `OnlineSwitcher` | `control_loop.switcher` | `OnlineSwitcher(detector, policy, regime_plans, applier, sink, *, active_receipt, current_regime="light", plan_evidence=None)` |
| `OnlineSwitcher.step` | `control_loop.switcher` | `step(stats: WindowStats, global_stats: WindowStats | None = None) -> SwitchAuditEvent \| None` — advances confirm / switch / observe / verify / rollback state machine. Pass `stats` scoped to post-switch cohort and `global_stats` for full-window error rate monitoring (prevents pre-switch stragglers from triggering false rollbacks). |
| `read_audit_log` | `control_loop.hot_reload` | `read_audit_log(path: Path) -> list[SwitchAuditEvent]` — verifies the entire SHA-256 hash chain in `audit.jsonl` and raises `ValueError` on any tampering or truncation. |

### 4.3 Autoscaler / Planner Capacity Bridge

```python
bridge = DynamoBridge(
    sink: ScalerSignalSink,
    *,
    confirm_windows: int = 2,
    cooldown_s: float = 60.0,
    max_tolerable_shed_rate: float = 0.4,
    ttft_slo_ms: float = 1000.0,
    tbt_slo_ms: float = 180.0,
)
```
- `bridge.evaluate_capacity(stats: WindowStats, current_topology: DeployedTopology, *, protected: bool, low_priority_shed_rate: float | None, kv_usage: float | None = None, advisory: dict | None = None, max_gpu_count: int | None = None) -> ScaleOutSignal | None`
- `bridge.on_planner_allocation(event: PlannerAllocationEvent, current_topology: DeployedTopology) -> DeployedTopology`

### 4.4 Spec, Search, Simulation & Bundle Rendering SDK

| Symbol | Module | Signature & Purpose |
|---|---|---|
| `load`, `parse` | `spec` | `load(path) -> ObjectiveSpec`, `parse(data: dict) -> ObjectiveSpec` |
| `evaluate_metrics` | `spec` | `evaluate_metrics(metrics: dict, spec: ObjectiveSpec, *, apply_margin=False, allow_missing_samples=False) -> dict` |
| `load_profile`, `resolve_profile` | `cost_model.profile` | `load_profile(path) -> EnvironmentProfile`, `resolve_profile(model: str, profile=None) -> EnvironmentProfile` |
| `CostModel.load` | `cost_model.model` | `CostModel.load(path) -> CostModel` (implements `StepPredictor`) |
| `simulate` | `simulator` | `simulate(requests: list[RequestSpec], config: EngineConfig, predictor: StepPredictor) -> SimulationResult` |
| `simulate_cluster` | `simulator` | `simulate_cluster(requests, config, predictor, num_replicas: int, epp: EPPConfig, *, class_slos=None) -> ClusterResult` |
| `search` (single GPU) | `search.grid` | `search(spec, requests, *, profile=None, deployable_only=None, top_k=3) -> dict` |
| `search` (cluster / P/D) | `search.cluster_grid` | `search(spec, requests, *, profile=None, num_replicas=None, deployable_only=None, top_k=3) -> dict` |
| `search` (TP/DP/EP) | `search.parallel_grid` | `search(spec, requests, gpu_count, profiles, *, interconnect=None, topologies=None, deployable_only=None, top_k=3) -> dict` |
| `render_epp_config` | `apply.epp_config` | `render_epp_config(recommendation, *, discovery_mode="file", endpoints_path="/etc/epp/endpoints.yaml", include_custom_plugins=True, include_priority_bands=False, fault_replica=None, pin_fault=False, protect_up_to=None) -> str` |
| `render_endpoints_yaml` | `apply.epp_config` | `render_endpoints_yaml(replicas, *, host="127.0.0.1", namespace="default", kv_events=False, prefill_replicas=None, label_replicas=False) -> str` |
| `render_cluster_bundle` | `apply.epp_config` | `render_cluster_bundle(recommendation, out_dir, *, discovery_mode="file", label_replicas=False, **epp_options) -> None` |
| `thermal_gate` | `apply.thermal` | `thermal_gate(path, *, max_temp_c=85, min_sm_mhz=2100, max_low_clock_samples=3, nominal_sm_mhz=None, max_power_cap_low_ratio=0.03, allow_idle=False) -> dict` |

---

## 5. Gateway HTTP Wire Contract & Go EPP Plugin Interfaces

### HTTP Wire Contract (Client ↔ Envoy ↔ `epp-objective`)

| Header / Status | Direction | Meaning |
|---|---|---|
| `x-request-class: chat \| agent \| batch` | Client → Gateway | Explicit traffic class (case-insensitive, trimmed). Header name is configurable via `objective-classifier.parameters.classHeader`. If absent or unknown, `objective-classifier` infers the class from prompt byte length using `tokenThresholds`. |
| `x-gateway-destination-endpoint` | Envoy internal | Stripped on ingress by Envoy's `header_mutation` filter, then set by `epp-objective` via `ext_proc` for `original_destination_cluster` routing. Clients must **not** rely on setting it. |
| HTTP `429 Too Many Requests` + `x-llm-d-request-dropped-reason: rejected-saturated` | Gateway → Client | Returned by `objective-slo-admitter` when a request matches a `ShedRule` (`class` matches, `priority <= maxPriority`, and KV usage / waiting queue / concurrency saturation exceeds threshold). Clients should apply jittered backoff or reroute batch jobs. |

### Go Plugin Extension Points (`epp_plugins/pkg/plugins/`)

`epp-objective` extends upstream `github.com/llm-d/llm-d-router` without forking upstream packages:

- **Registration** (`epp_plugins/pkg/plugins/register.go`):
  ```go
  plugins.RegisterAll()
  // Registers:
  // 1. "objective-classifier" (fwkrh.RequestHeaderProcessor + fwkplugin.ProducerPlugin)
  // 2. "objective-slo-admitter" (fwkrh.Admitter + fwkplugin.ConsumerPlugin)
  ```
- **Shared Request Attribute Key** (`epp_plugins/pkg/plugins/common/keys.go`):
  - `common.RequestClassKey` (`"objective-request-class"`, string) — written by `objective-classifier`, consumed by `objective-slo-admitter` (and available to any custom Go plugin you register alongside them).
  - `fwkrh.PriorityKey` (int) — written by `objective-classifier` from `classPriorities[class]`, consumed by upstream `flowControl.priorityBands` and vLLM priority propagation (`propagatePriority: true`).

---

## 6. Runnable Developer Examples

Every Python snippet below can be run directly from the repository root (`python3 ...`) with zero GPUs.

### Example 1: Custom SPI Adapters + Daily Closed Loop

Implements custom `TopologyProvider`, `BaseTraceSource`, `NotificationSink`, and uses `BundleExportApplier` to run `archive_day → advise → write_advisory → approve_advisory`:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from control_loop.advisor import advise, write_advisory
from control_loop.applier import BundleExportApplier, approve_advisory
from control_loop.archive import archive_day
from control_loop.interfaces import (
    AdvisoryNotice,
    BaseTraceSource,
    EngineParams,
    RawRequestRecord,
    RequestMetadata,
    SwitchAuditEvent,
)
from control_loop.topology import DeployedTopology
from observer.schema import objects
from spec import load


class MyPlatformTopologyProvider:
    """Example TopologyProvider backed by your own CMDB / K8s API."""

    def snapshot(self) -> DeployedTopology:
        return DeployedTopology(
            topology_id="prod-qwen3-32b-4gpu",
            mutable_scope="epp_routing_only",  # Safe phase-1 scope
            profile_path="cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json",
            deployment_mode="cluster_aggregated",
            gpu_count=4,
            replicas=4,
            current_engine=EngineParams(
                max_num_batched_tokens=2048,
                max_num_seqs=16,
                policy="fcfs",
                kv_cache_dtype="auto",
            ),
            current_epp={"w_prefix": 0.0, "w_queue": 3.0, "w_kv": 2.0, "w_running": 1.0, "max_concurrency": 16},
        )


class MyClickHouseTraceSource(BaseTraceSource):
    """Example TraceSource returning gateway logs + 429 metadata backfill."""

    def read_requests(self) -> list[RawRequestRecord]:
        trace_rows = list(objects(Path("spec/examples/cluster_agent_prefix.jsonl")))
        return [
            RawRequestRecord(
                req_id=r["req_id"],
                arrival_s=r["arrival_s"],
                input_tokens=r["input_tokens"],
                output_tokens=r["output_tokens"],
                first_token_s=r["arrival_s"] + 0.1,
                end_s=r["arrival_s"] + 0.5,
                http_status=200,
                req_class=r.get("req_class", "agent"),
                block_hashes=tuple(r.get("block_hashes", ())),
            )
            for r in trace_rows
        ] + [
            # Example shed (429) request missing token counts in gateway log
            RawRequestRecord(
                req_id="req-shed-1",
                arrival_s=trace_rows[-1]["arrival_s"] + 0.5,
                http_status=429,
                req_class="batch",
            )
        ]

    def read_request_metadata(self) -> dict[str, RequestMetadata]:
        return {"req-shed-1": RequestMetadata(req_id="req-shed-1", input_tokens=1024, output_tokens=64, req_class="batch")}


class MyWebhookSink:
    """Example NotificationSink (replace print with Slack/PagerDuty POST)."""

    def notify_advisory(self, notice: AdvisoryNotice) -> None:
        print(f"[WEBHOOK advisory] {notice.date} {notice.topology_id} action={notice.action} -> {notice.summary}")

    def notify_switch(self, event: SwitchAuditEvent) -> None:
        print(f"[WEBHOOK switch] {event.event_type}: {event.from_state} -> {event.to_state}")


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    topology = MyPlatformTopologyProvider().snapshot()
    spec = load("spec/examples/cluster_agent_prefix.json")

    # 1. Archive day (verifies SHA-256, backfills 429 metadata)
    day_dir = archive_day(MyClickHouseTraceSource(), root / "archive", "2026-12-08")

    # 2. Advise within authorized mutable_scope
    result = advise(spec, topology, day_dir, min_gain_pct=1.0)
    advisory_json = write_advisory(result, root / "advisories/2026-12-08")

    # 3. Notify ops team
    sink = MyWebhookSink()
    sink.notify_advisory(
        AdvisoryNotice(
            advisory_id="2026-12-08-prod",
            date=result["date"],
            topology_id=result["topology_id"],
            action=result["action"],
            risk_tier=result["risk_tier"],
            summary=result["summary"],
            markdown_path=str(advisory_json.with_suffix(".md")),
            json_path=str(advisory_json),
        )
    )

    # 4. If recommend_change, approve & export versioned bundle
    if result["action"] == "recommend_change":
        approved = approve_advisory(
            advisory_json,
            reviewer="oncall-sre",
            note="Verified in staging",
            adapter=BundleExportApplier(root / "deployed"),
        )
        print("Applied revision:", approved["receipt"]["revision_id"])
```

### Example 2: Online Regime Detection, Hot-Reload Switching & Audit Verification

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from control_loop.hot_reload import FileHotReloadApplier, JsonlAuditNotificationSink, read_audit_log
from control_loop.interfaces import ApplyPlan, RawRequestRecord
from control_loop.regime import RegimeDetector, RegimeThresholds, extract_windows
from control_loop.switcher import OnlineSwitcher, SwitcherPolicy

catalog = json.loads(Path("examples/fixtures/stage8b/catalog.json").read_text())
regime_plans = {k: ApplyPlan.from_dict(v) for k, v in catalog["regime_plans"].items()}

# Build synthetic prefix-heavy agent traffic across 3 windows of 32 s
records = [
    RawRequestRecord(
        req_id=f"a-{i}",
        arrival_s=i * 0.5,
        input_tokens=1024,
        output_tokens=64,
        first_token_s=i * 0.5 + 0.12,
        end_s=i * 0.5 + 0.70,
        http_status=200,
        req_class="agent",
        block_hashes=(f"sys-block-0", f"sys-block-1", f"sys-block-2", f"turn-{i % 2}"),
    )
    for i in range(192)
]

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    active_epp = root / "epp_config.yaml"
    active_epp.write_text(regime_plans["light"].rendered_epp_yaml, encoding="utf-8")

    applier = FileHotReloadApplier(active_epp)
    initial_receipt = applier.apply(regime_plans["light"])
    sink = JsonlAuditNotificationSink(root / "audit")

    switcher = OnlineSwitcher(
        detector=RegimeDetector(RegimeThresholds.from_dict(catalog["thresholds"])),
        policy=SwitcherPolicy.from_dict(catalog["policy"]),
        regime_plans=regime_plans,
        applier=applier,
        sink=sink,
        active_receipt=initial_receipt,
        current_regime="light",
    )

    for win in extract_windows(records, window_s=32.0, step_s=32.0):
        event = switcher.step(win)
        if event:
            print(event.event_type, event.from_state, "->", event.to_state, "|", event.reason)

    # Verify cryptographic SHA-256 hash chain of audit.jsonl
    verified_events = read_audit_log(root / "audit/audit.jsonl")
    print(f"Verified {len(verified_events)} hash-chained audit events; active regime={switcher.current_regime}")
```

### Example 3: Connecting `DynamoBridge` to an External Autoscaler

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from control_loop.dynamo_bridge import DynamoBridge, JsonlScalerSignalSink, PlannerAllocationEvent
from control_loop.regime import WindowStats
from control_loop.topology import DeployedTopology

topology = DeployedTopology.from_dict(
    json.loads(Path("examples/fixtures/stage8b/cluster_topology.json").read_text())
)

with TemporaryDirectory() as tmp:
    sink = JsonlScalerSignalSink(Path(tmp))
    bridge = DynamoBridge(sink, confirm_windows=2, cooldown_s=60.0, ttft_slo_ms=1000.0, tbt_slo_ms=180.0)

    for idx in range(2):
        win = WindowStats(
            window_start_s=idx * 32.0,
            window_end_s=(idx + 1) * 32.0,
            request_count=240,
            arrival_rps=7.5,
            input_tokens_p50=1024.0,
            input_tokens_p95=4096.0,
            output_tokens_p50=128.0,
            long_ratio=0.3,
            prefix_reuse_rate=0.2,
            class_shares={"chat": 0.5, "batch": 0.5},
            observed_ttft_p99_ms=1550.0,  # Exceeds 1000 ms TTFT SLO
            observed_tbt_p99_ms=90.0,
            error_rate=0.0,
            shed_rate=0.25,
            peak_inflight=32,
        )
        sig = bridge.evaluate_capacity(
            win, topology, protected=True, low_priority_shed_rate=0.60, kv_usage=0.82, max_gpu_count=8
        )
        if sig:
            print(f"ScaleOutSignal: bottleneck={sig.bottleneck}, +{sig.suggested_delta_gpus} GPUs ({sig.reason})")

    # After external Planner provisions 2 additional GPUs (6 GPUs total, 2P4D):
    alloc = PlannerAllocationEvent(
        event_id="planner-alloc-001",
        timestamp="2026-12-08T12:05:00+00:00",
        topology_id=topology.topology_id,
        gpu_count=6,
        deployment_mode="cluster_disaggregated",
        prefill_replicas=2,
        decode_replicas=4,
        reason="Scaled out from 4xAgg to 2P4D after sustained prefill deficit",
    )
    updated_topology = bridge.on_planner_allocation(alloc, topology)
    print(f"Updated topology: mode={updated_topology.deployment_mode}, {updated_topology.prefill_replicas}P{updated_topology.decode_replicas}D")
```

### Example 4: Programmatic Search & EPP Bundle Rendering

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from apply.epp_config import render_cluster_bundle
from observer.schema import objects
from search.cluster_grid import search as cluster_search
from simulator import RequestSpec
from spec import load

spec = load("spec/examples/cluster_mixed_slo.json")
trace_path = Path("spec/examples") / spec.workload["trace"]
requests = [RequestSpec(**row) for row in objects(trace_path)]

result = cluster_search(
    spec,
    requests,
    profile="cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json",
    num_replicas=4,
)

rec = result["recommended"]
print("Recommended engine:", rec["params"], "| scorer:", rec["scorer_profile"], "| shed:", rec["shed_profile"])

with TemporaryDirectory() as tmp:
    render_cluster_bundle(result, tmp, include_priority_bands=True)
    print("Rendered files:", sorted(p.name for p in Path(tmp).iterdir()))
```

### Example 5: Calling the Gateway with Traffic Classes & Handling 429 Shedding

```python
import time
import urllib.error
import urllib.request
import json

GATEWAY_URL = "http://127.0.0.1:8080/v1/chat/completions"

def call_llm(prompt: str, req_class: str = "chat", retries: int = 3) -> dict:
    payload = json.dumps({
        "model": "qwen3-32b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
    }).encode("utf-8")

    for attempt in range(retries):
        req = urllib.request.Request(
            GATEWAY_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-request-class": req_class,  # "chat" | "agent" | "batch"
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and exc.headers.get("x-llm-d-request-dropped-reason") == "rejected-saturated":
                # Pool saturated for this class; back off before retrying
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise
    raise RuntimeError("Request shed by objective-slo-admitter after retries")
```
