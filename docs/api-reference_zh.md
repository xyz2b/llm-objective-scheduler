# 开放接口、数据结构与二次开发文档

[English](api-reference.md) | **中文文档**

本文档面向希望将 **LLM Objective Scheduler** 集成到自有推理平台、编写自定义 SPI 适配器、在 Python 流水线中调用仿真/搜索 SDK，或扩展 Go `epp-objective` 网关插件的开发者。

> 如需查阅各类 JSON/YAML 配置文件及其每个配置项的详细说明，请看 [配置文件与配置项参考手册](configuration-reference_zh.md)。
> 如需查阅新环境冷启动与老环境渐进接入运维步骤，请看 [生产环境部署与运维指南](production-deployment_zh.md)。

---

## 目录

1. [开放接口架构总览](#1-开放接口架构总览)
2. [核心数据结构定义](#2-核心数据结构定义)
   - [2.1 `ValueObject` 序列化与校验契约](#21-valueobject-序列化与校验契约)
   - [2.2 控制面与 SPI 数据结构（`control_loop.interfaces`）](#22-控制面与-spi-数据结构control_loopinterfaces)
   - [2.3 拓扑数据结构（`control_loop.topology`）](#23-拓扑数据结构control_looptopology)
   - [2.4 在线态识别、热切与扩容桥接数据结构](#24-在线态识别热切与扩容桥接数据结构)
   - [2.5 仿真器与目标声明数据结构](#25-仿真器与目标声明数据结构)
3. [五大企业级 SPI 协议（`control_loop.interfaces`）](#3-五大企业级-spi-协议control_loopinterfaces)
   - [3.1 `TopologyProvider`](#31-topologyprovider)
   - [3.2 `TraceSource` 与 `BaseTraceSource`](#32-tracesource-与-basetracesource)
   - [3.3 `ApplyAdapter`](#33-applyadapter)
   - [3.4 `NotificationSink`](#34-notificationsink)
   - [3.5 `ScalerSignalSink`](#35-scalersignalsink)
4. [Python 编程接口（SDK）总览](#4-python-编程接口sdk总览)
   - [4.1 离线每日闭环接口](#41-离线每日闭环接口)
   - [4.2 在线快速热切与哈希链审计接口](#42-在线快速热切与哈希链审计接口)
   - [4.3 外部扩缩容 / Planner 桥接接口](#43-外部扩缩容--planner-桥接接口)
   - [4.4 目标解析、搜索、仿真与部署包渲染 SDK](#44-目标解析搜索仿真与部署包渲染-sdk)
5. [网关 HTTP 协议约定与 Go EPP 插件扩展点](#5-网关-http-协议约定与-go-epp-插件扩展点)
6. [可直接运行的开发示例](#6-可直接运行的开发示例)
   - [示例 1：自定义 SPI 适配器 + 跑通每日离线闭环](#示例-1自定义-spi-适配器--跑通每日离线闭环)
   - [示例 2：在线负载态检测、EPP 权重热切与哈希链验真](#示例-2在线负载态检测epp-权重热切与哈希链验真)
   - [示例 3：将 `DynamoBridge` 对接到外部扩缩容 Planner](#示例-3将-dynamobridge-对接到外部扩缩容-planner)
   - [示例 4：代码调用集群搜索并导出 EPP 部署包](#示例-4代码调用集群搜索并导出-epp-部署包)
   - [示例 5：业务客户端带分级 Header 请求网关并处理 429 抛弃](#示例-5业务客户端带分级-header-请求网关并处理-429-抛弃)

---

## 1. 开放接口架构总览

本项目将所有与外部基础设施耦合的 I/O 全部隔离在 [`control_loop/interfaces.py`](../control_loop/interfaces.py) 的 5 个 Python `typing.Protocol` 契约之后。你可以先使用内置的本地文件实现跑通闭环，再按需逐个替换为企业内部系统：

| SPI 协议 | 职责 | 内置参考实现 | 典型生产替换目标 |
|---|---|---|---|
| `TopologyProvider` | 读取现役拓扑、硬件档案与 `mutable_scope` 放权边界 | `StaticTopologyProvider`, `FileBundleTopologyProvider` | Kubernetes CRD / ArgoCD / CMDB 查询客户端 |
| `TraceSource` | 读取每日请求日志、元数据补齐、迭代记录、GPU 温频采样 | `LocalFileTraceSource` | ClickHouse / OpenTelemetry / Prometheus 查询客户端 |
| `ApplyAdapter` | 执行已审批的 `ApplyPlan`，并按 `ApplyReceipt` 精确回滚 | `BundleExportApplier`, `FileHotReloadApplier` | GitOps PR 提交器 / Kubernetes ConfigMap 热更新器 |
| `NotificationSink` | 投递每日调优建议（`AdvisoryNotice`）与在线热切审计（`SwitchAuditEvent`） | `JsonlAuditNotificationSink` | 飞书 / 钉钉 / Slack / PagerDuty / SIEM Webhook |
| `ScalerSignalSink` | 物理容量不足时发送定量扩容信号（`ScaleOutSignal`） | `JsonlScalerSignalSink` | NVIDIA Dynamo Planner / KEDA / 集群扩容控制器 |

---

## 2. 核心数据结构定义

### 2.1 `ValueObject` 序列化与校验契约

`control_loop` 中所有核心数据对象均继承自 `control_loop.interfaces.ValueObject`（全部为不可变 `@dataclass(frozen=True)`）：

- **构造与反序列化统一强校验**：`__post_init__` 严格检查字段类型（`int` 拒绝 `bool`，`float` 拒绝 `NaN`/`Inf`，除 `req_class` 外字符串不得为空白，`timestamp`/`created_at`/`applied_at` 须为合法 ISO-8601 时间，`mutable_scope` 须在四档权限枚举内）。
- **JSON 往返方法**：
  - `obj.to_dict() -> dict`：导出为可直接 `json.dumps` 的字典。
  - `Cls.from_dict(data: dict) -> Cls`：递归还原嵌套 `ValueObject` 与元组，并执行完全一致的合法性校验。
- **单位约定**：`control_loop` 中所有时间与时长均以**秒（s）**为单位，仅显式带 `_ms` 后缀的延迟字段使用毫秒，带 `_gb_s` 后缀的带宽使用十进制 GB/s。

---

### 2.2 控制面与 SPI 数据结构（`control_loop.interfaces`）

#### `EngineParams`
现役或拟下发的 vLLM 引擎调度参数。

| 字段 | 类型 | 默认值 | 校验约束与说明 |
|---|---|---|---|
| `max_num_batched_tokens` | `int` | *必填* | 须 `>= max_num_seqs` |
| `max_num_seqs` | `int` | *必填* | 须 `>= 1` |
| `policy` | `str` | `"fcfs"` | 仅允许 `"fcfs"` 或 `"priority"` |
| `kv_cache_dtype` | `str` | `"auto"` | 非空字符串（如 `"auto"`、`"fp8"`） |

#### `RawRequestRecord`
单条网关请求观测记录。失败或被限流抛弃（`429`）的记录允许缺失 token 统计与首 token 时间。

| 字段 | 类型 | 默认值 | 校验约束与说明 |
|---|---|---|---|
| `req_id` | `str` | *必填* | 非空且当日唯一的请求 ID |
| `arrival_s` | `float` | *必填* | `>= 0`，请求到达时间戳（秒） |
| `input_tokens` | `int \| None` | `None` | 非空时须 `>= 1`；成功请求若缺失且未由 `RequestMetadata` 补齐则归档报错 |
| `output_tokens` | `int \| None` | `None` | 非空时须 `>= 1` |
| `first_token_s` | `float \| None` | `None` | 非空时须 `>= arrival_s`，首 token 返回时间（秒） |
| `end_s` | `float \| None` | `None` | 非空时须 `>= first_token_s`（或 `arrival_s`），请求结束时间（秒） |
| `http_status` | `int \| None` | `None` | `100 <= status <= 599`；`429` 计入抛弃（shed） |
| `req_class` | `str` | `""` | 业务分级（如 `"chat"` / `"agent"` / `"batch"`），允许空串 |
| `error` | `str \| None` | `None` | 错误描述，非空即判定为失败 |
| `prefix_tokens` | `int` | `0` | `0 <= prefix_tokens <= input_tokens` |
| `block_hashes` | `tuple[str, ...]` | `()` | 链式前缀块哈希元组，不允许空字符串 |
| `tenant_id` | `str` | `"default"` | 租户 ID |
| `priority` | `int` | `0` | 整数优先级（越大越优先） |
| `slo_ttft_ms` | `float \| None` | `None` | 非空时须 `> 0` |
| `slo_e2e_ms` | `float \| None` | `None` | 非空时须 `> 0` |

#### `RequestMetadata`
按 `req_id` 索引的原始需求画像，用于回填 `429` 被拒请求的 token 长度与前缀哈希，消除幸存者偏差。

| 字段 | 类型 | 默认值 | 校验约束 |
|---|---|---|---|
| `req_id` | `str` | *必填* | 与 `RawRequestRecord.req_id` 对应 |
| `input_tokens` | `int` | *必填* | `>= 1` |
| `output_tokens` | `int` | *必填* | `>= 1` |
| `req_class` | `str` | `""` | 可选类别补齐 |
| `prefix_tokens` | `int` | `0` | `0 <= prefix_tokens <= input_tokens` |
| `block_hashes` | `tuple[str, ...]` | `()` | 不含空字符串 |

#### `GpuSample`
单张 GPU 在单个采样时刻的温频数据，供每日温频门禁使用。

| 字段 | 类型 | 默认值 | 校验约束与说明 |
|---|---|---|---|
| `timestamp_s` | `float` | *必填* | `>= 0`（Unix 秒或相对秒） |
| `gpu_index` | `int` | *必填* | `>= 0` |
| `temp_c` | `float` | *必填* | `>= 0`（温度 °C） |
| `sm_mhz` | `float` | *必填* | `>= 0`（SM 实时频率 MHz） |
| `util_pct` | `float` | *必填* | `0 <= util_pct <= 100` |
| `throttle_mask` | `int \| None` | `None` | 可选 `nvidia-smi` `clocks_throttle_reasons.active` 位掩码（`0x04`=功耗墙 `sw_power_cap`；`0xc8`=硬件降频位）。为 `None` 时 `to_dict()` 自动省略。 |

#### `ApplyPlan`
待审批或待热重载的具体变更包。**构造时即强制校验 `mutable_scope` 权限边界，越权变更无法生成对象。**

| 字段 | 类型 | 默认值 | 校验约束与说明 |
|---|---|---|---|
| `plan_id` | `str` | *必填* | 确定性指纹或唯一计划 ID |
| `topology_id` | `str` | *必填* | 目标部署 ID |
| `mutable_scope` | `str` | *必填* | `"epp_routing_only"` / `"epp_full"` / `"engine_and_epp"` / `"full_topology"` |
| `risk_tier` | `str` | *必填* | `"routing_hot_reload"` / `"gateway_admission"` / `"engine_restart"` / `"topology_change"` |
| `created_at` | `str` | *必填* | ISO-8601 时间戳（如 `"2026-12-08T00:00:00+00:00"`） |
| `target_engine` | `EngineParams \| None` | `None` | `epp_routing_only` / `epp_full` 下**禁止非空** |
| `rendered_epp_yaml` | `str \| None` | `None` | 渲染好的 `EndpointPickerConfig` YAML（与 `launch_plan` 至少提供一项） |
| `rendered_endpoints_yaml` | `str \| None` | `None` | **仅限** `mutable_scope == "full_topology"` |
| `launch_plan` | `dict \| None` | `None` | 渲染好的 vLLM 启动计划；网关级权限下**禁止非空** |
| `diff` | `dict` | `{}` | 逐字段变更 `{字段路径: {"before": ..., "after": ...}}`，键名受 `mutable_scope` 严格白名单限制 |

各 `mutable_scope` 允许出现在 `diff` 中的字段白名单：
- `epp_routing_only`：`current_epp.{w_prefix, w_queue, w_kv, w_running, match_length_weight}`
- `epp_full`：以上全部 + `current_epp.{max_concurrency, shed_enabled, shed_rules}`
- `engine_and_epp`：以上全部 + `current_engine.*` + `current_epp.propagate_priority`
- `full_topology`：全部允许（含 `deployment_mode`、`prefill_replicas`、`decode_replicas`、`tp`、`dp`、`ep`）

#### `ApplyReceipt`
`ApplyAdapter.apply()` 与 `rollback()` 返回的可校验版本回执。

| 字段 | 类型 | 默认值 | 校验约束与说明 |
|---|---|---|---|
| `revision_id` | `str` | *必填* | 本次发布的唯一版本号 |
| `plan_id` | `str` | *必填* | 关联的 `ApplyPlan.plan_id` |
| `mutable_scope` | `str` | *必填* | 权限档位 |
| `target_dir` | `str` | *必填* | 目标导出目录或部署目标路径 |
| `files_sha256` | `dict[str, str]` | *必填* | `{文件名: 64位小写十六进制SHA-256}` |
| `applied_at` | `str` | *必填* | ISO-8601 时间戳 |
| `rollback_from` | `str \| None` | `None` | 若本次为回滚操作，记录被回滚的 `revision_id` |

#### `AdvisoryNotice`
投递给 `NotificationSink.notify_advisory()` 的每日建议摘要。

| 字段 | 类型 | 说明 |
|---|---|---|
| `advisory_id` | `str` | 建议通知唯一 ID |
| `date` | `str` | ISO 日期 `YYYY-MM-DD` |
| `topology_id` | `str` | 目标拓扑 ID |
| `action` | `str` | `"observing_only"` / `"skip_dirty_data"` / `"infeasible_in_scope"` / `"keep_current"` / `"recommend_change"` |
| `risk_tier` | `str` | 风险级别或 `"none"` |
| `summary` | `str` | 人类可读的结论摘要 |
| `markdown_path` | `str` | 对应的 `advisory.md` 路径 |
| `json_path` | `str` | 对应的 `advisory.json` 路径 |

#### `SwitchAuditEvent`
`OnlineSwitcher` 投递给 `NotificationSink.notify_switch()` 的实时切换审计事件。

| 字段 | 类型 | 说明 |
|---|---|---|
| `event_id` | `str` | 格式为 `"{topology_id}/{window_end_s}/{event_type}"` |
| `timestamp` | `str` | 由 `window_end_s` 转换的 UTC ISO-8601 时间 |
| `topology_id` | `str` | 目标拓扑 ID |
| `event_type` | `str` | `"switch"` / `"verified"` / `"rollback"` / `"regime_change"` / `"blocked_blacklist"` / `"blocked_cooldown"` |
| `from_state` / `to_state` | `str` | 切换前后的负载态（`light` / `agent_prefix` / `long_prefill` / `mixed_overload`） |
| `from_revision` / `to_revision` | `str` | 切换前后的现役 `revision_id` |
| `reason` | `str` | 触发原因、黑名单到期时间或冷却剩余时间 |
| `window_metrics` | `dict[str, float]` | 当前窗口数值指标及各类别占比 `share_<class>` |

#### `ScaleOutSignal`
`DynamoBridge` 投递给 `ScalerSignalSink.emit()` 的定量扩容信号。

| 字段 | 类型 | 校验约束与说明 |
|---|---|---|
| `topology_id` | `str` | 目标拓扑 ID |
| `bottleneck` | `str` | 瓶颈归因：`"prefill"` / `"decode"` / `"kv"` / `"concurrency"` |
| `deficit_pct` | `float` | `>= 0`，线性估算的容量缺口百分比 |
| `current_gpu_count` | `int` | `>= 1`，当前 GPU 总数 |
| `suggested_delta_gpus` | `int` | `>= 1`，建议新增 GPU 数（自动受 `max_gpu_count` 上限约束） |
| `reason` | `str` | 触发扩容的 SLO 超标或离线诊断依据 |
| `timestamp` | `str` | UTC ISO-8601 时间 |

---

### 2.3 拓扑数据结构（`control_loop.topology`）

- **`ReplicaGroup`**：`(group_id, profile_path, gpu_count, interconnect, max_tp_domain, role, replicas, tp, dp, ep, current_engine)`，其中 `role` 须为 `"aggregated"` / `"prefill"` / `"decode"`，且 `gpu_count == replicas * tp * dp`。
- **`GroupLink`**：`(from_group, to_group, transport, pd_supported, ctrl_ms, bw_gb_s)`，其中 `transport` 为 `"nvlink"` / `"rdma"` / `"tcp"`，`from_group != to_group`，`ctrl_ms >= 0`，`bw_gb_s > 0`。
- **`DeployedTopology`**：支持**平铺声明**与**分组声明（`groups` + `links`）**两种互斥形态；完整字段见 [配置文件参考手册 §3](configuration-reference_zh.md#3-现役拓扑配置-jsoncluster_topologyjson)。
  - 常用方法：`effective_groups() -> tuple[ReplicaGroup, ...]`、`is_heterogeneous -> bool`、`flat() -> DeployedTopology`。

---

### 2.4 在线态识别、热切与扩容桥接数据结构

#### `WindowStats`（`control_loop.regime`）
滑动窗口的流量到达画像与延迟/错误观测：

| 字段 | 类型 | 说明 |
|---|---|---|
| `window_start_s`, `window_end_s` | `float` | 左闭右开窗口 `[start, end)`（秒，`end > start`） |
| `request_count` | `int` | 窗口内到达请求数 |
| `arrival_rps` | `float` | 到达速率（req/s） |
| `input_tokens_p50`, `input_tokens_p95`, `output_tokens_p50` | `float \| None` | 输入/输出 token 长度分位数 |
| `long_ratio` | `float` | `input_tokens >= long_threshold_tokens` 占比 `[0, 1]` |
| `prefix_reuse_rate` | `float \| None` | 前缀块复用率 `1 - unique(hashes) / total(hashes)` |
| `class_shares` | `dict[str, float]` | 各业务类别到达占比 |
| `observed_ttft_p99_ms` | `float \| None` | 窗口内首 token 事件的 TTFT P99（ms） |
| `observed_tbt_p99_ms` | `float \| None` | 窗口内完成请求的 TBT P99（ms） |
| `error_rate` | `float` | 非 429 失败占比 `[0, 1]` |
| `shed_rate` | `float` | 429 抛弃占比 `[0, 1]` |
| `peak_inflight` | `int \| None` | 窗口内峰值在途并发数 |

#### `RegimeThresholds` 与 `SwitcherPolicy`
每个字段的含义、默认值和迟滞规则见 [配置文件参考手册 §7](configuration-reference_zh.md#7-在线热切目录-jsoncatalogjson)。

#### `PlannerAllocationEvent`（`control_loop.dynamo_bridge`）
外部扩缩容 Planner 完成资源扩缩或 P/D 重配后回调给 `DynamoBridge.on_planner_allocation()` 的事件对象：

| 字段 | 类型 | 校验约束 |
|---|---|---|
| `event_id` | `str` | 唯一事件 ID（完全相同的重复事件幂等忽略；同 ID 异内容将被拒绝） |
| `timestamp` | `str` | **必须带时区**的 ISO-8601 时间，且须严格单调递增 |
| `topology_id` | `str` | 须与当前拓扑一致 |
| `gpu_count` | `int` | `>= 1` |
| `deployment_mode` | `str` | `"cluster_aggregated"` 或 `"cluster_disaggregated"` |
| `prefill_replicas` / `decode_replicas` | `int \| None` | 聚合模式须为 `None`；P/D 模式均须 `>= 1` 且之和等于 `gpu_count` |
| `reason` | `str` | 分配原因说明 |

---

### 2.5 仿真器与目标声明数据结构

- **`RequestSpec`**（`simulator.types`）：`(req_id, arrival_s, input_tokens, output_tokens, block_hashes=(), prefix_tokens=0, tenant_id="default", slo_ttft_ms=None, slo_e2e_ms=None, req_class="", priority=0)`
- **`EngineConfig`**（`simulator.types`）：`(max_num_batched_tokens, max_num_seqs, kv_blocks, block_size=64, enable_prefix_caching=False, decode_capture_limit=512, prefill_capture_limit=512, policy="fcfs", policy_params={}, architecture="dense", hybrid_align_tokens=576, measurement_duration_s=0.0, async_scheduling=False)`
- **`ShedRule`**（`simulator.cluster`）：`(req_class, max_priority, kv_usage_threshold=None, waiting_queue_threshold=None, concurrency_saturation_threshold=None)`
- **`EPPConfig`**（`simulator.cluster`）：集群网关仿真配置，完整字段见 [配置文件参考手册 §3.3](configuration-reference_zh.md#33-current_epp-配置项eppconfig--shedrule)。
- **`ObjectiveSpec` / `Primary` / `Constraint`**（`spec.parser`）：目标声明解析结果；配合 `evaluate_metrics(metrics, spec, *, apply_margin=False, allow_missing_samples=False)` 使用，返回 `{"primary_value", "score", "feasible", "constraints"}`。

---

## 3. 五大企业级 SPI 协议（`control_loop.interfaces`）

所有 5 个协议都带有 `@runtime_checkable` 装饰器，支持运行时 `isinstance()` 检查。

### 3.1 `TopologyProvider`
```python
@runtime_checkable
class TopologyProvider(Protocol):
    def snapshot(self) -> DeployedTopology: ...
```
- **实现约定**：返回当前线上真实运行的 `DeployedTopology` 快照（含副本数、引擎参数、EPP 权重与 `mutable_scope` 放权范围）。
- **内置实现**：
  - `StaticTopologyProvider(source, **overrides)`：支持传入 `DeployedTopology`、拓扑 JSON 路径/字典或 `recommendation.json`。
  - `FileBundleTopologyProvider(bundle_dir, *, mutable_scope="engine_and_epp", **overrides)`：自动解析目录中的 `vllm_launch_plan.json`、`endpoints.yaml`、`epp_config.yaml`，并交叉校验端口、角色与参数漂移。

### 3.2 `TraceSource` 与 `BaseTraceSource`
```python
@runtime_checkable
class TraceSource(Protocol):
    def read_requests(self) -> list[RawRequestRecord]: ...
    def read_request_metadata(self) -> dict[str, RequestMetadata] | None: ...
    def read_iterations(self) -> list[dict] | None: ...
    def read_gpu_samples(self) -> list[GpuSample] | None: ...
```
- **实现约定**：建议继承 `BaseTraceSource`，只需实现 `read_requests()` 即可接入（其余三个可选方法默认返回 `None`）。
  - 实现 `read_request_metadata()` 后，`archive_day()` 会自动为 `429` 被拒请求回填 token 长度与前缀哈希，避免幸存者偏差。
  - 实现 `read_gpu_samples()` 后，归档会自动执行温频门禁，遇到过热或硬件降频时标记 `dirty=True` 并自动跳过错误调优。
- **内置实现**：`LocalFileTraceSource(requests, *, metadata=None, iterations_path=None, gpu_csv=None)`。

### 3.3 `ApplyAdapter`
```python
@runtime_checkable
class ApplyAdapter(Protocol):
    def apply(self, plan: ApplyPlan, *, target_dir: Path | None = None) -> ApplyReceipt: ...
    def rollback(self, previous: ApplyReceipt) -> ApplyReceipt: ...
```
- **实现约定**：
  - `apply()` 须对同一 `plan_id` + 相同内容保持**幂等**；若同 `plan_id` 内容冲突或现役文件被手工篡改，必须抛出异常拒绝覆盖。
  - `rollback(previous)` 须恢复到本次变更前的完整快照，并拒绝过期的非 `HEAD` 回执。
- **内置实现**：
  - `BundleExportApplier(target_dir=None)`：基于 `flock` 文件锁与原子 `rename`，在 `.control_loop/` 下保存变更前后快照与 SHA-256 校验链。
  - `FileHotReloadApplier(config_path: Path)`：`BundleExportApplier` 子类，**仅允许 `mutable_scope == "epp_routing_only"`**，强校验仅改动了 `schedulingProfiles` 且总大小不超过 1 MiB。

### 3.4 `NotificationSink`
```python
@runtime_checkable
class NotificationSink(Protocol):
    def notify_advisory(self, notice: AdvisoryNotice) -> None: ...
    def notify_switch(self, event: SwitchAuditEvent) -> None: ...
```
- **实现约定**：若 `notify_switch()` 抛异常，`OnlineSwitcher` 会暂存 `_unsent` 并在下一个 `step()` 重试，因此自定义 Sink 应对相同的 `event_id` 做好幂等去重。
- **内置实现**：`JsonlAuditNotificationSink(directory: Path)` — 追加 `notices.jsonl` 与逐行带 `prev_sha256` / `sha256` 哈希链的 `audit.jsonl`（可用 `read_audit_log()` 验真）。

### 3.5 `ScalerSignalSink`
```python
@runtime_checkable
class ScalerSignalSink(Protocol):
    def emit(self, signal: ScaleOutSignal) -> None: ...
```
- **实现约定**：将定量扩容信号发往外部扩缩容系统（如 Dynamo Planner、KEDA、K8s HPA/Cluster Autoscaler）。
- **内置实现**：`JsonlScalerSignalSink(directory: Path)` — 加锁并 `fsync` 写入 `scale_signals.jsonl`。

---

## 4. Python 编程接口（SDK）总览

### 4.1 离线每日闭环接口

| 接口名 | 所属模块 | 签名与用途 |
|---|---|---|
| `archive_day` | `control_loop.archive` | `archive_day(source: TraceSource, archive_root, day_str: str, *, profile=None) -> Path` — 生成不可变的 `YYYY-MM-DD/` 日归档目录及 SHA-256 `manifest.json`。 |
| `load_day_archive` | `control_loop.archive` | `load_day_archive(day_dir, *, allow_dirty=False) -> tuple[dict, list[RequestSpec]]` — 逐文件校验 SHA-256，默认拒绝温频异常的脏归档。 |
| `advise` | `control_loop.advisor` | `advise(spec: ObjectiveSpec, topology: DeployedTopology, day_dir, *, min_gain_pct=3.0) -> dict` — 在同一请求流上对比现役配置与授权范围内所有候选，返回完整建议单。 |
| `write_advisory` | `control_loop.advisor` | `write_advisory(result: dict, out_dir) -> Path` — 原子写出 `advisory.json` 与 `advisory.md`，拒绝覆盖已审批/已拒绝的目录。 |
| `approve_advisory` | `control_loop.applier` | `approve_advisory(path, reviewer: str, *, note="", adapter: ApplyAdapter \| None = None, target_dir=None) -> dict` — 校验 `pending_approval` 状态并调用 `adapter.apply()` 发布，写入回执。 |
| `reject_advisory` | `control_loop.applier` | `reject_advisory(path, reviewer: str, reason: str) -> dict` — 记录审批人与必填拒绝理由，置为 `rejected`。 |
| `backtest` | `control_loop.backtest` | `backtest(spec, topology, day_dirs, *, anchors=None, regimes=None, min_gain_pct=3.0, recalibration_error_pct=15.0) -> dict` — 跨日滚动验证（Day `t` 锁定建议，Day `t+1` 验证），支持真机锚点漂移检测。 |

### 4.2 在线快速热切与哈希链审计接口

| 接口名 | 所属模块 | 签名与用途 |
|---|---|---|
| `extract_windows` | `control_loop.regime` | `extract_windows(records: list[RawRequestRecord], *, window_s: float, step_s: float, long_threshold_tokens: int = 2048) -> list[WindowStats]` — 按事件时间切分滑动窗口。 |
| `RegimeDetector` | `control_loop.regime` | `RegimeDetector(thresholds=RegimeThresholds()).classify(stats: WindowStats, current_regime="light") -> tuple[str, str]` — 带迟滞防抖的四态识别（优先级：`mixed_overload` > `agent_prefix` > `long_prefill` > `light`）。 |
| `OnlineSwitcher` | `control_loop.switcher` | `OnlineSwitcher(detector, policy, regime_plans, applier, sink, *, active_receipt, current_regime="light", plan_evidence=None)` |
| `OnlineSwitcher.step` | `control_loop.switcher` | `step(stats: WindowStats, global_stats: WindowStats \| None = None) -> SwitchAuditEvent \| None` — 推进「确认 → 热切 → 观察验收 → 回滚/拉黑」状态机。生产接入时建议 `stats` 仅统计切后生效的新批次样本、`global_stats` 传全量窗口以防旧在途长尾误触发回滚。 |
| `read_audit_log` | `control_loop.hot_reload` | `read_audit_log(path: Path) -> list[SwitchAuditEvent]` — 逐行验证 `audit.jsonl` 的 SHA-256 哈希链，任何篡改或截断都会抛出 `ValueError`。 |

### 4.3 外部扩缩容 / Planner 桥接接口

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

### 4.4 目标解析、搜索、仿真与部署包渲染 SDK

| 接口名 | 所属模块 | 签名与用途 |
|---|---|---|
| `load`, `parse` | `spec` | `load(path) -> ObjectiveSpec`、`parse(data: dict) -> ObjectiveSpec` |
| `evaluate_metrics` | `spec` | `evaluate_metrics(metrics: dict, spec: ObjectiveSpec, *, apply_margin=False, allow_missing_samples=False) -> dict` |
| `load_profile`, `resolve_profile` | `cost_model.profile` | `load_profile(path) -> EnvironmentProfile`、`resolve_profile(model: str, profile=None) -> EnvironmentProfile` |
| `CostModel.load` | `cost_model.model` | `CostModel.load(path) -> CostModel`（实现 `StepPredictor`） |
| `simulate` | `simulator` | `simulate(requests: list[RequestSpec], config: EngineConfig, predictor: StepPredictor) -> SimulationResult` |
| `simulate_cluster` | `simulator` | `simulate_cluster(requests, config, predictor, num_replicas: int, epp: EPPConfig, *, class_slos=None) -> ClusterResult` |
| `search`（单卡） | `search.grid` | `search(spec, requests, *, profile=None, deployable_only=None, top_k=3) -> dict` |
| `search`（集群与 P/D） | `search.cluster_grid` | `search(spec, requests, *, profile=None, num_replicas=None, deployable_only=None, top_k=3) -> dict` |
| `search`（TP/DP/EP） | `search.parallel_grid` | `search(spec, requests, gpu_count, profiles, *, interconnect=None, topologies=None, deployable_only=None, top_k=3) -> dict` |
| `render_epp_config` | `apply.epp_config` | `render_epp_config(recommendation, *, discovery_mode="file", endpoints_path="/etc/epp/endpoints.yaml", include_custom_plugins=True, include_priority_bands=False, fault_replica=None, pin_fault=False, protect_up_to=None) -> str` |
| `render_endpoints_yaml` | `apply.epp_config` | `render_endpoints_yaml(replicas, *, host="127.0.0.1", namespace="default", kv_events=False, prefill_replicas=None, label_replicas=False) -> str` |
| `render_cluster_bundle` | `apply.epp_config` | `render_cluster_bundle(recommendation, out_dir, *, discovery_mode="file", label_replicas=False, **epp_options) -> None` |
| `thermal_gate` | `apply.thermal` | `thermal_gate(path, *, max_temp_c=85, min_sm_mhz=2100, max_low_clock_samples=3, nominal_sm_mhz=None, max_power_cap_low_ratio=0.03, allow_idle=False) -> dict` |

---

## 5. 网关 HTTP 协议约定与 Go EPP 插件扩展点

### HTTP 请求与响应约定（业务客户端 ↔ Envoy ↔ `epp-objective`）

| Header / 状态码 | 方向 | 说明 |
|---|---|---|
| `x-request-class: chat \| agent \| batch` | 客户端 → 网关 | 显式声明业务类别（大小写不敏感、自动去首尾空格）。Header 名称可通过 `objective-classifier.parameters.classHeader` 自定义。未传或未知时自动按输入字节长度与 `tokenThresholds` 分类。 |
| `x-gateway-destination-endpoint` | Envoy 内部 | 入口由 Envoy `header_mutation` 强制剥离，再由 `epp-objective` 通过 `ext_proc` 写入目标副本地址供 `original_destination_cluster` 转发。客户端不要自行设置。 |
| HTTP `429 Too Many Requests` + `x-llm-d-request-dropped-reason: rejected-saturated` | 网关 → 客户端 | 由 `objective-slo-admitter` 在命中 `ShedRule`（类别匹配、优先级 `<= maxPriority`，且 KV 占用 / 排队数 / 并发饱和度任一达阈值）时返回。客户端应做指数退避或延迟重试。 |

### Go 插件扩展接口（`epp_plugins/pkg/plugins/`）

`epp-objective` 在不修改上游 `github.com/llm-d/llm-d-router` 源码的前提下注册了两个插件：

- **注册入口**（`epp_plugins/pkg/plugins/register.go`）：
  ```go
  plugins.RegisterAll()
  // 注册：
  // 1. "objective-classifier"（实现 fwkrh.RequestHeaderProcessor + fwkplugin.ProducerPlugin）
  // 2. "objective-slo-admitter"（实现 fwkrh.Admitter + fwkplugin.ConsumerPlugin）
  ```
- **共享属性键**（`epp_plugins/pkg/plugins/common/keys.go`）：
  - `common.RequestClassKey`（`"objective-request-class"`，`string`）：由 `objective-classifier` 写入，供 `objective-slo-admitter` 及你自定义的其他 Go 插件读取。
  - `fwkrh.PriorityKey`（`int`）：按 `classPriorities[class]` 写入，供上游 `flowControl.priorityBands` 及 vLLM 优先级透传（`propagatePriority: true`）消费。

---

## 6. 可直接运行的开发示例

以下 4 个 Python 示例均无需 GPU，直接在仓库根目录运行即可执行通过。

### 示例 1：自定义 SPI 适配器 + 跑通每日离线闭环

演示如何实现自定义 `TopologyProvider`、`BaseTraceSource`、`NotificationSink`，并串联 `archive_day → advise → write_advisory → approve_advisory`：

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
    """示例：对接自有 CMDB / Kubernetes API 的 TopologyProvider。"""

    def snapshot(self) -> DeployedTopology:
        return DeployedTopology(
            topology_id="prod-qwen3-32b-4gpu",
            mutable_scope="epp_routing_only",  # 生产灰度第一阶段：仅放开路由权重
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
    """示例：从日志仓库读取请求并补齐 429 请求的 token 元数据。"""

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
            # 模拟一条被网关 429 抛弃、缺失 token 统计的请求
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
    """示例：替换为飞书 / 钉钉 / Slack Webhook 推送。"""

    def notify_advisory(self, notice: AdvisoryNotice) -> None:
        print(f"[WEBHOOK advisory] {notice.date} {notice.topology_id} action={notice.action} -> {notice.summary}")

    def notify_switch(self, event: SwitchAuditEvent) -> None:
        print(f"[WEBHOOK switch] {event.event_type}: {event.from_state} -> {event.to_state}")


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    topology = MyPlatformTopologyProvider().snapshot()
    spec = load("spec/examples/cluster_agent_prefix.json")

    # 1. 归档当日数据（校验 SHA-256 并自动回填 429 元数据）
    day_dir = archive_day(MyClickHouseTraceSource(), root / "archive", "2026-12-08")

    # 2. 在授权边界内评估并生成调优建议
    result = advise(spec, topology, day_dir, min_gain_pct=1.0)
    advisory_json = write_advisory(result, root / "advisories/2026-12-08")

    # 3. 推送审批通知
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

    # 4. 如建议变更，人工审批后版本化导出配置包
    if result["action"] == "recommend_change":
        approved = approve_advisory(
            advisory_json,
            reviewer="oncall-sre",
            note="灰度验证通过",
            adapter=BundleExportApplier(root / "deployed"),
        )
        print("已发布版本回执:", approved["receipt"]["revision_id"])
```

### 示例 2：在线负载态检测、EPP 权重热切与哈希链验真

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

# 构造连续 3 个 32s 窗口的高前缀复用 Agent 流量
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
        block_hashes=("sys-block-0", "sys-block-1", "sys-block-2", f"turn-{i % 2}"),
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

    # 校验 audit.jsonl 整条 SHA-256 哈希链是否完整未被篡改
    verified_events = read_audit_log(root / "audit/audit.jsonl")
    print(f"哈希链验真通过，共 {len(verified_events)} 条审计事件；当前态={switcher.current_regime}")
```

### 示例 3：将 `DynamoBridge` 对接到外部扩缩容 Planner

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
            observed_ttft_p99_ms=1550.0,  # 超过 1000 ms TTFT SLO
            observed_tbt_p99_ms=90.0,
            error_rate=0.0,
            shed_rate=0.25,
            peak_inflight=32,
        )
        sig = bridge.evaluate_capacity(
            win, topology, protected=True, low_priority_shed_rate=0.60, kv_usage=0.82, max_gpu_count=8
        )
        if sig:
            print(f"发出扩容信号: bottleneck={sig.bottleneck}, +{sig.suggested_delta_gpus} 卡 ({sig.reason})")

    # 外部 Planner 扩容至 6 卡（2P4D）完成后回调同步拓扑：
    alloc = PlannerAllocationEvent(
        event_id="planner-alloc-001",
        timestamp="2026-12-08T12:05:00+00:00",
        topology_id=topology.topology_id,
        gpu_count=6,
        deployment_mode="cluster_disaggregated",
        prefill_replicas=2,
        decode_replicas=4,
        reason="持续 Prefill 缺口，扩容至 2P4D",
    )
    updated_topology = bridge.on_planner_allocation(alloc, topology)
    print(f"同步后拓扑: {updated_topology.deployment_mode} ({updated_topology.prefill_replicas}P{updated_topology.decode_replicas}D)")
```

### 示例 4：代码调用集群搜索并导出 EPP 部署包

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
print("推荐引擎参数:", rec["params"], "| 打分档:", rec["scorer_profile"], "| 抛弃档:", rec["shed_profile"])

with TemporaryDirectory() as tmp:
    render_cluster_bundle(result, tmp, include_priority_bands=True)
    print("导出部署包文件:", sorted(p.name for p in Path(tmp).iterdir()))
```

### 示例 5：业务客户端带分级 Header 请求网关并处理 429 抛弃

```python
import json
import time
import urllib.error
import urllib.request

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
                # 该类别命中过载保护，按指数退避重试或转入离线队列
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise
    raise RuntimeError("重试后仍因集群过载被 objective-slo-admitter 抛弃")
```
