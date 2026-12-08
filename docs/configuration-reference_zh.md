# 配置文件与配置项完整参考手册

[English](configuration-reference.md) | **中文文档**

本文档逐一详解 **LLM Objective Scheduler** 涉及的所有 JSON / YAML 配置文件，涵盖文件用途、每个配置项的类型、默认值、校验边界、相互关系以及典型示例。

> 如需查阅开放 SPI 接口、数据结构定义和可直接运行的二次开发代码，请看 [开放接口与开发文档](api-reference_zh.md)。
> 如需查阅生产环境部署与灰度接入流程，请看 [生产环境部署与运维指南](production-deployment_zh.md)。

---

## 配置文件总览

| 序号 | 配置文件 | 格式 | 生成 / 消费方 | 核心用途 |
|---|---|---|---|---|
| 1 | 目标声明文件（`spec/examples/*.json`） | JSON | 用户编写 → `search.cli`、`control_loop.cli` | 声明优化主目标、SLO 硬约束、安全余量、业务分级、集群参数与搜索空间 |
| 2 | 环境档案与标定元数据（`cost_model/profiles/**/*.json`） | JSON | `cost_model.calibrate_profile` → `search`、`simulator`、`apply`、`control_loop` | 可移植的模型/GPU 硬件表、温频门禁阈值与 SHA-256 绑定的 `CostModel` |
| 3 | 现役拓扑配置（`cluster_topology.json`） | JSON | 用户编写或从部署包自动发现 → `control_loop` | 描述线上已部署规模、引擎/EPP 现状、`mutable_scope` 放权边界与 P/D 传输参数 |
| 4 | EPP 网关配置（`epp_config.yaml`） | YAML（`llm-d.ai/v1`） | `apply.epp_config` 渲染 → `epp-objective` 加载 | 配置路由打分器、流量分级插件、SLO 过载准入、P/D 决策器与流控 |
| 5 | 文件发现端点清单（`endpoints.yaml`） | YAML | `apply.epp_config` 渲染 → `file-discovery` 监听 | 非 K8s 独立部署模式下的 vLLM / `pd-sidecar` 副本地址与角色标签 |
| 6 | vLLM 启动计划（`vllm_launch_plan.json`） | JSON | `apply.deployer` 渲染 → `apply.cli` / 运维脚本 | 逐副本 `vllm serve` 与 `pd-sidecar` 启动命令、GPU 卡号与 NIXL 端口 |
| 7 | 在线热切目录（`catalog.json`） | JSON | 预生成 → `control_loop.cli replay-online` / `OnlineSwitcher` | 负载态识别迟滞阈值、热切回滚策略与各态预渲染 `ApplyPlan` |
| 8 | 流量与温频输入文件（`requests.jsonl`、`metadata.jsonl`、`gpu.csv`、`iterations.jsonl`） | JSONL / CSV | 网关 / vLLM `observer` / `nvidia-smi` → 归档与标定 | 离线回放输入、429 需求元数据回填与 GPU 温频健康审计 |
| 9 | 网关与 K8s 清单（`deploy/standalone/envoy_epp.yaml`、`deploy/kind/*.yaml`） | YAML | Envoy / Kubernetes Gateway API Inference Extension | 独立 Envoy `ext_proc` 接线、`InferencePool` 与 `InferenceObjective` CRD |

---

## 1. 目标声明文件 JSON（`spec/examples/*.json`）

由 [`spec/parser.py`](../spec/parser.py) 严格解析，任何拼写错误或未知字段都会立即报错拒绝。

### 1.1 顶层字段

| 配置项 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `name` | `string` | 是 | — | 非空目标名称（用于报告与结果目录命名）。 |
| `description` | `string` | 是 | — | 业务场景与优化目标的人类可读描述。 |
| `model` | `string` | 否 | `"qwen3-32b"` | 须与 `EnvironmentProfile.model.served_name` 一致。 |
| `workload` | `object` | 是 | — | 二选一：`{"trace": "相对或绝对路径.jsonl"}` 或 `{"name": "mixed", "rate": <float>, "count": <int>}`。 |
| `primary` | `object` | 是 | — | `{"metric": "<指标名>", "direction": "maximize" \| "minimize"}`。 |
| `default_safety_margin` | `float` | 否 | `0.0` | 范围 `[0, 1)`，未单独写 `safety_margin` 的约束默认继承该余量。 |
| `constraints` | `list[object]` | 否 | `[]` | 硬约束列表：`{"metric", "op", "threshold", "safety_margin"?}`。`op` 支持 `"<="`、`"<"`、`">="`、`">"`。上限约束加余量后门槛为 `threshold * (1 - margin)`，下限约束为 `threshold * (1 + margin)`。 |
| `classes` | `object` | 否 | `{}` | 业务类别声明 `{类别名: {priority?, ttft_slo_ms?, tpot_slo_ms?, sacrifice_order?}}`。 |
| `cluster` | `object` | 否 | `{}` | 配置后自动进入多副本集群 / P/D 联合搜索模式。 |
| `search_space` | `object` | 否 | `{}` | 参数候选网格与 EPP 打分/抛弃档位选择。 |

### 1.2 支持的指标名称（`primary.metric` 与 `constraints[].metric`）

- **全局延迟/吞吐**：`requests_s`、`output_tokens_s`、`goodput_rps`、`ttft_ms_p50`、`ttft_ms_p99`、`tbt_ms_p50`、`tbt_ms_p99`、`tpot_ms_p99`、`e2e_ms_p99`、`short_ttft_ms_p99`、`short_tbt_ms_p99`。
- **全局比率**：`admit_rate`、`shed_rate`、`prefix_cache_hit_rate`。
- **分业务类别指标**：`<类别>_<后缀>`，其中 `<类别>` 为 `classes` 中声明的任意名称（以及内置 `chat`、`agent`、`batch`、`short`、`long`），`<后缀>` 为 `requests_s`、`output_tokens_s`、`goodput_rps`、`ttft_ms_p50`、`ttft_ms_p99`、`tbt_ms_p50`、`tbt_ms_p99`、`tpot_ms_p99`、`e2e_ms_p99`、`admit_rate`、`shed_rate`、`prefix_cache_hit_rate`。

### 1.3 `classes.<类别名>` 配置项

| 配置项 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `priority` | `int` | `0` | 整数优先级（数值越大越优先），映射至 EPP 分类器与 vLLM `priority` 调度。 |
| `ttft_slo_ms` | `float` | `1000` | 计算该类别 `goodput_rps` 时使用的 TTFT 门槛（ms，`> 0`）。 |
| `tpot_slo_ms` | `float` | `50` | 计算该类别 `goodput_rps` 时使用的 TPOT 门槛（ms，`> 0`）。 |
| `sacrifice_order` | `int` | `1` | 过载牺牲顺序（正整数，`1` 表示最先被 `objective-slo-admitter` 抛弃）。 |

### 1.4 `cluster` 配置项

| 配置项 | 类型 | 默认值 | 校验约束与说明 |
|---|---|---|---|
| `replicas` | `int` | `1` | 集群独立副本数（`disaggregated` 或 `auto` 模式下须 `>= 2`）。 |
| `mode` | `string` | `"aggregated"` | `"aggregated"`（聚合）、`"disaggregated"`（P/D 分离）或 `"auto"`（同时对比聚合与全部 `P+D=replicas` 配比）。 |
| `prefill_replicas` | `int` | `None` | P/D 模式下固定的 Prefill 副本数（`1 <= P < replicas`）。 |
| `decode_replicas` | `int` | `None` | P/D 模式下固定的 Decode 副本数（`P + D == replicas`）。 |
| `prefix_source` | `string` | `"approx_lru"` | `"approx_lru"`（网关近似 LRU 索引）或 `"exact_kv"`（订阅 vLLM ZMQ 精确 KV 事件）。 |
| `metrics_scrape_interval_s` | `float` | `0.0` | 网关拉取后端指标的周期（秒，`>= 0`，如 `0.1`）。 |
| `gateway_overhead_ms` | `float` | `0.0` | 实测 Envoy + EPP 固定转发开销（ms）。 |
| `nixl_ctrl_ms` | `float` | `63.51` | P→D 单次 NIXL 传输的控制面握手耗时（ms）。 |
| `nixl_bw_gb_s` | `float` | `20.59` | NIXL 有效 KV 传输带宽（十进制 GB/s，`> 0`）。 |
| `kv_bytes_per_token` | `int` | 自动推导 | 单 token 的 KV 字节数；省略时按模型维度自动计算（`hybrid` 架构须显式提供）。 |
| `pd_kv_blocks` | `int` | `None` | 启用 `NixlConnector` 后单卡实测 KV 块上限（`>= 2`）。 |
| `flow_control` | `bool` | `false` | 是否开启 EPP 流控池级并发排队。 |
| `pd_prompt_tokens` | `int` | `0` | **选择性 P/D 旁路阈值**：`0` 表示全部走 P/D；`> 0` 时输入 token 数严格小于该值的短请求绕过远端 Prefill，直接在 Decode 本地计算（渲染上游 `prefix-based-pd-decider`）。 |
| `pd_non_cached_tokens` | `int` | `0` | `prefix-based-pd-decider` 未命中缓存 token 阈值（为 `0` 时默认等于 `pd_prompt_tokens`）。 |
| `pd_decode_overhead_ms` | `float` | `0.0` | P/D 模式下 Decode 侧每步标定附加截距（4×A800 实测为 `10.0` ms）。 |

### 1.5 `search_space` 配置项与内置 EPP 档位表

| 配置项 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `max_num_batched_tokens` | `list[int]` | 取自 `hardware_table` | 互异正整数列表，vLLM 单步 token 预算。 |
| `max_num_seqs` | `list[int]` | 取自 `hardware_table` | 互异正整数列表，vLLM 最大并发序列数。 |
| `policies` | `list[str]` | `["fcfs"]` 或 `["fcfs","priority"]` | 可部署策略为 `"fcfs"` / `"priority"`；研究模式仿真器另支持 `"sjf"` / `"aging"` / `"slack"` / `"vtc"`。 |
| `deployable_only` | `bool` | `true` | 为 `true` 时仅搜索原版 vLLM 直接支持的策略。 |
| `pd_prompt_tokens_grid` | `list[int]` | `[cluster.pd_prompt_tokens]` | 选择性 P/D 旁路阈值网格（非负整数，如 `[0, 512, 1024]`）。 |
| `safety_margin_pct` | `float` | `0` | 额外搜索安全余量百分比 `[0, 100)`。 |
| `epp.scorer_profiles` | `list[str] \| dict` | 全部 5 档 | 内置 `SCORERS` 名称列表，或自定义映射 `{档位名: {w_prefix, w_queue, w_kv, w_running, match_length_weight}}`。 |
| `epp.shed_profiles` | `list[str] \| dict` | 全部 4 档 | 内置 `SHEDDING` 名称列表，或自定义映射 `{档位名: {concurrency_factor?, max_concurrency?, shed_enabled?, shed_rules?}}`。 |

内置 `SCORERS` 路由打分档位（[`search/cluster_grid.py`](../search/cluster_grid.py)）：

| 档位名 | `w_prefix` | `w_queue` | `w_kv` | `w_running` | `match_length_weight` |
|---|---:|---:|---:|---:|---:|
| `llm_d_default` | `3.0` | `2.0` | `2.0` | `0.0` | `0.0` |
| `prefix_dominant` | `6.0` | `1.0` | `1.0` | `0.0` | `0.0` |
| `prefix_length_aware` | `6.0` | `1.0` | `1.0` | `0.0` | `0.5` |
| `load_balanced` | `0.0` | `3.0` | `2.0` | `1.0` | `0.0` |
| `kv_protective` | `2.0` | `2.0` | `5.0` | `0.0` | `0.0` |

内置 `SHEDDING` 过载抛弃档位（[`search/cluster_grid.py`](../search/cluster_grid.py)）：

| 档位名 | `concurrency_factor` | `shed_enabled` | 抛弃规则（类别 / `max_priority` / KV / 队列 / 并发饱和度） |
|---|---:|---|---|
| `no_shed` | `1.0` | `false` | 无 |
| `conservative_shed` | `0.85` | `true` | `batch`（`<= -1`）：KV `>= 0.85`、排队 `>= 8`、饱和度 `>= 0.90` |
| `moderate_shed` | `0.70` | `true` | `batch`（`<= -1`）：KV `>= 0.70`、排队 `>= 4`、饱和度 `>= 0.75` |
| `aggressive_shed` | `0.55` | `true` | `batch`（`<= -1`）：`0.55 / 2 / 0.60`；`agent`（`<= 0`）：`0.92 / 16 / 0.95` |

---

## 2. 环境档案与标定元数据 JSON

由 [`cost_model/profile.py`](../cost_model/profile.py) 校验。
- **标定输入 `--meta` 文件**仅需 5 个顶层字段：`version`（固定 `1`）、`profile_id`、`model`、`gpu`、`baseline`。
- **完整 `EnvironmentProfile` 档案**在标定完成后追加 `cost_model` 与 `hardware_table`。

### 2.1 `model` 配置节

| 配置项 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `served_name` | `string` | 是 | vLLM 对外模型名（`--served-model-name`），须与目标文件中的 `model` 一致。 |
| `weights_path` | `string` | 是 | Hugging Face 模型 ID（如 `"Qwen/Qwen3-32B"`）或本地权重路径。 |
| `architecture` | `string` | 是 | 仅支持 `"dense"`、`"hybrid"`、`"moe"`。 |
| `max_model_len` | `int` | 是 | 最大上下文长度（`--max-model-len`）。 |
| `num_heads`, `num_kv_heads`, `hidden_size`, `num_hidden_layers`, `head_dim` | `int` | 可选 | 模型结构维度，用于 TP 合法性检查、KV 字节估算与跨卡互联建模。 |
| `hybrid_align_tokens` | `int` | `hybrid` 专用 | 混合架构（如 Gated DeltaNet / Mamba）状态对齐块大小（如 `576`）。 |
| `num_experts`, `top_k` | `int` | `moe` 专用 | MoE 专家总数（`>= 2`）与每 token 激活数（`1 <= top_k <= num_experts`）。 |
| `tool_call_parser`, `reasoning_parser` | `string` | 可选 | 透传给 `vllm serve`（设置 `tool_call_parser` 时自动加 `--enable-auto-tool-choice`）。 |
| `default_chat_template_kwargs` | `object` | 可选 | 透传给 `--default-chat-template-kwargs`。 |
| `extra_serve_args` | `object` | 可选 | 额外 snake_case 形式的 vLLM 参数，禁止覆盖受控核心参数（如 `max_num_seqs`、`max_num_batched_tokens`、`tensor_parallel_size`、`port`、`host`、`kv_cache_dtype`、`scheduling_policy` 等）。 |

### 2.2 `gpu` 配置节

| 配置项 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `name_match` | `string` | 是 | — | 用于匹配 `nvidia-smi` 卡型名称的子串（如 `"A800"`、`"H800"`）。 |
| `count` | `int` | 否 | `1` | 该档案对应的单实例 GPU 数量（`>= 1`）。 |
| `min_sm_mhz` | `float` | 档案必填 | — | `thermal_gate()` 判定健康 SM 频率的下限（MHz，`> 0`）。 |
| `cool_below_c` | `float` | 否 | `60` | 触发重试前的冷却目标温度（须满足 `0 < cool_below_c < max_temp_c`）。 |
| `max_temp_c` | `float` | 否 | `85` | 温度红线（°C），达到或超过即判温频异常。 |
| `max_low_clock_samples` | `int` | 否 | `3` | 繁忙期（`util >= 80%`）允许低于 `min_sm_mhz` 的最大采样点数（`>= 0`）。 |
| `nominal_sm_mhz` | `float` | 可选 | `None` | GPU 标称频率（MHz）。配置后配合 7 列 `gpu.csv`，只要 `low_clock_samples == 0`，或（中位频 `>= 0.95 * nominal_sm_mhz` 且低频占比 `<= max_power_cap_low_ratio` 且全为 `0x04` 功耗墙而非 `0xc8` 硬件降频）即放行。 |
| `max_power_cap_low_ratio` | `float` | 可选 | `0.03` | 允许仅因 `0x04` TDP 功耗墙触发低频的繁忙采样占比上限 `[0, 1]`。 |
| `interconnect` | `string \| object` | 可选 | — | `"nvlink"`（`alpha_us=8, bw_gb_s=400`）、`"pcie"`（`alpha_us=30, bw_gb_s=30`），或自定义对象 `{"alpha_us", "bw_gb_s", "kind"?, "c_fixed_ms"?, "imbalance_factor"?}`。 |
| `usable_vram_gib`, `weight_gib` | `float` | 可选 | — | 单卡可用显存与模型权重占用（GiB，`weight_gib < usable_vram_gib`），用于 TP 扩容后 KV 容量估算。 |

### 2.3 `baseline`、`cost_model` 与 `hardware_table`

- **`baseline`**：必填 `max_num_batched_tokens`、`max_num_seqs`（满足 `seqs <= budget <= max_model_len`）、`kv_cache_dtype`；可选 `policy`（须为 `"fcfs"`）、`tensor_parallel_size`（默认 `1`）、`enable_expert_parallel`（默认 `false`）。
- **`cost_model`**：`{"path": "cost_model/profiles/...cost-<sha>.json", "sha256": "<64位十六进制>"}`。加载时强校验磁盘 SHA-256、模型架构与并行档位一致性。
- **`hardware_table`**：键为 `"<max_num_batched_tokens>/<max_num_seqs>"`（必须包含 `baseline` 对应档位）。每项包含 `kv_blocks`（`>= 2`）、`block_size`、`decode_capture_limit`、`prefill_capture_limit`、`attention_backend`（如 `"FLASH_ATTN"`）及可选 `engine_id`。

---

## 3. 现役拓扑配置 JSON（`cluster_topology.json`）

由 [`control_loop/topology.py`](../control_loop/topology.py) 校验。

### 3.1 四档 `mutable_scope` 放权边界

| `mutable_scope` | 风险级别 | 允许调整的范围 | 是否需重启 vLLM |
|---|---|---|---|
| `epp_routing_only` | `routing_hot_reload` | 仅路由打分权重（`w_prefix`, `w_queue`, `w_kv`, `w_running`, `match_length_weight`） | **否**（秒级文件热重载） |
| `epp_full` | `gateway_admission` | 上述 + `max_concurrency`、`shed_enabled`、`shed_rules` | **否**（更新网关配置） |
| `engine_and_epp` | `engine_restart` | 上述 + `current_engine.*` + `propagate_priority` | 是（滚动重启引擎） |
| `full_topology` | `topology_change` | 上述 + 聚合 ↔ P/D 配比（`prefill_replicas`/`decode_replicas`）、TP/DP/EP | 是（集群拓扑重排） |

### 3.2 平铺模式与分组模式（互斥）

- **平铺模式字段**：`version`（`1`）、`topology_id`、`mutable_scope`、`profile_path`、`extra_profiles`、`deployment_mode`（`"single"` / `"parallel"` / `"cluster_aggregated"` / `"cluster_disaggregated"`）、`gpu_count`（`= replicas * tp * dp`）、`replicas`、`tp`、`dp`、`ep`、`prefill_replicas`、`decode_replicas`、`pd_supported`、`interconnect`、`max_tp_domain`、`current_engine`（`EngineParams`）、`current_epp`、`pd_kv_blocks`、`kv_bytes_per_token`、`nixl_ctrl_ms`、`nixl_bw_gb_s`、`gateway_overhead_ms`、`metrics_scrape_interval_s`、`flow_control`、`endpoints_path`（默认 `"/etc/epp/endpoints.yaml"`）、`epp_template`、`endpoint_template`。
- **分组模式字段**（不可与平铺字段混用）：`version`、`topology_id`、`mutable_scope`、`groups`（`ReplicaGroup` 列表）、`links`（`GroupLink` 列表）、`current_epp`、`epp_template`、`endpoint_template`、`endpoints_path`。
  - `ReplicaGroup`：`group_id`、`profile_path`、`gpu_count`、`interconnect`、`max_tp_domain`、`role`（`"aggregated"` / `"prefill"` / `"decode"`）、`replicas`、`tp`、`dp`、`ep`、`current_engine`。
  - `GroupLink`：`from_group`、`to_group`、`transport`（`"nvlink"` / `"rdma"` / `"tcp"`）、`pd_supported`、`ctrl_ms`、`bw_gb_s`。

### 3.3 `current_epp` 配置项（`EPPConfig` & `ShedRule`）

| 配置项 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `routing_mode` | `string` | `"epp"` | `"epp"` 或 `"round_robin"`（仅基线对比用）。 |
| `class_priorities` | `dict[str, int]` | `{"chat": 10, "agent": 0, "batch": -10}` | 业务类别到整数优先级的映射。 |
| `default_class` | `string` | `"agent"` | 未带 Header 且长度位于中间区间的默认类别。 |
| `short_max_input_tokens` | `int` | `512` | 自动判为 `chat` 的输入 token 上限（`0 <= short < long`）。 |
| `long_min_input_tokens` | `int` | `2048` | 自动判为 `batch` 的输入 token 下限。 |
| `propagate_priority` | `bool` | `true` | 是否向 vLLM 透传请求优先级（配合 `--scheduling-policy priority`）。 |
| `w_prefix`, `w_queue`, `w_kv`, `w_running` | `float` | `3.0, 2.0, 2.0, 0.0` | 四项路由打分权重（须 `>= 0`）。 |
| `match_length_weight` | `float` | `0.0` | 前缀命中长度加权系数 `[0, 1]`。 |
| `match_length_scale_tokens` | `int` | `8192` | 前缀命中长度归一化基准（tokens，`> 0`）。 |
| `prefix_source` | `string` | `"approx_lru"` | `"approx_lru"` 或 `"exact_kv"`。 |
| `lru_capacity_per_server` | `int` | `31250` | 单副本网关近似前缀 LRU 容量（`> 0`）。 |
| `max_concurrency` | `int` | `100` | 单副本并发饱和度上限（`> 0`）。 |
| `shed_enabled` | `bool` | `false` | 是否启用 `objective-slo-admitter` 过载抛弃。 |
| `shed_rules` | `list[ShedRule]` | `[]` | 每条规则：`req_class`、`max_priority`，以及可选 `kv_usage_threshold` `(0,1]`、`waiting_queue_threshold` `>= 0`、`concurrency_saturation_threshold` `> 0`。 |

---

## 4. EPP 网关配置 YAML（`epp_config.yaml`）

由 [`apply/epp_config.py`](../apply/epp_config.py) 渲染，由 `epp-objective --config-file /etc/epp/epp_config.yaml --watch-config-file` 加载。

### 4.1 顶层结构

| 字段 | 说明 |
|---|---|
| `apiVersion` / `kind` | 固定为 `llm-d.ai/v1` / `EndpointPickerConfig`。 |
| `featureGates` | `["flowControl"]`，开启上游流控框架。 |
| `requestHandler.propagatePriority` | `true` / `false`，是否透传优先级至 vLLM。 |
| `plugins` | 插件声明列表 `{name, type, parameters?}`。 |
| `schedulingProfiles` | 调度画像列表 `{name, plugins: [{pluginRef, weight?}]}`。聚合模式使用单个 `default`，P/D 模式拆为 `prefill` 与 `decode` 两个画像。 |
| `flowControl.saturationDetector.pluginRef` | 绑定 `concurrency-detector`。 |
| `flowControl.priorityBands` | 可选 `[{priority: 10}, {priority: 0}, {priority: -10}]`，用于隔离不同优先级的流控队列，防止低优 `batch` 队头阻塞高优 `chat`。 |
| `dataLayer.sources` | 指标与精确 KV 事件数据源（`metrics-data-source` → `core-metrics-extractor`；`endpoint-notification-source` → `precise-prefix-cache-producer`）。 |
| `dataLayer.discovery.endpoints.pluginRef` | 独立部署模式指向 `file-discovery`（K8s `InferencePool` 模式下省略）。 |

### 4.2 全量插件参数说明

| 插件 `type` | 关键 `parameters` | 作用 |
|---|---|---|
| `objective-classifier` *（自研 Go）* | `classHeader`（默认 `"x-request-class"`）、`defaultClass`（`"agent"`）、`classPriorities`（`map[string]int`）、`tokenThresholds: {shortMaxInputTokens, longMinInputTokens}` | 按 Header 或输入字节长度（`bytes / 4`）识别类别，并写入 `objective-request-class` 与 `PriorityKey`。 |
| `objective-slo-admitter` *（自研 Go）* | `saturationDetectorRef`（必填）、`maxEndpoints`（可选 `>= 1`）、`rules[]`: `{class, maxPriority, kvUsageThreshold?, waitingQueueThreshold?, concurrencySaturationThreshold?}` | 检查池平均 KV/排队深度与饱和度；命中规则即返回 HTTP `429`（`x-llm-d-request-dropped-reason: rejected-saturated`）。当现役端点数 `> maxEndpoints` 时自动跳过抛弃（扩容至 4 卡后自动解除限流）。 |
| `approx-prefix-cache-producer` | `autoTune: false`、`blockSizeTokens`、`lruCapacityPerServer`、`maxPrefixTokensToMatch`、`excludeDecodeWhenDisaggregated`（混合架构选择性 P/D 时置 `true`） | 在网关内存中维护近似前缀缓存位置索引。 |
| `precise-prefix-cache-producer` + `token-producer` + `endpoint-notification-source` | `token-producer`: `{modelName, vllm: {url}}`；`precise-prefix-cache-producer`: `{tokenProcessorConfig: {blockSizeTokens}}` | 通过 ZMQ 订阅 vLLM 精确 KV 事件（`prefix_source: exact_kv`）。 |
| `prefix-cache-scorer` | 可选 `prefixMatchInfoProducerName`、`matchLengthWeight`、`matchLengthScaleTokens` | 按前缀命中率/命中长度对后端打分。 |
| `queue-scorer` / `kv-cache-utilization-scorer` / `running-requests-size-scorer` / `max-score-picker` | *（无）* | 上游负载均衡打分器与最高分选择器。 |
| `always-disagg-pd-decider` | *（无）* | 全量请求均走 Prefill → Decode。 |
| `prefix-based-pd-decider` | `promptTokens`、`nonCachedTokens`、`prefixMatchInfoProducerName: "approx-prefix-cache-producer"` | 选择性 P/D 旁路决策：当 `prompt_tokens < promptTokens`（严格小于）或未缓存 token `< nonCachedTokens` 时跳过远端 Prefill，直接在 Decode 本地计算。 |
| `disagg-profile-handler` | `deciders: {prefill: "<决策器插件名>"}` | 协调 `prefill` 与 `decode` 两套调度画像。 |
| `prefill-filter` / `decode-filter` | *（无）* | 按 `llm-d.ai/role: prefill` 或 `decode` 过滤候选端点。 |
| `concurrency-detector` | `maxConcurrency`、`concurrencyMode: "requests"` | 统计单副本并发饱和度，供流控与 `objective-slo-admitter` 共用。 |
| `metrics-data-source` + `core-metrics-extractor` | `interval`（如 `"0.100000000s"`） | 周期抓取 vLLM `/metrics` 的 KV 占用与等待队列长度。 |
| `file-discovery` | `path`（如 `"/etc/epp/endpoints.yaml"`）、`watchFile: true` | 监听 `endpoints.yaml` 变化，支持不停服扩缩容与故障热点摘除。 |

> **热重载安全边界**：`FileHotReloadApplier` 写入 `epp_config.yaml` 时强校验：**仅允许改动 `schedulingProfiles`**，profile 名称集合不变、引用的插件均已在 `plugins` 中声明、无重复 YAML 键且文件大小 `<= 1 MiB`。

---

## 5. 文件发现端点清单 YAML（`endpoints.yaml`）

供非 K8s 独立部署模式下的 `file-discovery` 监听：

```yaml
endpoints:
  - name: vllm-0
    namespace: default
    address: "127.0.0.1"
    port: "8000"            # Prefill 填 vLLM 端口；Decode 必须填 pd-sidecar 监听端口！
    zmqPort: 8004           # 可选：仅在 prefix_source == "exact_kv" 时填写
    labels:
      llm-d.ai/engine-type: vllm
      llm-d.ai/role: prefill  # "prefill" 或 "decode"（聚合模式不写此标签）
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `name` | `string` | 是 | 端点唯一名称。 |
| `namespace` | `string` | 是 | 命名空间（默认 `"default"`）。 |
| `address` | `string` | 是 | 后端 IPv4 地址。 |
| `port` | `string` | 是 | 带引号的端口字符串。P/D 模式下，**Prefill 填 vLLM 端口**（如 `"8000"`），**Decode 填 `pd-sidecar` 端口**（如 `"8010"`），切勿填 Decode vLLM 原始端口。 |
| `zmqPort` | `int` | 可选 | `exact_kv` 模式下的 ZMQ KV 事件发布端口。 |
| `labels` | `map[string]string` | 是 | 须包含 `llm-d.ai/engine-type: vllm`；P/D 模式须带 `llm-d.ai/role: prefill` 或 `decode`。 |

---

## 6. vLLM 启动计划 JSON（`vllm_launch_plan.json`）

由 `apply.deployer.plan()` / `render_cluster_bundle()` 生成，包含：
- `model`、`selection`（`"recommended"` 或 `"baseline"`）、`params`、`diff_from_default`；
- `profile`（带 `hardware_sha256`）、`expected_hardware`（`kv_blocks`、`block_size`、CUDA Graph 捕获上限）；
- `num_replicas`、`gpu_count`、`control_loop`（持久化 P/D 传输标定边界，供 `FileBundleTopologyProvider` 完整还原）；
- `replicas[]`：逐副本的 `port`、`env`（含 `CUDA_VISIBLE_DEVICES` 与 P/D 下的 `VLLM_NIXL_SIDE_CHANNEL_PORT`）、`role`、`expected_kv_blocks`、`cmd`（完整 `vllm serve` 命令及 `NixlConnector` 参数）与 Decode 专用的 `sidecar_cmd`（`pd-sidecar --port=... --model-server-port=... --kv-connector=nixlv2 --secure-serving=false`）。

---

## 7. 在线热切目录 JSON（`catalog.json`）

供 `control_loop.cli replay-online` 与 `OnlineSwitcher` 使用（参考样例 [`examples/fixtures/stage8b/catalog.json`](../examples/fixtures/stage8b/catalog.json)）。

### 顶层字段
- `current_regime`：初始负载态（`"light"` / `"agent_prefix"` / `"long_prefill"` / `"mixed_overload"`）。
- `plan_evidence`：可选 `{plan_id: "离线搜索依据说明"}`，会写入审计事件 `reason`。
- `thresholds`：`RegimeThresholds` 迟滞阈值对象。
- `policy`：`SwitcherPolicy` 切换保护策略对象。
- `regime_plans`：`{负载态名: ApplyPlan字典}`，所有计划必须满足 `mutable_scope == "epp_routing_only"` 且共享同一 `topology_id`。

### `thresholds`（`RegimeThresholds` 迟滞防抖水位）

四态判定优先级：**`mixed_overload` > `agent_prefix` > `long_prefill` > `light`**。
进入某态需满足 `>= enter_*`，维持当前态只需 `> exit_*`（约束 `0 <= exit_* < enter_*`）。

| 配置项 | 默认值 | 说明 |
|---|---:|---|
| `enter_overload_rps` / `exit_overload_rps` | `8.0` / `6.0` | 混合负载下进入/退出 `mixed_overload` 的到达速率（req/s）。 |
| `enter_concurrency` / `exit_concurrency` | `32` / `24` | 混合负载下进入/退出 `mixed_overload` 的峰值在途并发数。 |
| `enter_shed_rate` / `exit_shed_rate` | `0.15` / `0.05` | 429 抛弃占比 `[0, 1]`（满足即触发 `mixed_overload`，不依赖类别占比）。 |
| `batch_share` | `0.2` | 判定混合流量的最小 `batch` 占比（或至少 2 个类别各自 `>= batch_share`）。 |
| `enter_prefix_reuse` / `exit_prefix_reuse` | `0.40` / `0.25` | 进入/退出 `agent_prefix` 的前缀块复用率 `[0, 1]`。 |
| `agent_share` | `0.5` | 直接满足 `agent_prefix` 形态条件的 `agent` 类别占比下限。 |
| `prefix_min_input` / `prefix_max_output` | `512` / `128` | 按长度形态识别 `agent_prefix` 的条件（`input_p50 >= 512` 且 `output_p50 <= 128`）。 |
| `enter_long_ratio` / `exit_long_ratio` | `0.6` / `0.4` | 长输入（`>= 2048` tokens）占比门槛。 |
| `enter_long_rps` / `exit_long_rps` | `2.0` / `1.0` | 配合 `long_ratio` 进入/退出 `long_prefill` 的到达率门槛（req/s）。 |

### `policy`（`SwitcherPolicy` 切换、验收与回滚策略）

| 配置项 | 默认值 | 校验约束与说明 |
|---|---:|---|
| `confirm_windows` | `2` | 连续确认窗口数（`>= 1`），过滤毛刺防抖。 |
| `cooldown_s` | `60.0` | 两次切换之间的最小冷却时间（秒，`>= 0`）。 |
| `observe_windows` | `2` | 切换后需连续通过健康验收的观察窗数量（`>= 1`），全部通过后发射 `verified`。 |
| `blacklist_ttl_s` | `300.0` | 回滚后将该 `plan_id` 拉黑禁用的时长（秒，`>= 0`）。 |
| `rollback_ttft_p99_ms` | `None` | 绝对 TTFT P99 红线（ms，`> 0`），超标立即回滚。 |
| `rollback_tbt_p99_ms` | `None` | 绝对 TBT P99 红线（ms，`> 0`），超标立即回滚。 |
| `rollback_error_rate` | `0.05` | 非 429 错误率红线 `[0, 1]`，超标立即回滚。 |
| `rollback_degradation_pct` | `20.0` | 相对切前基线的最大允许退化百分比（`>= 0`），超标立即回滚。 |
| `min_observe_samples` | `5` | 观察窗做健康判定前所需的最少新批次有效完成样本数（`>= 1`）。 |

---

## 8. 流量与 GPU 温频输入格式

- **`requests.jsonl`**：每行一个 JSON 对象。支持 `RawRequestRecord` 标准字段，同时自动兼容压测字段别名（`id` → `req_id`，`send_s` / `planned_s` → `arrival_s`，`first_s` → `first_token_s`）。
- **`metadata.jsonl`**：每行一个 `RequestMetadata` 对象（`req_id`、`input_tokens`、`output_tokens`，可选 `req_class`、`prefix_tokens`、`block_hashes`），用于回填 429 被拒请求的原始需求。
- **`gpu.csv`**（或按卡拆分 `gpu-0.csv`、`gpu-1.csv`）：支持无表头 6/7 列或带表头 CSV（自动映射 `timestamp`、`index`、`utilization.gpu`、`temperature.gpu`、`clocks.current.sm`、`clocks_throttle_reasons.active`）。推荐使用 7 列采集命令以区分 `0x04` 功耗墙与 `0xc8` 硬件降频：
  ```bash
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.current.sm,clocks_throttle_reasons.active \
    --format=csv,noheader,nounits -l 1 > gpu.csv
  ```

---

## 9. 网关与 Kubernetes 清单（`deploy/`）

- **独立 Envoy（[`deploy/standalone/envoy_epp.yaml`](../deploy/standalone/envoy_epp.yaml)）**：
  - `listeners[0].address.port_value`：对外 OpenAI 兼容入口端口（默认 `8080`）。
  - `http_filters`：入口剥离外部伪造的 `x-gateway-destination-endpoint`，通过 HTTP/2 gRPC `ext_proc` 调用 `epp`（`127.0.0.1:9002`），再交由 `original_destination_cluster` 按 EPP 注入的目标地址转发。
  - `timeout` / `idle_timeout` / `message_timeout`：`600s`（适配长上下文流式 SSE）。
- **Kubernetes 清单（[`deploy/kind/inferencepool.yaml`](../deploy/kind/inferencepool.yaml)、[`deploy/kind/inferenceobjectives.yaml`](../deploy/kind/inferenceobjectives.yaml)）**：
  - `InferencePool`（`inference.networking.k8s.io/v1`）：通过 `spec.selector.matchLabels` 选中 vLLM Pod，并在 `spec.endpointPickerRef` 中绑定 `epp-objective` Service（gRPC 端口 `9002`）。
  - `InferenceObjective`（`llm-d.ai/v1`）：声明 `chat`（`10`）、`agent`（`0`）、`batch`（`-10`）优先级并关联到对应 `InferencePool`。
