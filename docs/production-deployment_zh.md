# 生产环境部署与进阶运维指南

[English Guide](production-deployment.md) | **中文指南**

> 配套文档：[开放接口、数据结构与二次开发文档](api-reference_zh.md) · [配置文件与配置项完整参考手册](configuration-reference_zh.md)

本文面向需要在真实生产环境中落地 **LLM Objective Scheduler** 的工程团队，分别覆盖 **全新环境部署（Greenfield，新卡 / 新模型 / 新集群）** 与 **存量老环境零停机渐进式接入（Brownfield，已在线跑着 vLLM / Envoy / K8s 的集群）**，以及如何通过 5 个标准 SPI 接口对接企业级可观测与扩缩容平台。

---

## 一、如何选择接入路径

| 当前现状 | 推荐路径 | 跳转章节 |
|---|---|---|
| **全新环境（Greenfield）**（新 GPU 型号、新模型或新建推理集群） | 4 锚点标定 → 声明 SLO → 自动搜参与导出配置包 → 启动数据面与预热 → 开启控制环 | [第一部分：全新环境部署](#第一部分全新环境部署greenfield) |
| **存量老环境（Brownfield）**（线上已在跑 vLLM / `llm-d` / K8s 流量） | 从 `observing_only` 纯观察起步，按 `mutable_scope` 逐级放权（`epp_routing_only` → `epp_full` → `engine_and_epp` → `full_topology`） | [第二部分：存量老环境零停机接入](#第二部分存量老环境渐进式接入brownfield) |
| **对接企业现有基础设施**（Prometheus/ClickHouse、ArgoCD、Slack、Dynamo/HPA） | 实现 `control_loop/interfaces.py` 中的 5 个强类型 SPI `Protocol` | [第三部分：企业级 SPI 扩展](#第三部分通过-spi-接口对接企业基础设施) |

---

## 第一部分：全新环境部署（Greenfield）

### 步骤 1 · 为新 GPU / 新模型标定环境档案（~6–10 分钟，零内核修改）

在全新显卡或模型上搜参前，先通过零内核修改的 `observer/` 插件做一轮 **4 锚点一键标定**，自动生成带 SHA-256 校验的 `EnvironmentProfile` 与 `CostModel`。

1. **准备元数据文件 `my_meta.json`**（可参考 `cost_model/profiles/env_qwen3_14b_h800.json`）：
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

2. **在安装有 `vLLM 0.34.0` 的 GPU 节点上预览并执行 4 锚点采集与拟合**：
   ```bash
   # 先 dry-run 预览完整命令，不碰 GPU
   python3 -m cost_model.calibrate_profile \
     --run-cloud --meta my_meta.json \
     --workdir ./calib_run --out cost_model/profiles/my_env.json \
     --gpu-ids 0 --dry-run

   # 正式在 GPU 上跑完 4 档标定（去掉 --dry-run）
   LLM_LAB_DIR=/opt/vllm-lab python3 -m cost_model.calibrate_profile \
     --run-cloud --meta my_meta.json \
     --workdir ./calib_run --out cost_model/profiles/my_env.json \
     --gpu-ids 0 --rates 12 --count 32
   ```
   > 若已在别处采好 4 档的 `service.log`、`iterations.jsonl` 与 `gpu.csv`，可直接离线拟合：
   > ```bash
   > python3 -m cost_model.calibrate_profile \
   >   --from-traces --meta my_meta.json \
   >   --traces ./calib_run/default ./calib_run/b512-s32 ./calib_run/b1024-s64 ./calib_run/b4096-s128 \
   >   --out cost_model/profiles/my_env.json
   > ```
   标定器会自动做留一档交叉验证选择最优 `prefill_ridge` 与 `mixed_graph_term`（`piecewise` vs `eager`），并对 Prefill 斜率塌缩与过热/降频实施硬拦停。

---

### 步骤 2 · 声明业务 SLO 目标 JSON

参考 `spec/examples/` 中的模板编写业务目标：
- 单卡多目标：`obj1_smooth_chat.json`、`obj2_balanced_interactive.json`、`obj3_high_throughput_batch.json`
- 多类别集群 / P-D 分离：`cluster_mixed_slo.json`

4 卡及以上集群可在目标 JSON 中配置 P/D 自动探索与安全余量旋钮：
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
- `mode: "auto"` 会在同一条轨迹上同台对比聚合（`4×Agg`）与所有 P/D 配比（`1P3D` / `2P2D` / `3P1D`）；
- `pd_prompt_tokens_grid: [0, 256, 512]` 将全量拆分（`always-disagg-pd-decider`）与短文直通 Decode（上游原生 `prefix-based-pd-decider`）作为搜索旋钮交给模拟器按目标自动权衡。

---

### 步骤 3 · 自动搜参与导出完整生产配置包

```bash
# 单卡或多卡并行（TP / DP / EP）联合搜索：
python3 -m search.cli spec/examples/obj1_smooth_chat.json \
  --profile cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp1.json \
  --gpu-count 4 --interconnect nvlink \
  --out ./out/parallel_rec.json

# 多副本集群 / P-D 搜参并一键导出 vLLM + llm-d 配置包：
python3 -m search.cli spec/examples/cluster_mixed_slo.json \
  --profile cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp1.json \
  --dataset examples/traces/business.jsonl \
  --cluster-replicas 4 \
  --render-epp-dir ./bundle \
  --out ./bundle/recommendation.json
```

`./bundle/` 内自动产出（全程 0 手工编辑 YAML）：
- `vllm_launch_plan.json`：每个副本的完整 `vllm serve` 启动参数、`CUDA_VISIBLE_DEVICES`、NIXL `kv_transfer_config` 及 Decode 侧 `pd-sidecar` 命令；
- `epp_config.yaml`：严格对齐上游 `llm-d.ai/v1` `EndpointPickerConfig` schema（可通过 `yaml.UnmarshalStrict` 与 `epp-objective --validate-config`）；
- `endpoints.yaml`：带 `llm-d.ai/role: prefill|decode` 标签与 `watchFile: true` 的端点发现清单。

部署前先用 `apply.cli --dry-run` 预检：
```bash
python3 -m apply.cli ./bundle/recommendation.json --dry-run
```

---

### 步骤 4 · 部署数据面（Standalone 单机多卡 / Kubernetes 两种形态）

先编译或从 GitHub Releases 下载预编译的 Linux/amd64 `epp-objective` 二进制并校验配置：
```bash
cd epp_plugins
go build -o bin/epp-objective ./cmd/epp-objective
./bin/epp-objective --validate-config --config-file=../bundle/epp_config.yaml --tracing=false
```

#### 形态 A · Standalone（裸金属 / 容器 / 单台多卡机）
1. 按 `bundle/vllm_launch_plan.json` 依次拉起各副本 vLLM（P/D 模式同步拉起 Decode 侧 `pd-sidecar`）。
2. 启动支持配置热重载的 `epp-objective`：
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
3. 启动 Envoy（参考 `deploy/standalone/envoy_epp.yaml`），将 `ext_proc` 指向 `127.0.0.1:9002`。
4. **切流前执行轻量预热**（~1 秒完成 CUDA Graph、sidecar 建连与 NIXL 注册，并核验 Decoder 传输计数 > 0 且 0 失败）：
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

#### 形态 B · Kubernetes（Gateway API Inference Extension）
直接使用 `deploy/kind/` 中已通过 OpenAPI + CEL 校验的 CRD 模板：
1. 应用 `deploy/kind/inferencepool.yaml`（将 `endpointPickerRef` 指向 `epp-objective` Service 的 `9002` 端口）；
2. 应用 `deploy/kind/inferenceobjectives.yaml`（声明 `chat: 10`、`agent: 0`、`batch: -10` 逐类别优先级）；
3. 用 `apply.epp_config.render_cluster_bundle(..., discovery_mode="k8s")` 渲染 K8s 发现模式的 `epp_config.yaml`，通过 `ConfigMap` 挂载给开启 `--watch-config-file` 的 `epp-objective` Deployment。

---

## 第二部分：存量老环境渐进式接入（Brownfield）

对于已经在承载真实线上流量的老集群，**切忌一步到位放开引擎重启或拓扑变更**。推荐按内置的 **5 阶段权限阶梯（`--scope` / `mutable_scope`）** 零停机渐进放权：

```text
Phase 0: observing_only   → 纯影子归档，零改动。补全 429 需求元数据、校验日志与温频门禁。
Phase 1: epp_routing_only → 零重启路由权重调优（先人工审批，再按需开 --watch-config-file 在线热切与回滚）。
Phase 2: epp_full         → 开启 priorityBands 优先级分带、分类插件与过载分级抛弃（Admitter）。
Phase 3: engine_and_epp   → 配合维护窗口滚动重启，优化 vLLM 预算、并发上限与 priority 调度。
Phase 4: full_topology    → 放开 P/D 分离配比，并通过 DynamoBridge 协同外部水平扩缩容（Dynamo / KEDA / HPA）。
```

### Phase 0 · 影子归档与冷启动核验（零风险）
直接用 `FileBundleTopologyProvider` 挂载现有部署目录（含 `epp_config.yaml`、`endpoints.yaml`、`vllm_launch_plan.json`），**无需手写拓扑 JSON**。若尚未标定 `CostModel`（`profile_path: null`），`run-daily` 会安全返回 `action: "observing_only"`：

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
> **为什么要传 `--metadata`**：过载被 `429` 拒掉的请求没有引擎返回体。传入网关侧请求元数据可 100% 回填真实输入需求；若缺失，系统会自动标记 `survivorship_bias_warning: true` 提醒存在幸存者偏差。

### Phase 1 · 零重启路由优化（`epp_routing_only`）
1. **每日离线建议与人工审批**：阅读 `./advisories/2026-12-08/advisory.md` 中的预测收益、逐字段 diff 与风险分级，确认后执行原子下发或记录拒绝原因：
   ```bash
   # 审批通过并原子导出配置（自动留存回滚快照与防篡改哈希）
   python3 -m control_loop.cli approve \
     --advisory ./advisories/2026-12-08/advisory.json \
     --reviewer oncall-alice \
     --target-dir /etc/llm-bundle \
     --note "已在预发验证通过"

   # 若判断当天属于异常活动流量，显式拒绝并留痕
   python3 -m control_loop.cli reject \
     --advisory ./advisories/2026-12-08/advisory.json \
     --reviewer oncall-alice \
     --reason "当日存在一次性离线回填任务"
   ```
2. **多日滚动回测与漂移重校准提醒**：积累 3–7 天归档后运行 `backtest`，检验“用昨天建议服务今天流量”的真实命中率，并在真机锚点误差超阈值时触发 `needs_recalibration: true`：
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
3. **开启在线快环（亚分钟级热切 + 自动回滚）**：
   接入 `RegimeDetector` → `OnlineSwitcher` → `FileHotReloadApplier` → `JsonlAuditNotificationSink`：
   - `FileHotReloadApplier` 严格锁死除 `schedulingProfiles` 外的全部静态段，防重复键、防手工篡改、原子替换；
   - `OnlineSwitcher` 采用**双口径观察窗**（新配置生效后发出的 `effective_stats` 用于隔离历史在途积压 + 全局错误率红线防漏报），劣化首窗秒级自动回滚、拉黑故障档并写入逐行 SHA-256 哈希链 `audit.jsonl`。

### Phase 2 · 优先级分带与过载降载（`epp_full`）
当突发流量超过集群硬容量时（我们的实测表明，单靠优先级排队无法在严过载下保住 1 s Chat TTFT）：
- 开启 `include_priority_bands=True`（`[10, 0, -10]`）+ `objective-classifier` + `objective-slo-admitter`，并在网关变更窗将 `--scope` 升至 `epp_full`。

### Phase 3 & 4 · 引擎参数、P/D 分离与水平扩缩容协同（`engine_and_epp` / `full_topology`）
- **`engine_and_epp`**：允许建议调整 `max_num_batched_tokens`、`max_num_seqs` 与 `--scheduling-policy priority`，配合维护窗口滚动重启；
- **`full_topology`**：解锁自动 P/D 分离配比（`1P3D`/`2P2D`/`3P1D`）与 `prefix-based-pd-decider` 短文直通搜索；
- **与 NVIDIA Dynamo SLA Planner / KEDA / HPA 协同**：
  - **清晰职责边界**：外部 Planner 负责分钟级水平加减卡；本项目负责固定卡数内的并行/引擎/P-D/路由与毫秒级分级保护；
  - 接入 `control_loop.dynamo_bridge.DynamoBridge`：当保护态下仍连续出现容量缺口时定量发出 `ScaleOutSignal`（含瓶颈类型、缺口百分比与建议增卡数）；新卡就绪预热后调用 `on_planner_allocation(PlannerAllocationEvent(...))` 平滑撤回保护。

---

## 第三部分：通过 SPI 接口对接企业基础设施

`control_loop/interfaces.py` 集中定义了 **5 个零外部依赖的 `@runtime_checkable Protocol`**，只需实现对应协议即可无缝嵌入企业现有技术栈，无需修改控制面核心代码：

| SPI 协议 | 内置本地实现 | 生产环境典型替换实现 |
|---|---|---|
| `TopologyProvider` | `FileBundleTopologyProvider`、`StaticTopologyProvider` | K8s API Watcher（读取 `InferencePool` + `Deployment`） |
| `TraceSource`（`BaseTraceSource`） | `LocalFileTraceSource` | ClickHouse / S3 / OpenTelemetry 请求日志 + Prometheus GPU 指标 |
| `ApplyAdapter` | `BundleExportApplier`、`FileHotReloadApplier` | GitOps PR 生成器（ArgoCD/Flux）或 K8s `ConfigMap` 原子更新器 |
| `NotificationSink` | `JsonlAuditNotificationSink` | Slack / 飞书 / PagerDuty / Kafka 审计事件总线 |
| `ScalerSignalSink` | `JsonlScalerSignalSink` | NVIDIA Dynamo SLA Planner Webhook / KEDA / K8s HPA 适配器 |

最小接入示例（自定义 `ScalerSignalSink` 与 `NotificationSink`）：

```python
from control_loop.interfaces import (
    AdvisoryNotice, NotificationSink, ScaleOutSignal, ScalerSignalSink, SwitchAuditEvent,
)

class WebhookScalerSink:
    def emit(self, signal: ScaleOutSignal) -> None:
        payload = signal.to_dict()
        print(f"POST /scale-out -> +{signal.suggested_delta_gpus} 卡 ({signal.bottleneck}: {signal.reason})")

class ChatOpsAuditSink:
    def notify_advisory(self, notice: AdvisoryNotice) -> None:
        print(f"[通知] 每日建议 {notice.action}: {notice.summary}")

    def notify_switch(self, event: SwitchAuditEvent) -> None:
        print(f"[通知] 在线事件 {event.event_type}: {event.from_state} -> {event.to_state} ({event.reason})")

assert isinstance(WebhookScalerSink(), ScalerSignalSink)
assert isinstance(ChatOpsAuditSink(), NotificationSink)
```

---

## 第四部分：生产上线前安全核验清单

- [ ] **档案哈希闭环**：所有上线使用的 `EnvironmentProfile` 均通过 `load_profile()` 的 `CostModel` SHA-256 校验；
- [ ] **CI 严格配置校验**：任何待发布 `epp_config.yaml` 均先通过 `epp-objective --validate-config`；
- [ ] **热重载写者唯一性**：开启 `--watch-config-file` 后，只通过 `FileHotReloadApplier` 原子更新，禁止手工直接改文件；
- [ ] **审计链定期巡检**：定期调用 `control_loop.hot_reload.read_audit_log("audit.jsonl")` 验证哈希链完整无篡改；
- [ ] **标定温频卫生**：标定阶段始终采集 7 列 GPU 遥测（`sweep.results.GPU_FIELDS_EXTENDED`，含 `clocks_throttle_reasons.active`），并用 `apply.thermal.thermal_gate()` 拦掉任何硬件过热/硬件降频脏数据。
