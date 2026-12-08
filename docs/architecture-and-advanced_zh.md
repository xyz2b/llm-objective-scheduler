# 系统运行机制与高阶功能指南

[English](architecture-and-advanced.md) | **中文文档**

> 刚上手想最快跑通部署？请先看 [生产环境快速落地与部署指南](production-deployment_zh.md)。
> 想查阅每个配置项或编写自定义适配器代码？请看 [配置文件参考手册](configuration-reference_zh.md) 与 [开放接口与二次开发文档](api-reference_zh.md)。

本文面向**平台架构师、推理性能工程师和进阶运维同学**，用直观易懂的方式讲清楚这套系统内部是如何运转的、为什么敢放进生产环境、以及如何用好各项高阶能力（选择性 P/D 旁路、TP/DP/EP 并行联合搜索、多类别优先级与过载保护、分钟级自动热切、外部扩缩容协同、漂移检测与平台二次扩展）。

---

## 1. 系统内部运行机制（直观全景）

传统推理调参靠“猜参数 → 改配置重启 → 真机压测 → 看延迟 → 再猜”，换个业务流量又要重来一遍。
**LLM Objective Scheduler** 的核心思路是把整个过程抽象为一个**四段式闭环控制面**，完全跑在原版 `vLLM` 和 `llm-d` EPP 之上，不改一行底层引擎代码：

```mermaid
flowchart LR
    A["1. 声明目标<br/>(ObjectiveSpec JSON)"] --> B["2. 预测与仿真<br/>(物理成本模型 + 离散事件仿真)"]
    B --> C["3. 合成原生配置<br/>(vLLM 启动计划 + EPP YAML)"]
    C --> D["4. 双速闭环控制<br/>(离线日终审批 + 在线分钟级热切)"]
    D -->|真实流量与漂移反馈| B
```

### 1.1 为什么几秒就能搜完上百套配置？（4 锚点物理标定 + 离散事件仿真）

不需要把几百组参数逐个拉到 GPU 上跑压测，靠两层轻量抽象：

1. **4 锚点灰盒标定（`cost_model/`）**：
   - 遇到新卡型或新模型时，用零内核修改的 `observer/` 调度器插件在单卡上只测 **4 个锚点**（约 6–10 分钟）。
   - 系统把 GPU 的单步耗时拆成两种物理态：
     - **纯 Decode 步（显存带宽主导）**：耗时主要由读模型权重、扫 KV Cache 以及 CUDA Graph 捕获档位决定；
     - **Prefill / 混批步（算力主导）**：由线性投影、二次方因果注意力以及 Roofline 算力拐点（`prefill_ridge`）决定。
   - 针对 **MoE** 模型自动叠加激活专家比例项；针对 **Hybrid** 混合注意力模型叠加每序列固定状态开销；针对 **TP/EP** 多卡布局叠加 NVLink/PCIe 通信代价。
2. **离散事件仿真器（`simulator/`）**：
   - 把真实业务流量（到达时刻、输入输出长度、前缀块哈希、业务类别）按虚拟时钟逐步回放进 vLLM V1 调度逻辑（分块 Prefill、KV 块分配与抢占、自动前缀缓存）+ 多副本 EPP 路由 + NIXL P/D 传输链路。
   - 在普通 CPU 上**几秒即可评估数百组引擎参数、路由权重、抛弃阈值与 P/D 配比**，且每条 SLO 约束都会主动加上**安全余量（safety margin）**再筛出推荐方案，避免卡在临界线上抖动。

#### 一图看懂：为什么不用简单直线，而用物理灰盒拟合？

![真实 GPU 成本模型拟合曲线](assets/cost_model_fitting_curves.png)

*黑点/黑线 = 真机实测，彩线 = 本系统拟合曲线，灰虚线 = 简单直线对照：*
1. **算力饱和拐点**（左上）：短请求还没吃满算力，一旦越过拐点（如 512 token），单步耗时明显变陡；用直线外推会严重低估长请求。
2. **长文注意力上弯**（右上）：上下文拉到 8K 时，注意力计算呈抛物线抬升；忽略这一项单步就会少算约 270 ms。
3. **CUDA Graph 分档阶梯**（左下）：Decode 并发按固定图档位补齐执行，真实耗时是“一段平、跳一小步”的阶梯，而不是平滑斜线。
4. **MoE 专家激活饱和**（右下）：稀疏 MoE（A800 `Qwen3-30B-A3B`）随并发升高会激活越来越多专家，直到几乎全员加载后趋于平缓；强行用直线预测会高估 +60%。

把这组单步物理曲线放进离散事件仿真器后，不用上百次真机压测，就能在全短、全长和混合流量上贴合真实 GPU 的 TTFT、ITL 和吞吐变化趋势：

![仿真预测 vs 真机实测曲线](assets/simulator_vs_real_curves.png)

---

### 1.2 一条请求在数据面里经历了什么？（Envoy + `epp-objective` + vLLM）

```mermaid
flowchart LR
    Req["业务请求<br/>(可选 x-request-class)"] --> Envoy["Envoy (:8080)<br/>剥离伪造目标头"]
    Envoy -->|gRPC ext_proc| Cls["1. objective-classifier<br/>识别类别 + 赋优先级"]
    Cls --> Adm["2. objective-slo-admitter<br/>超水位时对低优类返回 429"]
    Adm --> FC["3. FlowControl PriorityBands<br/>高优请求独立队列防阻塞"]
    FC --> Dec["4. 可选 P/D 决策器<br/>全量分离 或 短文直通 Decode"]
    Dec --> Score["5. 多维打分器<br/>前缀 + 排队 + KV + 并发"]
    Score --> Pick["6. max-score-picker<br/>选出最优副本注入目标头"]
    Pick --> vLLM["原版 vLLM 副本<br/>(或 Prefill -> NIXL -> Decode)"]
```

- **分级打标（`objective-classifier`）**：优先读 `x-request-class`（`chat` / `agent` / `batch`）；客户端没传头时自动按输入字节长度兜底分类，并写入 `objective-request-class` 与 `PriorityKey`（默认 `chat: 10`、`agent: 0`、`batch: -10`）。
- **过载准入（`objective-slo-admitter`）**：实时检查后端平均 KV 占用、等待队列和并发饱和度。集群吃紧时直接对低优类别（如 `batch`）返回 `HTTP 429`（`x-llm-d-request-dropped-reason: rejected-saturated`），在进入 GPU 之前就挡住过载，保住 `chat` 体验。
- **优先级隔离（`flowControl.priorityBands` + `propagatePriority`）**：在 EPP 流控层为不同优先级建独立队列，并把优先级透传给 vLLM `--scheduling-policy priority`，杜绝低优请求把高优请求堵死在队列里。
- **加权选路（`schedulingProfiles`）**：综合前缀缓存命中、排队深度、KV 压力和运行并发打分，把请求送到最合适的副本。

---

### 1.3 P/D 分离与「短文直通（Selective P/D）」是怎么权衡的？

| 架构模式 | 8K 长文突发 + 短聊并发时会发生什么 | 适用取舍 |
|---|---|---|
| **聚合部署（`4×Agg`）** | 8K 长文 Prefill 和短聊 Decode 抢同一张卡，短聊吐字卡顿飙出 2 秒以上尖峰。 | 运维最简单，但长短混跑尾延迟最差。 |
| **全量 P/D（`2P2D` + `always-disagg-pd-decider`）** | Prefill 卡专扛长文计算，通过 NVLink/NIXL 把 KV 传给 Decode 卡。短聊吐字极稳（TBT P99 ~54 ms）。 | 短聊也要进 Prefill 池排在 8K 长文后面，首字延迟（TTFT）会被拉长。 |
| **选择性 P/D（`2P2D` + `prefix-based-pd-decider`, `promptTokens=512`）** | `< 512` token 的短请求**直接跳过远端 Prefill** 在 Decode 本地计算；`>= 512` token 的长请求依然走 Prefill → NIXL → Decode。 | 短聊 TTFT **暴降 98.3%**（快约 60 倍），NVLink 传输量大幅下降；代价是 Decode 侧轻微混批使短聊 TBT 从 ~54 ms 升至 ~113 ms。 |

你不需要凭感觉拍脑袋：在 `objective.json` 里写 `mode: "auto"` 和 `pd_prompt_tokens_grid: [0, 256, 512]`，搜索器会在你的真实流量上把几种模式算清楚，直接选出满足约束的最优组合。

---

### 1.4 双速闭环控制面为什么不会“自动把线上搞挂”？

线上流量变化分两种节奏——**按天的缓变**和**分钟级的突发**。系统把它们拆成快慢两环，并用 5 道硬护栏锁死风险：

```mermaid
flowchart TB
    subgraph Slow["慢环 · 按日（人工审批把关）"]
      S1["日归档 + 429 需求回填"] --> S2["7 列 GPU 温频门禁"]
      S2 --> S3["权限沙箱内搜参<br/>(mutable_scope 白名单)"]
      S3 --> S4["人工审批 + 原子快照导出"]
    end
    subgraph Fast["快环 · 分钟级（自动但严格限权）"]
      F1["滑动窗口统计"] --> F2["迟滞防抖态识别<br/>(进/退双水位 + 连续窗确认)"]
      F2 --> F3["FileHotReloadApplier<br/>(仅限改动 schedulingProfiles)"]
      F3 --> F4["双口径健康验收<br/>(自动回滚 + TTL 拉黑 + SHA-256 哈希链)"]
    end
```

5 道核心安全护栏：
1. **四档 `mutable_scope` 权限沙箱**：`epp_routing_only` < `epp_full` < `engine_and_epp` < `full_topology`。越权修改在构造 `ApplyPlan` 阶段就会直接报错拦截，不可能误改引擎参数或拓扑。
2. **进退双水位迟滞 + 连续窗口确认**：进入新负载态须超过较高的 `enter_*` 水位，且连续稳住 `confirm_windows` 个窗口才触发热切；退出时跌破更低的 `exit_*` 才回切，过滤掉瞬时毛刺，杜绝来回抖动。
3. **热重载严格白名单（`FileHotReloadApplier`）**：原子替换 `epp_config.yaml` 前，先拒绝重复 YAML 键，再强校验**只改动了 `schedulingProfiles` 权重**、profile 名称不变且文件 `<= 1 MiB`。
4. **切后双口径验收（防止旧请求拖尾误杀）**：热切刚生效时，切前发出的慢请求可能还在返回。`OnlineSwitcher` 区分「切后新批次统计（判定延迟恢复）」与「全量窗口错误率（守住全局故障红线）」，既不会被旧长尾误触发回滚，又能在真正切坏时秒级止损。
5. **自动回滚 + 临时拉黑 + SHA-256 防篡改审计链**：观察窗不达标立即回滚到校验过的上一快照，把故障 `plan_id` 拉黑 `blacklist_ttl_s` 秒防反复踩坑，并将每次动作按 `prev_sha256 → sha256` 哈希链落盘 `audit.jsonl`。

---

## 2. 高阶功能与进阶实战

### 2.1 自动比较「聚合 vs P/D 配比」与选择性短文旁路
在 `objective.json` 中配置 `cluster.mode: "auto"` 与 `search_space.pd_prompt_tokens_grid`（详见 [配置文件参考手册 §1.4–1.5](configuration-reference_zh.md#14-cluster-配置项)）：
- 一次搜索自动横向对比 `N×Agg` 以及所有 `P+D=N` 配比，并叠加多档短文旁路阈值（`0` = 全量分离、`> 0` = `prefix-based-pd-decider`）。
- 若模型为 **Hybrid 混合架构**（`architecture: "hybrid"`），渲染器会自动在 `approx-prefix-cache-producer` 上打开 `excludeDecodeWhenDisaggregated: true`，对齐上游 `llm-d` 语义。

### 2.2 多卡并行拓扑联合搜索（`TP / DP / EP`）
单卡显存不够或单卡算力达不到延迟目标时，用联合搜索一次评估 Tensor Parallel（`TP`）、Data Parallel（`DP`）与 MoE Expert Parallel（`EP`）：
```bash
llm-obj-ctl plan \
  --objective spec/examples/obj1_smooth_chat.json \
  --profile cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp1.json \
  --extra-profiles cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp2.json \
                   cost_model/profiles/a800_nv8/env_qwen3_32b_a800_tp4.json \
  --gpu-count 4 --interconnect nvlink \
  --out ./parallel_bundle
```
- 提供了对应 `(TP, EP)` 实测档案的档位直接使用实测模型（`source: "measured"`）；
- 未单独标定的并行档位自动按 NVLink / PCIe（或自定义 `{"alpha_us", "bw_gb_s"}`）互联参数估算跨卡通信代价（`source: "estimated"`）。

### 2.3 多类别优先级隔离、过载抛弃与扩容自动解除限流
高并发混合业务（`chat` + `agent` + `batch`）建议组合使用 3 个能力：
1. **`classes` + `sacrifice_order`**：显式声明各类优先级与过载牺牲顺序（`1` 最先被抛弃）。
2. **`flowControl.priorityBands`**：`llm-obj-ctl plan` 在检测到 `classes` 时默认开启，隔离不同优先级队列。
3. **`protect_up_to`（即 `objective-slo-admitter.parameters.maxEndpoints`）**：假设你平时跑 2 卡、高峰期动态扩到 4 卡，渲染配置时传 `protect_up_to=2`——一旦服务发现检测到健康副本数 `> 2`，准入插件会自动放开限流，无需重启或修改 `epp_config.yaml`。

### 2.4 前缀缓存追踪：`approx_lru` vs `exact_kv` 怎么选？
- **`approx_lru`（默认推荐）**：网关内存中维护各副本近似前缀块 LRU，零额外网络端口、零侵入，适合绝大多数聚合与选择性 P/D 集群。
- **`exact_kv`**：通过每副本独立 `zmqPort` 实时订阅 vLLM 内部 KV 块换入换出事件（配合 `token-producer` + `precise-prefix-cache-producer`）。适合多租户极高前缀周转、且愿意维护 ZMQ 旁路通道的场景。

### 2.5 滚动回测与成本模型漂移检测（`backtest`）
在放开更高权限前，或作为每周定时巡检，对连续多日归档跑滚动回测：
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
- **滚动前向验证**：用第 `t` 天锁定的推荐去盲测第 `t+1` 天流量，统计 SLO 达标率、方向命中率与退化率。
- **真机锚点漂移告警**：对比预测值与 `real_anchors.json` 中的线上实测指标；若因升级 vLLM 版本或驱动导致误差超过 `--recalibration-error-pct`，自动标记 `needs_recalibration: true` 提醒重新标定。

### 2.6 与外部扩缩容系统协同（NVIDIA Dynamo Planner / KEDA / HPA）
- **清晰的职责切分**：外部扩缩容系统管**“给几张卡”**（分钟级水平扩缩）；本系统管**“手里的卡怎么跑出最高有效吞吐”**（引擎参数、P/D 配比、路由权重、毫秒级过载抛弃）。
- **定量握手**：当 `objective-slo-admitter` 已经保护高优业务，但低优 429 抛弃率或高优延迟仍连续超标时，`DynamoBridge` 输出定量 `ScaleOutSignal`（标明瓶颈是 `prefill`/`decode`/`kv`/`concurrency` 以及建议新增 GPU 数）；外部加卡完成后调用 `on_planner_allocation(PlannerAllocationEvent(...))` 自动同步最新拓扑。
- **分组拓扑声明（`groups` + `links`）**：`DeployedTopology` 已支持多副本组与组间 NVLink/RDMA/TCP 传输声明；当前离线联合回放会自动展平同构组，并在遇到异构卡混部时显式报错拒绝，避免用错误的跨卡型预测误导运维。

### 2.7 平台深度扩展入口
- **自定义企业级 SPI**：按需替换 `TopologyProvider`、`TraceSource`、`ApplyAdapter`、`NotificationSink`、`ScalerSignalSink` 对接 ClickHouse、Prometheus、ArgoCD、飞书/Slack 或自研扩容平台 → 见 [开放接口、数据结构与二次开发文档](api-reference_zh.md)。
- **自定义 Go EPP 插件**：在 `epp_plugins/pkg/plugins/register.go` 中并列注册新插件，直接复用 `common.RequestClassKey` 与 `fwkrh.PriorityKey`，不改动上游 `llm-d-router`。
- **全量配置项查阅**：9 类配置文件的每个字段、默认值和校验边界 → 见 [配置文件与配置项完整参考手册](configuration-reference_zh.md)。
