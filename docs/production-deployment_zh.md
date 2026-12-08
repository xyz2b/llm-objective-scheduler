# 生产环境快速落地与部署指南

[English Guide](production-deployment.md) | **中文指南**

> 进阶与参考手册：[系统运行机制与高阶功能](architecture-and-advanced_zh.md) · [配置文件与配置项参考](configuration-reference_zh.md) · [开放接口与二次开发文档](api-reference_zh.md) · [全量真机基准测试](benchmarks_zh.md)

本文档按**运维同学真实上手的先后顺序**编写，配合仓库自带的一键安装脚本（`./scripts/install.sh`）和统一运维命令行（`llm-obj-ctl`），尽量把手工写 JSON、拼 vLLM 参数、校验 YAML、写启动脚本的重复劳动全部自动化，帮你最快跑通生产部署。

---

## 30 秒看懂整套系统

### 部署拓扑长什么样
```text
业务客户端（可选请求头：x-request-class: chat|agent|batch）
   │
   ▼
Envoy 网关 (:8080) ── gRPC ext_proc (:9002) ──▶ epp-objective（智能路由 + 优先级 + 429 过载保护）
   │
   ▼
原版 vLLM 推理副本 (:8000..8003，P/D Decode 侧配 pd-sidecar)
   ▲
   │  （离线按日归档审批 OR --watch-config-file 权重秒级热重载）
llm-obj-ctl（统一运维命令：init → plan → daily → approve / rollback）
```
- **零侵入**：不需要魔改一行 vLLM 或 `llm-d` 源码。
- **单一入口**：日常部署与运维只需记住 **`./scripts/install.sh`** 和 **`llm-obj-ctl`**。

### 先选你的场景

| 你的现状 | 跳转章节 | 最快跑通耗时 | 对线上业务风险 |
|---|---|---:|---|
| **场景 A · 全新环境**（新 GPU 节点 / 新模型 / 新建推理集群） | [路径 A：全新环境 4 步部署](#路径-a--全新环境部署greenfield) | ~5 分钟 *（新卡/新模型首次标定另加 ~8 分钟）* | 无（新集群） |
| **场景 B · 已在跑的老环境**（线上已有 vLLM / Envoy / K8s 流量） | [路径 B：存量环境零停机渐进接入](#路径-b--存量老环境零停机接入brownfield) | ~3 分钟（先纯观察接入） | 第 1、2 阶段 **0 风险 / 0 重启** |

---

## 第 0 步 · 一键安装与环境自检（1 分钟，两种场景通用）

```bash
git clone https://github.com/xyz2b/llm-objective-scheduler.git
cd llm-objective-scheduler
./scripts/install.sh
```

`./scripts/install.sh` 会自动完成 3 件事：
1. 自动创建 `.venv/`，安装 Python 包与统一命令行 **`llm-obj-ctl`**（如需同时装 `aiohttp`/`PyYAML`/`matplotlib` 可加 `--all`；若不想建 venv 可加 `--no-venv`）。
2. 自动编译 Go 网关二进制 **`epp_plugins/bin/epp-objective`**（如果本机没装 Go，Linux/amd64 服务器可直接从 GitHub Releases 下载预编译压缩包 `epp-objective-v2.0.1-linux-amd64.tar.gz`）。
3. 自动运行 **`llm-obj-ctl doctor`** 输出环境自检报告（检查 Python、NumPy、内置标定档案以及 `envoy`/`vllm`/`nvidia-smi` 状态）。

后续新开终端记得激活虚拟环境：
```bash
source .venv/bin/activate
```

---

## 路径 A · 全新环境部署（Greenfield）

按顺序执行下面 **4 步**即可拉起整套服务：

### 步骤 A1 · 一键初始化工作目录（`init`）

先看一眼你的「GPU + 模型」是否已经在内置的 10 份实测标定档案里：
```bash
llm-obj-ctl profiles
```

- **情况 1：内置档案已有**（如 RTX PRO 6000 / A800 / H800 + Qwen3 / DeepSeek）：
  ```bash
  llm-obj-ctl init \
    --mode greenfield \
    --dir ./my-deploy \
    --profile cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json \
    --preset cluster-mixed-slo \
    --replicas 4
  ```
  自动生成与内置示例流量匹配的 `./my-deploy/objective.json`（生产环境按 `llm-obj-ctl profiles` 替换为你的 A800/H800 档案，并通过 `--trace` 指向真实业务流量；字段详见 [配置文件参考手册 §1](configuration-reference_zh.md#1-目标声明文件-jsonspecexamplesjson)）。

- **情况 2：全新显卡或新模型（需在 1 张 GPU 上跑一次 8 分钟自动标定）**：
  ```bash
  # 1）自动生成合法的 meta.json 与 objective.json（不用手写 JSON）
  llm-obj-ctl init \
    --mode greenfield \
    --dir ./my-deploy \
    --model-name qwen3-14b \
    --weights Qwen/Qwen3-14B \
    --arch dense \
    --gpu-match H800 \
    --min-sm-mhz 950 \
    --replicas 4

  # 2）先用 --dry-run 预览命令，确认无误后去掉 --dry-run 在 GPU 0 上完成 4 锚点自动标定
  LLM_LAB_DIR=/opt/vllm-lab python3 -m cost_model.calibrate_profile \
    --run-cloud --meta ./my-deploy/meta.json \
    --workdir ./my-deploy/calib \
    --out ./my-deploy/env_profile.json \
    --gpu-ids 0 --dry-run
  ```

---

### 步骤 A2 · 自动搜参、校验配置并生成一键启动脚本（`plan`）

一条命令完成「网格搜索最优参数 → 渲染 EPP/vLLM 配置 → `epp-objective --validate-config` 强校验 → 生成可直接执行的启停脚本」：

```bash
# 独立裸机 / Docker / 单机多卡部署：
llm-obj-ctl plan \
  --objective ./my-deploy/objective.json \
  --profile cost_model/profiles/env_qwen3_32b_rtx_pro_6000.json \
  --replicas 4 \
  --out ./my-deploy/bundle
```
> **如果你用 Kubernetes**：只需在上面命令里加一个 `--discovery-mode k8s`，会自动切换为 K8s 服务发现并额外生成 `./my-deploy/bundle/k8s/epp-configmap.yaml`。
> **如果你想让系统自动比较「聚合 vs P/D 分离（1P3D/2P2D/3P1D）」**：在步骤 A1 里加 `--preset cluster-pd-auto` 即可！

运行完后 `./my-deploy/bundle/` 里已经全部备齐：
- `vllm_launch_plan.json`：精确到每张卡的 `vllm serve` 与 `pd-sidecar` 命令
- `epp_config.yaml` 与 `endpoints.yaml`：已通过 Go 严格校验的网关配置
- `ops/start_vllm.sh`、`ops/start_gateway.sh`、`ops/warmup.sh`、`ops/stop_all.sh`：**开箱即用的启停与预热脚本**

---

### 步骤 A3 · 启动服务并完成冷启动预热

#### 方式 1：独立多卡服务器（依次运行 3 个生成好的脚本）
```bash
# 1. 拉起所有 vLLM 实例（P/D Decode 副本会自动附带启动 pd-sidecar）
./my-deploy/bundle/ops/start_vllm.sh
# 等 ./my-deploy/bundle/ops/logs/ 中各副本日志出现 "Application startup complete"

# 2. 启动 epp-objective（已默认开启 --watch-config-file 热重载）和 Envoy (:8080)
./my-deploy/bundle/ops/start_gateway.sh

# 3. 切入正式流量前跑 ~1 秒预热（预热 CUDA Graph 与 NIXL 显存注册，压低首波毛刺）
./my-deploy/bundle/ops/warmup.sh
```

#### 方式 2：Kubernetes（Gateway API Inference Extension）
```bash
kubectl apply -f ./my-deploy/bundle/k8s/epp-configmap.yaml
kubectl apply -f deploy/kind/inferencepool.yaml
kubectl apply -f deploy/kind/inferenceobjectives.yaml
```
在你的 `epp-objective` Deployment 中把 `epp-objective-config` 挂载到 `/etc/epp/epp_config.yaml` 并开启 `--watch-config-file`。

---

### 步骤 A4 · 冒烟验收并接入每日闭环

向网关 `:8080` 发一条带业务分类头的请求验收：
```bash
curl --noproxy "*" -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "x-request-class: chat" \
  -d '{"model":"qwen3-32b","messages":[{"role":"user","content":"你好！"}],"max_tokens":32}'
```
上线后把每日网关日志交给 `llm-obj-ctl daily`，持续跟踪流量变化并生成人工可审批的调优单：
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

## 路径 B · 存量老环境零停机接入（Brownfield）

如果线上已经在跑 vLLM / Envoy / K8s，**千万不要一次性推翻重来**。按下面 4 个可随时回退的阶段逐步放权：

```text
阶段 1：旁路纯观察      → 0 线上改动。归档真实日志、补齐 429 需求、对比模拟与现网。
阶段 2：仅调路由权重    → 0 vLLM 重启。人工审批 + 原子发布 + 一条命令秒级回滚。
阶段 3：过载保护与热切  → 开启优先级分带 + 429 抛弃保护 + 在线滞回热切与自动回滚。
阶段 4：引擎参数 / P-D  → 在维护窗口滚动升级 vLLM 参数或升级 P/D 分离拓扑。
```

### 阶段 1 · 旁路只读接入（对现网 0 影响）

一键生成老集群工作目录与每日任务脚本。**如果还没给现网 GPU 标定档案，先不传 `--profile` 即可**——系统会自动停在安全的 `observing_only` 只读归档模式：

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

直接用自动生成的脚本跑一遍昨天的网关日志（不会修改任何线上服务）：
```bash
./my-prod/run_daily.sh 2026-12-08 /var/log/llm/requests.jsonl /var/log/llm/metadata.jsonl /var/log/llm/gpu.csv
```
> **运维小贴士**：提供 `metadata.jsonl` 可自动回填被 429 拒掉请求的 token 长度，避免幸存者偏差；提供 7 列 `gpu.csv` 可在遇到 GPU 过热或硬件降频时自动跳过错误调参。

查看 `./my-prod/advisories/2026-12-08/advisory.md`，确认“现役配置 vs 推荐配置”的 SLO 预测对比。

---

### 阶段 2 · 零重启路由权重优化（`epp_routing_only`）

连续观察 3–7 天（可用 `llm-obj-control backtest` 验证滚动预测误差）建立信任后：

1. 在现有 vLLM 集群前接入 `epp-objective` 并开启 `--watch-config-file`（**底层 vLLM 进程完全无需重启**）。
2. 当每日 `advisory.md` 给出 `action: recommend_change`（风险等级 `routing_hot_reload`）时，人工审批并原子发布：
   ```bash
   llm-obj-ctl approve \
     --advisory ./my-prod/advisories/2026-12-08/advisory.json \
     --reviewer oncall-alice \
     --target-dir /etc/epp
   ```
3. 如果上线后发现任何异常，**一条命令**按 SHA-256 快照精确回滚到上一版本：
   ```bash
   llm-obj-ctl rollback --advisory ./my-prod/advisories/2026-12-08/advisory.json
   ```

---

### 阶段 3 · 过载保护与分钟级在线自动热切（`epp_full`）

当突发流量单靠路由权重扛不住时：
1. 在 `epp_config.yaml` 中启用 `priorityBands`（`[10, 0, -10]`）、`objective-classifier` 与 `objective-slo-admitter`，并将 `topology.json` 中的 `mutable_scope` 升至 `epp_full`。
2. 对潮汐/突发场景（Chat / Agent 高前缀 / Batch 交替），接入 `RegimeDetector` → `OnlineSwitcher` → `FileHotReloadApplier` → `JsonlAuditNotificationSink`（完整可运行代码见 [开放接口文档 · 示例 2](api-reference_zh.md#示例-2在线负载态检测epp-权重热切与哈希链验真)）。
   - `FileHotReloadApplier` 强锁热重载边界：**只允许修改 `schedulingProfiles` 权重**。
   - 若切后延迟或错误率退化，自动在亚秒级回滚、拉黑故障计划并写入 SHA-256 防篡改哈希链 `audit.jsonl`。

---

### 阶段 4 · 计划内引擎调优、P/D 分离与外部扩缩容协同（`engine_and_epp` / `full_topology`）

在发版窗口或扩容窗口逐步放开高权限：
- **`engine_and_epp`**：允许每日建议调整 `max_num_batched_tokens`、`max_num_seqs` 与 `--scheduling-policy priority`（输出新的 `vllm_launch_plan.json` 供滚动重启）。
- **`full_topology`**：放开聚合 ↔ P/D 配比（`1P3D`/`2P2D`/`3P1D`）与短文直通阈值（`prefix-based-pd-decider`）。
- **与 KEDA / HPA / NVIDIA Dynamo Planner 共存**：通过 `DynamoBridge`（见 [开放接口文档 · 示例 3](api-reference_zh.md#示例-3将-dynamobridge-对接到外部扩缩容-planner)），持续算力不足时向外输出定量 `ScaleOutSignal`（瓶颈归因 + 建议增卡数），外部加卡完成后自动同步拓扑并解除限流。

---

## 日常运维速查表

| 常见操作 | 一行命令 |
|---|---|
| 检查环境与工具是否齐全 | `llm-obj-ctl doctor` |
| 查看所有内置 GPU/模型标定档案 | `llm-obj-ctl profiles` |
| 一键停止独立部署的所有 vLLM 与网关进程 | `./my-deploy/bundle/ops/stop_all.sh` |
| 拒绝某份每日调优建议并留痕 | `llm-obj-ctl reject --advisory <advisory.json> --reviewer <姓名> --reason "理由"` |
| 一键回滚上一次审批发布的配置 | `llm-obj-ctl rollback --advisory <advisory.json>` |
| 上线前离线强校验任意 `epp_config.yaml` | `./epp_plugins/bin/epp-objective --validate-config --config-file=<路径> --tracing=false` |
| 校验在线切换日志 `audit.jsonl` 哈希链是否被篡改 | `python3 -c "from control_loop.hot_reload import read_audit_log; print('验真通过:', len(read_audit_log('audit.jsonl')), '条')"` |

### 验证边界说明（诚实声明）
- **已在真实 Linux + GPU 节点实跑通过（RTX PRO 6000 / H800 PCIe / 4×A800-SXM4 NV8）**：4 锚点自动标定、搜索与配置渲染、Envoy + `epp-objective` + `vLLM 0.34.0` + `pd-sidecar` + NIXL/NVLink P/D 全数据面压测、`--watch-config-file` 热重载、故障自动回滚与 `warmup_cluster()`。
- **已在干净的云端 Ubuntu RTX PRO 6000 机器实跑通过**：`./scripts/install.sh`、预编译 Linux `epp-objective`、`llm-obj-ctl` 全量命令、生成的 `ops/start_vllm.sh` / `start_gateway.sh` / `warmup.sh` / `stop_all.sh` 拉起真实 Envoy 1.40.2 + 真实 `epp-objective`、`batch` 过载返回 `HTTP 429`（`x-llm-d-request-dropped-reason: rejected-saturated`）而 `chat` 保持 `200`、实时 `--watch-config-file` 热切回滚，以及真实 7 列 `nvidia-smi` 温频门禁解析。
- **已在真实 Kubernetes（`kind` v1.37.0）集群实跑通过**：`./deploy/kind/smoke_kind.sh` 真实安装 CRD 并 `kubectl apply` `inferencepool.yaml`、`inferenceobjectives.yaml` 与自动生成的 `k8s/epp-configmap.yaml`。
- **切入正式生产前请在目标集群自行确认**：GPU 宿主机上 `VLLM_BIN` / `SIDECAR_BIN` / `ENVOY_BIN` 路径，以及自有生产多节点 Kubernetes 中的 Gateway Controller 与真实 GPU vLLM Pod 接线。

### 延伸阅读
- 想了解系统内部如何运转、安全护栏机制，以及选择性 P/D、`TP/DP/EP`、`exact_kv`、漂移回测等高阶功能？→ [系统运行机制与高阶功能指南](architecture-and-advanced_zh.md)
- 想查看每个 JSON/YAML 配置文件的完整字段含义与默认值？→ [配置文件与配置项参考手册](configuration-reference_zh.md)
- 想对接企业内部的 ClickHouse、Prometheus、ArgoCD、飞书/Slack 或 Dynamo Planner？→ [开放接口、数据结构与二次开发文档](api-reference_zh.md)
- 想先看清 4×A800 真机实测数据与诚实工程边界？→ [全量真机基准测试](benchmarks_zh.md)
