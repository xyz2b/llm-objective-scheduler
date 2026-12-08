# LLM Objective Scheduler（目标驱动大模型推理调参、路由与闭环控制面）

[English README](README.md) | **中文说明**

一套构建在**零内核修改**的 [vLLM](https://github.com/vllm-project/vllm) 与 [llm-d EPP](https://github.com/llm-d/llm-d-router) 之上的**目标驱动推理控制面**。

运维只需声明业务 SLO 目标（主目标 + 逐类别 TTFT/ITL/吞吐约束），系统即可基于物理灰盒成本模型与离散事件模拟器，在秒级内自动搜索**引擎参数（`max_num_batched_tokens` / `max_num_seqs` / `policy`）、多卡并行拓扑（`TP / DP / EP`）、P/D 分离配比与短文直通阈值、以及 EPP 路由权重与分级准入规则**，并形成“离线按日归档审批 + 在线滞回热切、自动回滚、防篡改审计链与扩容协同”的完整工程闭环。

<p align="center">
  <img src="docs/assets/demo.gif" alt="LLM Objective Scheduler 24 秒终端演示" width="880" />
</p>

---

## 核心真机实测成果

全栈已在 **3 代主流 NVIDIA GPU**（RTX PRO 6000 96 GB、H800 PCIe 80 GB、4×A800-SXM4-80GB NV8）与 **4 类模型架构**（稠密 GQA `Qwen3-32B/14B`、混合注意力 `Qwen3.5-4B`、MoE `Qwen3-30B-A3B`、MLA+MoE `DeepSeek-V2-Lite`）上完成实测验证：

- **单卡多目标自动调参（RTX PRO 6000 · `Qwen3-32B`）**：同一份混合负载声明 3 个目标，自动搜出 `512/32`、`1024/128`、`4096/128` 并全部真机达标——流畅对话 ITL P99 **−84.51%**（`787.8 → 122.0 ms`，模拟误差 `1.59%`），批处理吞吐 **+1.35%**。
- **跨卡跨架构一键标定（H800 · `Qwen3-14B` / A800 · MoE & MLA）**：6 分钟四档一键标定，H800 未见 250 请求测点误差收敛至 **TTFT `−3.14%` / ITL `−3.88%` / 吞吐 `+1.16%`**；DeepSeek MLA 单 token KV `30.375 KiB`（端到端吞吐误差 `−0.54%`）。
- **4×A800 五拓扑真机全排序与 NVLink/NIXL 逐字节守恒**：严 ITL ≤ 100 ms 约束下真机精确排序 **`2P2D`（`62.99 ms / 203.46 tok/s`）> `3P1D`（`64.00 ms / 174.08 tok/s`）> `1P3D`（`58.15 ms / 142.33 tok/s`）**，两种聚合拓扑均超限（`316.7 / 1,193.0 ms`）；四场 P/D 的四卡 **NVLink Tx == Rx == Decoder NIXL 接收精确等于 `35,433,480,192 B`（33.000 GiB，0 失败）**。
- **三波 8K 突发长文冲击与 `512`-token 短文直通**：聚合拓扑短聊被砸出 **`2.36–2.46 s`** 尖峰；`2P2D` 稳住短聊 TBT P99 `53.86 ms`，但短聊在 Prefill 池排队至 `11.8–14.5 s`；启用上游原生 `prefix-based-pd-decider (promptTokens=512)` 后，短聊 TTFT P99 **暴降 98.34%（`14.52 s → 241.43 ms`，快 60 倍）**，NVLink/NIXL 硬件计数从 `70.5 GiB`（384 次）精准降至 **`48.0 GiB`（24 次，逐字节守恒）**，同时定量测出混批对短聊 TBT P99 的代价（`53.63 → 112.68 ms`）。
- **全景动态闭环实测（7,575 条真实业务请求，0 意外错误，0 手工魔改 YAML）**：双周期潮汐 6 次零中断热切（假尖峰 0 误切）、故障注入 0.25 s 自动回滚 + 黑名单拦截 + 60.02 s TTL 过期自恢复（SHA-256 哈希链审计）、不停服 `2→4→2` 卡热扩缩容（429 清零、Batch Goodput 达 `6.04 req/s`）、GPU 3 热点绕行与摘除恢复（`75 → 2 → 0 → 75` / 300 条）。

更多真机数据、生产部署指南、原理与进阶参考见：
- **[生产环境快速落地与部署指南（一键安装 + `llm-obj-ctl` 全新环境 / 老环境零停机接入）](docs/production-deployment_zh.md)**（[English](docs/production-deployment.md)）
- **[系统运行机制与高阶功能指南（内部运转全景、安全护栏、选择性 P/D、TP/DP/EP、漂移回测与扩容协同）](docs/architecture-and-advanced_zh.md)**（[English](docs/architecture-and-advanced.md)）
- **[配置文件与配置项完整参考手册](docs/configuration-reference_zh.md)**（[English](docs/configuration-reference.md)）
- **[开放接口、数据结构与二次开发文档](docs/api-reference_zh.md)**（[English](docs/api-reference.md)）
- **[全量真机基准测试与工程边界](docs/benchmarks_zh.md)**（[English](docs/benchmarks.md)）

---

## 1 分钟一键安装与上手

```bash
# 一键安装 Python 环境、llm-obj-ctl 运维命令与 epp-objective 网关二进制，并自动环境体检
./scripts/install.sh && source .venv/bin/activate

# 查看内置 10 份 GPU/模型标定档案
llm-obj-ctl profiles

# 3 个零 GPU 演示脚本（单卡多目标 / 4×A800 P-D 与短文直通 / 在线热切与哈希链审计）
python3 examples/quickstart_single_gpu.py
python3 examples/quickstart_4gpu_pd.py
python3 examples/quickstart_online_control.py
```

运行全量测试（Python + Go 竞态检测）：

```bash
pip install -e ".[all]"
python3 -m unittest discover -s . -p 'test_*.py' -v
PYTHONPATH=.:bench:sweep python3 -m unittest discover -s bench -p 'test_*.py' -v
PYTHONPATH=.:bench:sweep python3 -m unittest discover -s sweep -p 'test_*.py' -v
cd epp_plugins && go test -count=1 -race ./...
```

---

## 协议

本项目采用 [Apache License 2.0](LICENSE) 开源，不修改任何上游推理引擎或网关内核。
