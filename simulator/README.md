# 单卡离线推理回放

从项目目录 `llm-objective-scheduler/` 执行。核心入口只需要已有的 NumPy、aiohttp 和本项目的 bench、cost_model 模块。回放不启动 vLLM。画图另用 Matplotlib；从原始消息重建分词索引时使用 tokenizers 和 Jinja2。

## 调用

```python
from simulator import EngineConfig, RequestSpec, simulate
from cost_model.model import CostModel

predictor = CostModel.load("cost_model/results/2026-11-27_stage3/cloud/analysis/qwen3_32b.json")
requests = [RequestSpec("one", 0.25, 256, 64, req_class="short")]
config = EngineConfig(2048, 64, 1888, enable_prefix_caching=True,
                      decode_capture_limit=64, prefill_capture_limit=128, async_scheduling=True)
result = simulate(requests, config, predictor, record_steps=True)
print(result.summary["ttft_ms_p99"], result.summary["output_tokens_s"])
```

`arrival_s` 从测量窗口开始计秒，可乱序输入，同刻按输入次序打破平局。每条请求至少一个输入和一个输出 token，ID 唯一。输出长度决定停止位置。相同输入可反复调用、并发调用或替换策略。记录按输入顺序返回，`sim_wall_ms` 是本机耗时。关闭 `record_steps` 后仍保留 bench 所需的逐 token 时刻。

- **引擎与模型**　传入任何实现 `predict_step(BatchSpec) -> 毫秒` 的对象。块长度包含本步新增 token，Prefill chunk 使用从零开始的逻辑位置。图捕获上限取服务的启动配置。校准器逐次读取实际日志；手工构造配置时应显式传入。单步串行是 API 的默认教学模式，归档实验使用 `async_scheduling=True` 以提前一轮排批。
- **块池**　`kv_blocks` 含保留块。稠密模型用 `block_size`，本次混合架构设置 `architecture="hybrid", hybrid_align_tokens=576`，对应一个 Attention 组和三个活动状态组。长 prompt 在结束块内可保存对齐检查点。该组数来自 Qwen3.5-4B 启动快照。
- **前缀输入**　`block_hashes` 的每项标识从首块到该完整块的整段前缀，包含盐。未提供的尾部按请求隔离。简单合成场景可用 `prefix_tokens` 表示多条请求共同拥有的首段。命中从当前块池逐块查询，同一盐可在驱逐后失去命中。抢占重调度时用 prompt 加已交付输出的长度恢复，历史首字和客户端已收到的 token 都保留。
- **队列策略**　`POLICY_REGISTRY` 收录 `fcfs / sjf / aging / slack / vtc`。新增策略实现 `select_next(waiting, now_s, context)` 和可选的 `on_arrival(request, context)`、`on_step_finished(step_allocations)`。新请求进入 waiting 前可读取 waiting、running 两个队列，VTC 据此抬升空闲租户计数。步后参数为按请求列出的三元组（内部请求、实际 Prefill token 数、实际 Decode token 数）。`slo_ttft_ms` 供 Slack 排序使用，`slo_e2e_ms` 是预留的请求元数据。策略比较的联合 SLO 使用 bench 的 1000/50 ms。

## 离线复现

```sh
python -m simulator.calibrate
python -m simulator.compare_policies
python -m unittest -v simulator.test_simulator
```

阶段 4B 使用相同校准入口和 v2 模型。从训练到报表可在 CPU 上依次执行以下命令。

```sh
out=simulator/results/2026-12-03_stage4b
python -m cost_model.stage4b "$out"
python -m simulator.calibrate --model-version 2 --out "$out"
python -m simulator.compare_policies --model-version 2 --out "$out"
python -m simulator.stage4b_review "$out"
```

两个实验支持 `--out DIR`，默认使用执行日期目录。校准默认校验阶段 2 原始输入的 SHA-256，读取冻结的共享块索引。若需从模板重新分词，执行 `python -m simulator.calibrate --tokenizer "$QWEN32_TOKENIZER"`。该目录的 tokenizer.json 与 tokenizer_config.json 必须匹配阶段 1 的 SHA-256。索引只保留在多条输入中出现的链式块 ID，独有后缀按请求 ID 和块序号重建，因此同样支持抢占恢复与真实驱逐。

含原有四个模块的全部回归可用下面的命令运行。提供阶段 1 分词器会同时启用原有的四个可选分词测试。

```sh
PYTHONPATH=.:bench:sweep QWEN32_TOKENIZER="$QWEN32_TOKENIZER" python -m unittest -v \
  bench.test_benchmark sweep.test_sweep observer.test_observer cost_model.test_cost_model simulator.test_simulator
```

## 结果口径

TTFT、ITL、TPOT、goodput 与吞吐直接取 `bench.benchmark.summarize`。ITL 对所有相邻 token 间隔取分位数。分组吞吐也以整场时长为分母。回放结束时刻包含首个到达前的空闲和最后的排空，限时发送实验还等待发送窗口结束。空输入且零时长的场次返回 0 吞吐、空分位数。

`computed_tokens_lost` 记录抢占重置时的计算位置之和；`recomputed_tokens_total` 统计真正重叠的再次计算；`recovered_tokens` 单列恢复时的命中量。面向新请求的缓存计数器排除恢复查询，关闭缓存时命中率为空。步表保留有计算的迭代，KV 峰值逐步采样，阶段 1 的 Prometheus 实测峰值约每秒采样一次。

逐档数据、五策略明细和校准门槛见[阶段 4 报告](../reports/stage4_模拟器校准与策略对比报告.md)。
