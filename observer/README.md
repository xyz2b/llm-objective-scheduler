# 阶段 2B 迭代观测器

本组件为单卡 Qwen3-32B 采集每轮调度与完成时刻，按请求 ID 和 Unix 时间与客户端逐 token 记录对齐。完整结论见[阶段 2B 实测报告](../reports/stage2_引擎观测与实验报告.md)。源码索引与实验数据按执行日期归档。

## 运行离线测试

在项目根目录 `llm-objective-scheduler/` 执行。客户端和绘图沿用阶段 0 的 aiohttp、Matplotlib。复核冻结数据还使用阶段 1 的 tokenizers、Jinja2 以及相同哈希的 Qwen3-32B 分词器。

```sh
QWEN32_TOKENIZER=/tmp/stage1-qwen32b /tmp/stage1-sweep-venv/bin/python -m unittest -v observer.test_observer
```

分词器环境变量启用逐字节重建、100 个真实业务样本的完整模板分词检查。测试用 mock 调度器生成交错在途输出、抢占快照、同帧多个 token、带排队的长短请求，再生成并解码三种 PNG。模拟结果只写入临时目录。项目的本地测试记录位于 [阶段 2B 结果目录](results/2026-11-24_stage2/local_tests.txt)。

## 服务端接入与 trace

云端 0.34.0 的默认异步类为 `AsyncScheduler`。插件直接继承它，初始化时检查实际异步开关并打印继承链。父类 `schedule` 返回时 computed 已加入本轮配额，减去该配额得到含缓存命中的调度前位置。通过 `_preempt_request`、`_free_request` 记录真实释放，通过 `update_from_output` 配对同一调度输出。文件哈希、方法签名和行号见[实际安装源码索引](results/2026-11-24_stage2/vllm_0.34.0_source_map.md)。

在服务进程的 `PYTHONPATH` 中加入项目根目录，用环境变量 `OBSERVER_ITERATIONS` 指向该次启动的全新 JSONL 文件，在原启动命令中加 `--scheduler-cls observer.plugin.ObserverScheduler`。一次启动可顺序运行多个测点。256 KiB 文件缓冲、每 128 步刷新、正常退出时关闭。每份原始 trace 仅有一个写入进程，以独占创建保护既有文件。先正常排空并关闭，再校验完整性。

| 迭代字段 | 观测口径 |
| --- | --- |
| `step_id`、`ts_wall_s`、`ts_mono_s` | 从 0 递增，在同一调度输出完成回调采 Unix 秒、单调秒。步号连续性在切分测点前检查。 |
| `step_duration_ms`、`schedule_ms` | 完成时刻减去「本步调度开始、上步完成」的较晚者。首步从自身开始算，剔除引擎空闲和在途重叠。后者为调度调用包围时间，含采集快照。两者均在 CPU 端观测。 |
| `num_running_reqs`、`num_waiting_reqs`、`num_scheduled_reqs` | 调度决策后的运行数、等待数和实际获配请求数。等待包含引擎中所有等待队列。 |
| `num_prefill_reqs`、`num_decode_reqs`、`num_prefill_tokens`、`num_decode_tokens`、`num_scheduled_tokens` | 按本轮前向开始前的有效 computed（含本轮复用的前缀）与 prompt 长度分类。跨 prompt 边界时依位置拆 token，请求只计一次。 |
| `kv_tokens_sum`、`kv_tokens_max` | 对本轮获配请求的上下文长度求和、取最大值。单条长度为有效 computed 加本轮获配 token，包括当前 query。Sarathi 测点还用 `prefill_chunks` 记录每个 prompt 的本轮起点和块内计算量。 |
| `kv_blocks_used`、`kv_blocks_total`、`kv_usage_perc` | 记录同一时点、同一容量口径的块数；比例取 0–1。`kv_blocks_total` 对应可用容量，`kv_blocks_physical` 同时记录含 null block 的物理容量。 |
| `prefix_cached_tokens_admitted`、`finished_reqs_count` | 首次准入命中的 prompt token 之和、本轮结束释放的请求数。抢占恢复单独核算。后续服务启动还在 `resumptions` 中记录每次恢复命中的上下文长度。 |
| `preempted_reqs` | 每个受害请求的 `req_id`、重置前 `computed_tokens_lost`、实际 `freed_blocks`。以空闲块增量核实共享块。抢占实验还记录事件 epoch 及在途 token 数。 |
| `decode_req_ids`、`admissions` | 使用可与回放请求关联的 ID。首次准入事件含 `req_id`、`admitted_s` 和可用时的服务端 `enqueued_s`，后两项均为 epoch。 |
| `recomputed_tokens` | 已抢占请求恢复后，本轮真正重算的位置数。按请求保存丢失上下文的最高位置，以有效 computed 和调度量求交。请求结束时释放记录。 |

客户端与引擎在同一实例执行。客户端继续保存原始 SSE 记录和同档 `summary.csv`。统一请求视图用 `epoch_at_zero + send_s` 作为实际发送时间 `arrival_s`，保留首 token、末尾、逐 token 的 epoch 和请求指标。TPOT 沿用阶段 1 的「收到结束帧时间减首 token 时间」口径。服务端排队时间使用首次准入减入队；客户端发送至准入包含传输和接入，另列为 `send_to_admit_ms`。缺少事件时保留空值。

## 实验输入与启动次序

`datasets/prefix_bench.jsonl` 有四组各 60 条的请求。每条按 32B 完整模板计数为 4096 token，输出固定 64。按 64 token/块，组内后续请求理论上可复用 0、2048、3264、3840 个 token。首条冷启动的可复用数为 0。理论率按此前输入中相同的完整块计算，分母含全部请求。实际命中还受缓存淘汰、到达顺序和在途计算影响。云端须复核实际块大小、输入 usage 和输出长度。

```sh
python -m observer.workloads prefix "$QWEN32_TOKENIZER" /tmp/rebuilt-prefix.jsonl
python -m observer.workloads prepare mixed gate-observed /tmp/gate-mixed.jsonl
python -m observer.workloads prepare 80 cache-on /tmp/prefix80-on.jsonl
python -m observer.workloads prepare minecraft cache-on /tmp/minecraft-on.jsonl --tokenizer "$QWEN32_TOKENIZER"
```

每轮回放使用独立的 run 名。常规负载每请求一个盐，前缀实验每档一个盐，使用 `--dataset-order`，让 bench 保留生成器写入的盐和请求 ID。`python -m observer.run_case` 会先单独回放 3 条预热并使用独立 ID 和盐，随后正式测点传 `--warmup 0`。真实业务先筛选阶段 0 的本地来源模型，再取原序前 100 条，保留消息和工具，重新用 32B 工具模板计算理论复用量。两组缓存开关使用相同提示、顺序、到达种子与输出长度。

| 实验 | 模型配置（token 预算 / 并发） | 流量 |
| --- | --- | --- |
| 开销门禁 | Qwen3-32B，8192/1024，原版与插件 | mixed 4 req/s，各 150 条 |
| Sarathi | 512、1024、2048、8192 / 64 | mixed 4 req/s，各 200 条 |
| 抢占复现及压力 | 8192/32、8192/64；8192/256 | long 0.9 req/s，各 150 条；stress 4096/512，先以 1.5 req/s 回放 90 条 |
| 前缀命中 | 8192/1024，缓存开启、关闭 | 四档合成加真实业务。1.5 req/s 开缓存试跑后，正式开关对照选 1.0 req/s |

所有启动固定 `--max-model-len 32768`，按配置合并测点。8192/64 同服运行混合及全长；8192/1024 的插件门禁与缓存开启可复用服务。先确认异步调度实际生效、相同配置下吞吐和 TTFT/ITL P50 偏差各 ≤5%，列出两个 P99 偏差。还需对齐逐 token ITL 和含 decode 的完成间隔，核实请求 ID、窗口覆盖率、分位数差和尾部样本，再开始靶向实验。

## 分析与绘图

以下路径是测点目录的示例名称。每份服务端原始 trace 可包含预热或连续测点。分析器按配对客户端的 epoch 窗口裁剪，在新目录输出 `iterations.jsonl`、统一 `requests.jsonl`、逐 token 的 `itl.jsonl` 及 `analysis.json`。也可在客户端参数处传入原始请求 JSONL 的文件名，同目录须有对应速率的汇总和指标文件。

```sh
python -m observer.analyze overhead raw/baseline raw/observed --rate 4.0
python -m observer.analyze run raw/b512 service/b512/iterations.jsonl analysis/b512 --rate 4.0 --dataset inputs/mixed.jsonl
python -m observer.plot sarathi analysis/b512 analysis/b8192 --out figures
python -m observer.plot preemption analysis/seq32 analysis/seq64 analysis/stress --out figures
python -m observer.plot prefix analysis/prefix --out figures
python -m observer.study observer/results/2026-11-24_stage2 /tmp/stage2-rebuilt
```

- Sarathi 在短请求中选与整档 P99 最接近的可对齐 ITL，画其周围 18 秒，显示长请求发送和服务端首次准入标记，标注窗口内最长的已配对短请求 ITL。两个预算的纵轴同尺度。`itl.jsonl` 同时保存与该请求 decode 交叠最久的步，以及按时间交叠最久的步（`wall_step_id`）；后者可揭示 decoder 在整轮 prefill 中没有获配的情况。检查交叠毫秒数，低覆盖或仅靠时间匹配的结果需结合邻步解释。零 ITL 保留在客户端分布中。
- 抢占统计包含次数、受影响请求数、每个受害者被抢占次数的分布、丢失 token 总数及其占全部处理 token 的比重。实际重算按恢复时的位置另计。每步按实际重算 token 占该步 token 的比例摊派步数与完成间隔，所得 GPU 时间占比是近似值。该估计假定步内单位 token 成本相同，混合 prefill/decode 时会有偏差。
- 前缀图读取 `analysis/prefix/{off,on}-{0,50,80,95,minecraft}`。指标取同一测点的首末计数器差，输出理论复用、命中/查询比、准入命中/输入 token 比、开关之间的 prefill 差及延迟、吞吐变化。关闭缓存、查询数为零时命中率留空。传入实际回放数据集可计算含冷首条的理论率。附表 `prefix_cache_comparison.json` 保存原始精度。

实测资料归入 `observer/results/<日期>_stage2/`。完成云端回放后先正常收尾、拉回原始记录与日志并逐文件核对 SHA-256，随后通知关机。最终报告在 `reports/stage2_引擎观测与实验报告.md` 记录实测、估算、仍待解释的现象及按 ¥6.38/小时折算的费用。
