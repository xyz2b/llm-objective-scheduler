# 单卡目标驱动搜索

在项目根目录运行，Python 环境与阶段 4 相同。

```sh
python -m search.cli spec/examples/obj1_smooth_chat.json
python -m search.cli spec/examples/obj4_infeasible_demo.json --no-deployable-only
```

默认每个目标搜索 5 档预算 × 5 档并发，另算档案基线（两份内置档案均为 8192/1024）。研究模式会遍历五种 waiting 策略。预算小于序列数的交叉点列入 `excluded`。超出硬件标定范围的输入会报错。`--top-k` 默认 3，包括推荐本身。结果写入日期目录下各目标的 `deployable/` 或 `research/`，可用 `--out` 指定另一目录。

库入口为 `search.grid.search(spec, requests, predictor=None, hardware=None, *, profile=None)`。32B 的默认成本模型与阶段 4B hinge-only 原件逐字节一致。硬件表来自环境档案，重复档取最小实测块数。未实测的组合借用预算和序列数均覆盖该组合、对数距离最近的实测档，等距取较小容量。捕获上限按归档上限、目标序列数和预算裁剪到支持档位。每点记录来源配置、引擎归档名及是否精确命中。估算会随实机启动核对。

混合流量取冻结 mixed.jsonl 原序前 N 条，沿用阶段 4 的泊松到达，随机种子 207，对应 bench 的 `--seed 206 --dataset-order`。外部 JSONL 每行使用模拟器 RequestSpec 字段，必填 `req_id`、`arrival_s`、`input_tokens` 和 `output_tokens`。短请求分组指标需要 `req_class="short"`。使用预分词的块链时，`block_hashes` 各项应是可哈希的字符串或整数。

原始达标与带余量达标分别记录，只有后者进入推荐。先按主目标取剩余候选中的最佳值，以该值绝对值的 1% 为一档。档内依次优先较低 TTFT P99、较大最差相对约束余量、较低 ITL P99、较优主目标、FCFS、较小并发与预算。分档始终以档首为锚点。

空可行集会输出各约束单独可达的最佳值、最大相对违约最小的三组，以及主目标和最紧约束的非支配点。最紧约束取单项最佳相对余量最小者，相同坐标合并并保留对应配置。这些边界仅适用于本次输入、模拟器和搜索空间。

真机材料回传后，`python -m reports.stage5_plots CLOUD_DIR --out STAGE5_DIR` 核验逐文件哈希、环境源码、测点身份和原始 GPU 温频，再输出两张对照图。不同到达率分别绘制帕累托前沿。

搜索支持 `--profile` 和 `--dataset`。新环境的标定和下发见[三步上线指南](../cost_model/README.md)。
