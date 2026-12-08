# 目标声明与评估

四个可执行示例在 [examples](examples/)。配置使用 JSON。必填字段是名称、说明、负载、主目标。模型默认 `qwen3-32b`。约束可为空。解析器和评估器只用 Python 标准库。

| 字段 | 填写方式 |
|---|---|
| `primary` | `metric` 和 `direction`，方向可取 `maximize` 或 `minimize` |
| `constraints` | 每条含 `metric`、`op`、非负 `threshold`。支持严格和非严格的上界、下界 |
| `safety_margin` | 每条约束可覆盖 `default_safety_margin`，默认 0，范围为 [0, 1)。筛查上界乘 1−m，下界乘 1+m |
| `workload` | 内置混合流量使用 `{"name":"mixed","rate":4,"count":250}`。也可写 `{"trace":"requests.jsonl"}`，路径相对目标文件 |
| `search_space` | 可覆盖预算列表 `max_num_batched_tokens`、并发列表 `max_num_seqs`、策略列表 `policies` 和开关 `deployable_only` |

可选指标为 `requests_s`、`output_tokens_s`、`goodput_rps`、`ttft_ms_p50`、`ttft_ms_p99`、`tbt_ms_p50`、`tbt_ms_p99`、`tpot_ms_p99`、`e2e_ms_p99`、`short_ttft_ms_p99` 和 `short_tbt_ms_p99`。TBT 表示逐 token 间隔 ITL。Goodput 沿用 bench 定义，同时满足 TTFT ≤ 1000 ms 和 TPOT ≤ 50 ms 的请求数除以测量秒数。

`evaluate_metrics(metrics, spec, apply_margin=False)` 返回主目标实值、越大越好的 `score`、综合 `feasible` 与逐条结果。正 `slack` 表示还有余量，负值表示缺口。相对余量以本次生效的阈值为分母。零阈值上的非零偏差用 JSON null 表示无有限比值。严格不等式在边界处判违约，此时缺口为零。缺失或非有限的指标会报出指标名。
