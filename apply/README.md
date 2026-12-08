# 单卡服务下发与热门禁

从项目根目录执行。本地预演只读取推荐并打印命令、相对原版默认值的 diff 和校验结果。

```sh
python -m apply.cli "$rec" --dry-run
python -m apply.cli "$rec" --dry-run --baseline
```

真实部署使用既有数据盘 vLLM 0.34.0 虚拟环境。在用户确认开机后，使用同一解释器运行下列入口。单次部署需要全新审计目录，成功后服务保持就绪。自定义调度策略与未通过安全余量的推荐会在停服务前被拒绝。基线可通过显式 `--baseline` 单独下发。

```sh
python -m apply.cli "$rec" --out "$new_engine_dir"
python -m apply.validate "$smooth_rec" "$interactive_rec" "$batch_rec" --out "$new_cloud_dir"
```

验证器持有与 sweep 共用的实验锁，用原有服务管理器停止旧进程、等待显存释放，再等卡温严格低于档案的冷却温度（内置档案为 60°C）。冷却上限 90 秒。服务通过健康检查后，核对启动参数、上下文、图捕获上限、KV 块数和块大小、注意力后端，写入 deployment.json。实际 KV 块数小于候选估算或后端不符会终止下发并保留失败记录。

三个目标共用冻结请求序列和种子。验证器核对数据 SHA-256，按参数分组启停服务，同速率、同条数的默认基线复用。每场独立加盐并隔离预热，bench 复核成功数、输入输出 token、逐请求计时与指标汇总。每秒采集 GPU 数据。利用率 ≥ 80% 的采样中，最高温度达到档案上限或低频样本数超过档案限额就触发热门禁。两份内置档案的阈值分别为 85°C、2100 MHz、3 个样本。冷却后只复跑一次，保留两次数据。再次触发会留下 excluded.json 并继续其余测点。缺失繁忙样本或采样损坏会报错。

真实运行目录中保留每份 recommendation.json、服务日志、deployment.json、压测命令、requests.jsonl、gpu.csv 和 thermal.json。measurements.json 仅收录通过门禁的场次及原始 SLO 评估。源码前后清单覆盖数据盘虚拟环境下所有 .py。返回本地后进入回传目录运行 `shasum -a 256 -c SHA256SUMS`，核对 source_audit.json 的 changed 为空，再通知关机。SSH 连接信息仅在当次连接中提供，禁用 agent 转发。

自定义档案、数据集和标定命令见[换卡或换模型三步指南](../cost_model/README.md)。
