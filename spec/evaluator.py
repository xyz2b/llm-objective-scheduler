"""使用同一套目标口径评估模拟或实测结果。"""
import operator
from dataclasses import asdict
from decimal import Decimal
from math import isfinite

OPS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt}


def measured(metrics, key):
    value = metrics.get(key)
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError(f"缺少有效指标 {key}，请检查负载、样本类别和输出长度")
    return value


def evaluate_metrics(metrics, spec, *, apply_margin=False, allow_missing_samples=False):
    def value_for(key):
        # 集群候选没有成功延迟样本时，保留 null 并判失败，不能把缺测当成零延迟。
        if (allow_missing_samples and key in metrics and metrics[key] is None
                and key.endswith(("_ms_p50", "_ms_p99", "prefix_cache_hit_rate"))):
            return None
        return measured(metrics, key)
    primary = value_for(spec.primary.metric)
    checks = []
    for c in spec.constraints:
        upper = c.op.startswith("<")
        m = c.safety_margin if apply_margin else 0
        # 十进制 SLO 边界只舍入一次，例如 100 增加 10% 后应允许 110。
        margin = Decimal(str(m))
        limit = float(Decimal(str(c.threshold)) * (1 - margin if upper else 1 + margin))
        if not isfinite(limit):
            raise ValueError("加余量后的阈值超出有限范围")
        value = value_for(c.metric)
        if value is None:
            checks.append(asdict(c) | dict(value=None, limit=limit, passed=False, slack=None,
                                           relative_slack=None, relative_violation=None))
            continue
        slack = limit - value if upper else value - limit
        # 零阈值的非零偏差没有有限相对值，JSON 用 null，绝对余量仍可比较。
        relative = slack / limit if limit else (0.0 if slack == 0 else None)
        checks.append(asdict(c) | dict(value=value, limit=limit, passed=OPS[c.op](value, limit),
                                      slack=slack, relative_slack=relative,
                                      relative_violation=(0.0 if slack >= 0 else
                                                          -relative if relative is not None else None)))
    score = -primary if primary is not None and spec.primary.direction == "minimize" else primary
    return dict(primary_value=primary, score=score,
                feasible=primary is not None and all(c["passed"] for c in checks), constraints=checks)
