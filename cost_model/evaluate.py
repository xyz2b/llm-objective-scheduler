"""按每份 trace 排除空步和第一个非空步。百分数以 0–100 刻度报告。"""
from itertools import chain

import numpy as np

from observer.schema import finite


def valid_steps(trace):
    first = True
    for row in trace:
        if not row["num_scheduled_tokens"]:
            continue
        if not finite(row["step_duration_ms"]) or row["step_duration_ms"] <= 0:
            raise ValueError("非空步耗时必须为正且有限")
        if first:
            first = False
            continue
        yield row


def metrics(actual, predicted):
    t, pred = (np.asarray(v, dtype=float) for v in (actual, predicted))
    if (t.ndim != 1 or t.shape != pred.shape or not np.all(np.isfinite(t) & (t > 0))
            or not np.all(np.isfinite(pred) & (pred >= 0))):
        raise ValueError("评估须逐步对齐，真值为正，预测非负且有限")
    if not t.size:
        return {"steps": 0, **dict.fromkeys(("mape_pct", "mdape_pct", "wape_pct", "mae_ms",
                                             "p90_ape_pct", "total_bias_pct"))}
    delta = pred - t
    err = np.abs(delta)
    ape = 100 * err / t
    return dict(steps=t.size, mape_pct=float(ape.mean()), mdape_pct=float(np.median(ape)),
                wape_pct=float(100 * err.sum() / t.sum()), mae_ms=float(err.mean()),
                p90_ape_pct=float(np.percentile(ape, 90)), total_bias_pct=float(100 * delta.sum() / t.sum()))


def evaluate(model, *traces):
    rows = list(chain.from_iterable(valid_steps(trace) for trace in traces))
    actual = np.array([r["step_duration_ms"] for r in rows])
    predicted = np.array(model.predict_trace(rows))
    prefill = np.array([r["num_prefill_tokens"] > 0 for r in rows], dtype=bool)
    return {name: metrics(actual[mask], predicted[mask]) for name, mask in
            (("all", slice(None)), ("pure_decode", ~prefill), ("with_prefill", prefill))}
