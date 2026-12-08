"""在相邻归档日之间验证前一天锁定的建议，实测锚点单独核账。"""
from datetime import date, timedelta
import json
from pathlib import Path
from statistics import mean

from simulator.types import CapacityError
from spec.parser import number
from .advisor import Replay, advise, gain_pct
from .archive import load_day_archive
from .topology import DeployedTopology


def _rate(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return dict(hits=sum(values), total=len(values), rate=sum(values) / len(values) if values else None)


def _summary(rows):
    gains = [r["gain_error_pp"] for r in rows if r.get("gain_error_pp") is not None]
    errors = [r["primary_error_pct"] for r in rows if r.get("primary_error_pct") is not None]
    return dict(pairs=len(rows), slo_fulfillment=_rate(rows, "slo_met"), strict_fulfillment=_rate(rows, "strict_slo_met"),
                direction_hit=_rate(rows, "direction_hit"), mean_abs_primary_error_pct=mean(map(abs, errors)) if errors else None,
                degradation=_rate(rows, "degraded"), mean_gain_error_pp=mean(gains) if gains else None,
                mean_abs_gain_error_pp=mean(map(abs, gains)) if gains else None)


def _observed(summary, metric):
    if metric in summary:
        return summary[metric]
    for key in ("metrics", "observed"):
        if metric in summary.get(key, {}):
            return summary[key][metric]
    for cls, metrics in summary.get("classes", {}).items():
        if metric.startswith(cls + "_") and metric[len(cls) + 1:] in metrics:
            return metrics[metric[len(cls) + 1:]]
    raise ValueError(f"summary.json 缺少锚点指标 {metric}")


def validate_anchor(spec, anchor, requests, threshold):
    summary = anchor["summary"]
    if isinstance(summary, (str, Path)):
        summary = json.loads(Path(summary).read_text())
    top = DeployedTopology.from_dict(anchor["topology"]).flat()
    evaluation = Replay(spec, top, requests).evaluate(top)
    checks = []
    for metric in anchor.get("metrics", [spec.primary.metric]):
        actual = _observed(summary, metric)
        number(actual, metric)
        predicted = evaluation["metrics"][metric]
        error = None
        if predicted is not None and actual:
            error = 100 * (predicted - actual) / actual
        drift = predicted != actual if actual == 0 else error is None or abs(error) > threshold
        checks.append(dict(metric=metric, predicted=predicted, observed=actual,
                           error_pct=error, needs_recalibration=drift))
    return dict(topology_id=top.topology_id, checks=checks, needs_recalibration=any(c["needs_recalibration"] for c in checks))


def _holdout(replay, top):
    try:
        return replay.evaluate(top)
    except CapacityError as exc:
        failed = dict(primary_value=None, score=None, feasible=False, constraints=[], capacity_error=str(exc))
        return dict(raw=failed, strict=failed)


def backtest(spec, topology, days, *, min_gain_pct=3.0, anchors=None, regimes=None, recalibration_error_pct=15.0):
    number(recalibration_error_pct, "recalibration_error_pct")
    dates = sorted((Path(p) for p in days), key=lambda p: p.name)
    if len(dates) < 2:
        raise ValueError("days 至少需要连续两日归档")
    top = topology.flat()
    anchors, regimes = anchors or {}, regimes or {}
    rows, checks = [], {}
    for previous, following in zip(dates, dates[1:]):
        if date.fromisoformat(following.name) - date.fromisoformat(previous.name) != timedelta(days=1):
            raise ValueError("days 日期重复或不连续")
        advice = advise(spec, top, previous, min_gain_pct=min_gain_pct)
        # 先锁定 D_t 的决定，才读取 D_t+1。
        data, requests = load_day_archive(following, allow_dirty=True)
        group = "all"
        if regimes:
            group = "steady" if regimes[previous.name] == regimes[following.name] else "shift"
        row = dict(train_date=previous.name, test_date=following.name, group=group, action=advice["action"],
                   train_trace_sha256=advice["archive_sha256"], test_trace_sha256=data["files_sha256"]["replay_requests.jsonl"])
        rows.append(row)
        if data["dirty"]:
            row["skip_reason"] = "dirty_test_day"
            continue
        if not requests:
            row["skip_reason"] = "empty_test_day"
            continue
        if advice["action"] not in ("recommend_change", "keep_current"):
            row["skip_reason"] = advice["action"]
            continue
        replay = Replay(spec, top, requests)
        old = _holdout(replay, top)
        adopted = old
        predicted = advice["current_eval"]
        changed = advice["action"] == "recommend_change"
        if changed:
            recommended = DeployedTopology.from_dict(advice["recommended_topology"])
            adopted = _holdout(replay, recommended)
            predicted = advice["recommended_eval"]
            row["diff"] = advice["diff"]
        realized = gain_pct(old["raw"], adopted["raw"])
        predicted_gain = advice["gain_pct"] if changed else 0.
        delta = None
        if predicted_gain is not None and realized is not None:
            delta = realized - predicted_gain
        direction = None
        if changed and predicted_gain not in (None, 0) and realized is not None:
            direction = predicted_gain * realized > 0
        expected = predicted["raw"]["primary_value"]
        actual = adopted["raw"]["primary_value"]
        error = 100 * (expected - actual) / actual if actual and expected is not None else None
        row.update(old=old["strict"], adopted=adopted["strict"], predicted_primary=expected, primary_error_pct=error,
                   predicted_gain_pct=predicted_gain, realized_gain_pct=realized, gain_error_pp=delta,
                   slo_met=adopted["raw"]["feasible"], strict_slo_met=adopted["strict"]["feasible"], direction_hit=direction,
                   degraded=realized < 0 if changed and realized is not None else None)
    paths = {p.name: p for p in dates}
    for day, anchor in anchors.items():
        if day not in paths:
            raise ValueError(f"anchors.date 没有对应归档：{day}")
        _, requests = load_day_archive(paths[day])
        checks[day] = validate_anchor(spec, anchor, requests, recalibration_error_pct)
    return dict(primary=spec.primary.metric, pairs=rows, summary=_summary(rows),
                by_regime={g: _summary([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})},
                anchors=checks, recalibration_error_pct=recalibration_error_pct,
                needs_recalibration=any(a["needs_recalibration"] for a in checks.values()))
