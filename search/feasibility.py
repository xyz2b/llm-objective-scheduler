"""诊断以当前请求流和已模拟网格为边界。"""
from math import inf


def relative_slack(c):
    value = c["relative_slack"]
    if value is not None:
        return value
    return inf if c["slack"] is not None and c["slack"] > 0 else -inf


def candidate_params(row):
    return row["params"] | {k: row[k] for k in ("scorer_profile", "shed_profile") if k in row}


def pareto(rows, metric, upper):
    """在主目标和指定约束的二维平面上保留非支配点，相同坐标合并。"""
    groups = {}
    for row in rows:
        if row["strict"]["score"] is None or row["metrics"][metric] is None:
            continue
        key = (row["strict"]["score"], row["metrics"][metric], row["strict"]["primary_value"])
        groups.setdefault(key, []).append(candidate_params(row))
    result = []
    best = -inf
    for (score, value, primary), configs in sorted(groups.items(), key=lambda x: (
            -x[0][0], x[0][1] if upper else -x[0][1])):
        quality = -value if upper else value
        if quality > best:
            result.append(dict(score=score, primary_value=primary, constraint_value=value, configs=configs))
            best = quality
    return result


def diagnose(rows, spec):
    if not spec.constraints:
        return dict(extrema=[], closest=[], tight_constraint_index=None, pareto=[])
    extrema = []
    for i, c in enumerate(spec.constraints):
        checks = [r["strict"]["constraints"][i] for r in rows]
        best = max(checks, key=lambda x: -inf if x["slack"] is None else x["slack"])
        extrema.append(best)
    tight = min(range(len(extrema)), key=lambda i: relative_slack(extrema[i]))
    def severity(row):
        checks = row["strict"]["constraints"]
        return (max(0., -min(map(relative_slack, checks))), sum(not c["passed"] for c in checks),
                -row["strict"]["score"] if row["strict"]["score"] is not None else inf)
    closest = []
    for r in sorted(rows, key=severity)[:3]:
        violation = severity(r)[0]
        closest.append(dict(params=candidate_params(r), max_relative_violation=violation if violation != inf else None,
                            constraints=r["strict"]["constraints"]))
    c = spec.constraints[tight]
    return dict(extrema=extrema, closest=closest, tight_constraint_index=tight,
                pareto=pareto(rows, c.metric, c.op.startswith("<")))
