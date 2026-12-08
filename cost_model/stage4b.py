"""用阶段 3 的训练划分生成 v2，再打开留出集做评估。CPU 离线运行。"""
import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from sweep.results import csv_file, json_file
from .baseline import ARCHIVE, HOLDOUT, ROOT, load_archive
from .evaluate import evaluate, metrics, valid_steps
from .features import features
from .model import CostModel, fit_coefficients, matrix
from .stage3_analysis import calibration, chunk_slope, constrained_fit, dense_training, tagged

CLOUD = ROOT / "cost_model/results/2026-11-27_stage3/cloud"
MIX = "prefill_or_mixed"
AREA = "prefill_attn_area"


def dense_fit(train, old, slope):
    # 只留出阶段 2B 训练场次。独立微基准（含 C-chunks）始终在训练侧。
    rows, y, groups = [], [], []
    for name, trace in train.items():
        for row in valid_steps(trace):
            f = features(row)
            if f["path"] == MIX:
                chunks = row.get("prefill_chunks")
                if chunks is None:
                    history = (f["kv_tokens_sum"] - f["num_scheduled_tokens"]) / f["num_active_seqs"]
                    f["decode_kv"] = history*f["num_decode_reqs"] + f["num_decode_tokens"]
                else:
                    f["decode_kv"] = f["kv_tokens_sum"] - sum(c["start"] + c["tokens"] for c in chunks)
                rows.append(f)
                y.append(row["step_duration_ms"])
                groups.append(name)
    groups, y = np.array(groups), np.array(y)
    folds = sorted(set(groups) - {"dense8192", "dense2048", "refine8192"})
    base_terms = [k for k in old.terms[MIX] if k != AREA]
    area = np.array([f[AREA] for f in rows])
    pt = np.array([f["num_prefill_tokens"] for f in rows])
    scores, candidates = [], {}
    def trial(ridge, extra=None):
        terms = list(base_terms)
        x = matrix(rows, terms)
        if ridge:
            terms.append("prefill_above_ridge")
            x = np.column_stack((x, np.maximum(0, pt - ridge)))
        if extra:
            terms.append(extra)
            x = np.column_stack((x, [f[extra] for f in rows]))

        # 单请求 C-chunks 微基准中，最长 KV 和 KV 总量随历史等量增长。
        adjustments = [(k, 2048) for k in terms if k in ("kv_tokens_sum", "kv_tokens_max")]

        def fit(mask):
            return constrained_fit(terms, x[mask], y[mask], AREA, area[mask], slope,
                                   adjustments)
        errors, total = 0., 0.
        for fold in folds:
            held = groups == fold
            coefs = fit(~held)
            pred = x[held] @ [coefs[k] for k in terms] + coefs[AREA] * area[held]
            errors += abs(pred - y[held]).sum()
            total += y[held].sum()
        return dict(ridge=ridge, folds=len(folds), pooled_cv_wape_pct=100*errors/total), fit(slice(None))

    for ridge in (None, 256, 512, 768, 1024):
        score, candidates[ridge] = trial(ridge)
        scores.append(score)
    best = min(scores, key=lambda r: r["pooled_cv_wape_pct"])["ridge"]
    hinge = CostModel("padded_tokens", False, prefill_ridge=best)
    hinge.coefficients = {"pure_decode": old.coefficients["pure_decode"], MIX: candidates[best]}
    dense, ablations = hinge, []
    base_score = min(r["pooled_cv_wape_pct"] for r in scores)
    for term in ("num_prefill_reqs", "decode_kv", "kv_tokens_max"):
        score, coefs = trial(best, term)
        ablations.append(dict(**score, extra_term=term, coefficient=coefs[term]))
        if term == "kv_tokens_max" and score["pooled_cv_wape_pct"] < base_score:
            dense = CostModel("padded_tokens", False, prefill_ridge=best, mixed_include_max=True)
            dense.coefficients = {"pure_decode": old.coefficients["pure_decode"], MIX: coefs}
    return dense, hinge, scores, ablations


def windows(trace):
    """每个有效步只出现一次。相邻 Decode + 连续 Prefill 构成一个守恒窗口。"""
    window = []
    for r in valid_steps(trace):
        if window and (not r["num_prefill_tokens"] or r["step_id"] != window[-1]["step_id"] + 1):
            yield window
            window = []
        window.append(r)
    if window:
        yield window


def fit_hybrid(old, traces):
    model = CostModel(architecture="hybrid")
    terms = model.terms[MIX]
    x, y, offsets = [], [], []
    for trace in traces:
        for window in windows(trace):
            batch = [features(r) for r in window]
            mixed = [f for f in batch if f["path"] == MIX]
            if mixed:
                x.append(matrix(mixed, terms).sum(axis=0))
                y.append(sum(r["step_duration_ms"] for r in window))
                offsets.append(sum(old.predict_step(r) for f,r in zip(batch,window)
                                   if f["path"] == "pure_decode"))
    coef = fit_coefficients(np.array(x), np.array(y), offset=np.array(offsets))
    model.coefficients = {"pure_decode": old.coefficients["pure_decode"],
                          MIX: dict(zip(terms, map(float, coef), strict=True))}
    return model


def describe(values):
    return dict(zip(("min","p25","p50","p75","p95","max"),
                    np.percentile(values, (0,25,50,75,95,100)).tolist(), strict=True))


def hybrid_evidence(name, trace, versions):
    actual, pred = [], {v: [] for v in versions}
    by_window = []
    for w in windows(trace):
        actual.append(sum(r["step_duration_ms"] for r in w))
        for v,m in versions.items():
            pred[v].append(sum(m.predict_trace(w)))
        if any(r["num_prefill_tokens"] for r in w):
            decode_ms = sum(versions["v1"].predict_step(r) for r in w if features(r)["path"] == "pure_decode")
            by_window.append(dict(trace=name, first=w[0]["step_id"], last=w[-1]["step_id"],
                            prefill_tokens=sum(r["num_prefill_tokens"] for r in w),
                            steps=len(w), measured_ms=actual[-1], frozen_decode_ms=decode_ms,
                            inferred_mixed_ms=actual[-1]-decode_ms,
                            **{v+"_ms": p[-1] for v,p in pred.items()}))
    stats = {}
    for v,m in versions.items():
        stats[v] = dict(rows=evaluate(m, trace), all_windows=metrics(actual, pred[v]),
                        prefill_windows=metrics([w["measured_ms"] for w in by_window],
                                               [w[v+"_ms"] for w in by_window]))
    pairs = [(a,b) for a,b in pairwise(trace) if b["num_prefill_tokens"] and
             a["num_scheduled_tokens"] and not a["num_prefill_tokens"] and b["step_id"]==a["step_id"]+1]
    distributions = {}
    for size in sorted({b["num_prefill_tokens"] for _,b in pairs}):
        a,b = np.array([(a["step_duration_ms"], b["step_duration_ms"]) for a,b in pairs
                        if b["num_prefill_tokens"] == size]).T
        distributions[size] = dict(n=len(a), preceding_decode_ms=describe(a), prefill_ms=describe(b),
                                   pair_total_ms=describe(a+b))
    return dict(scores=stats, adjacent_pairs=distributions), by_window


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    archive, _ = load_archive(ARCHIVE)
    train = dense_training(archive, CLOUD)
    models = CLOUD / "analysis"
    old = CostModel.load(models / "qwen3_32b.json")
    slope = chunk_slope(CLOUD)
    dense, hinge, cv, ablations = dense_fit(train, old, slope)
    hinge.save(out / "qwen3_32b_hinge_only.json", version=2)
    dense.save(models / "qwen3_32b_v2.json", version=2)
    dense = CostModel.load(models / "qwen3_32b_v2.json")
    micro = calibration(CLOUD, "hybrid32768", [*CLOUD.glob("hybrid32768-warm/*/iterations.jsonl"),
                                               *CLOUD.glob("hybrid32768-matrix/*/iterations.jsonl")])
    mixed = tagged(CLOUD / "hybrid-mixed/iterations.jsonl")
    hybrid_old = CostModel.load(models / "qwen35_4b.json")
    hybrid = fit_hybrid(hybrid_old, (micro, mixed))
    hybrid.save(models / "qwen35_4b_v2.json", version=2)
    hybrid = CostModel.load(models / "qwen35_4b_v2.json")
    csv_file(out / "ridge_cv.csv", cv)
    csv_file(out / "large_prefill_ablation.csv", ablations)
    json_file(out / "training.json", dict(dense_valid_steps={k:sum(1 for _ in valid_steps(v))
              for k,v in train.items()}, hybrid_valid_steps=[sum(1 for _ in valid_steps(t)) for t in (micro,mixed)],
              hybrid_prefill_windows=[sum(any(r["num_prefill_tokens"] for r in w) for w in windows(t))
                                     for t in (micro,mixed)], chunk_slope=slope, ridge=dense.prefill_ridge, mixed_terms=dense.terms[MIX]))
    checks = {k: archive[k] for k in (*HOLDOUT,"b512","b1024","b2048","b8192","seq64")}
    checks.update({f"trimodal-{b}":tagged(CLOUD / f"valid{b}/iterations.jsonl") for b in (8192,2048)})
    scores, residuals, buckets = [], [], []
    for case,trace in checks.items():
        results = [evaluate(m,trace) for m in (old,hinge,dense)]
        for subset in results[0]:
            scores.append(dict(case=case, split="train" if case in train else "holdout", subset=subset,
                steps=results[0][subset]["steps"], **{v+"_"+k:s[subset][k] for v,s in zip(("v1","hinge","v2"),results)
                for k in ("wape_pct","total_bias_pct")}))
        for low, high in ((1,256),(257,600),(601,1200),(1201,None)):
            rows = [r for r in valid_steps(trace) if r["num_prefill_tokens"] >= low
                    and (high is None or r["num_prefill_tokens"] <= high)]
            if rows:
                measured = [r["step_duration_ms"] for r in rows]
                record = dict(case=case, min_prefill=low, max_prefill=high, steps=len(rows))
                for label,m in (("v1",old),("v2",dense)):
                    stat = metrics(measured, m.predict_trace(rows))
                    for key in ("wape_pct","total_bias_pct"):
                        record[label+"_"+key] = stat[key]
                buckets.append(record)
        for row in valid_steps(trace):
            if row["num_prefill_tokens"] < 1201:
                continue
            residuals.append(dict(case=case, step=row["step_id"], num_decode_tokens=row["num_decode_tokens"],
                kv_tokens_sum=row["kv_tokens_sum"], chunks=row["num_prefill_reqs"],
                prefill_tokens=row["num_prefill_tokens"], area_estimated=row.get("prefill_chunks") is None,
                actual_ms=row["step_duration_ms"], v1_ms=old.predict_step(row), v2_ms=dense.predict_step(row)))
    csv_file(out / "dense_steps.csv", scores)
    csv_file(out / "large_prefill_residuals.csv", residuals)
    csv_file(out / "dense_prefill_buckets.csv", buckets)
    stats, details = {}, []
    for name,trace in [("hybrid-mixed",mixed),("hybrid-trimodal",tagged(CLOUD / "hybrid-trimodal/iterations.jsonl"))]:
        stats[name], rows = hybrid_evidence(name,trace,{"v1":hybrid_old,"v2":hybrid})
        details.extend(rows)
    json_file(out / "hybrid_timing.json",stats)
    csv_file(out / "hybrid_prefill_windows.csv",details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
