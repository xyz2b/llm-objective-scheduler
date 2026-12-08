"""复现阶段 2B 离线基线。仅在训练测点中按整份 trace 留一选择 decode 公式。"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from observer.schema import iterations
from observer.study import CASES

from .evaluate import evaluate, valid_steps
from .features import features
from .model import CostModel, MIXED, decode_terms, fit_coefficients, matrix

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "observer/results/2026-11-24_stage2"
HOLDOUT = ("prefix/on-minecraft", "tail2048")


def load_archive(root):
    full = root / "analysis/full"
    traces, inventory, services = {}, {}, {}
    manifest = {name: digest for digest, name in
                (line.split(None, 1) for line in (root / "transfer.sha256").read_text().splitlines())}
    for label, (service, _) in {**CASES, "gate-final": ("gate-final", "4.0")}.items():
        name = label
        if label.startswith(("on1-", "off1-")):
            name = "prefix/" + label.replace("1-", "-")
        elif label.startswith("on-"):
            name = "pilot/" + label
        if service not in services:
            source = root / "services" / service
            raw = source / "iterations.jsonl"
            if hashlib.sha256(raw.read_bytes()).hexdigest() != manifest["./" + raw.relative_to(root).as_posix()]:
                raise ValueError(f"原始 trace 校验和不符：{service}")
            log = (source / "service.log").read_text()
            limits = {}
            for key, prefix in (("decode_capture_limit", "max_decode_cudagraph_capture_requests"),
                                ("prefill_capture_limit", "max_prefill_cudagraph_capture_tokens")):
                limits[key] = int(re.search(rf"'{prefix}': (\d+)", log)[1])
            services[service] = limits, list(iterations(raw))

        limits, source_rows = services[service]
        file = full / name / "iterations.jsonl"
        rows = list(iterations(file))
        summary = json.loads((file.parent / "analysis.json").read_text())
        active = sum(row["num_scheduled_tokens"] > 0 for row in rows)
        if (rows != [r for r in source_rows if summary["start_epoch_s"] <= r["ts_wall_s"] <= summary["end_epoch_s"]]
                or (len(rows), active) != (summary["steps"], summary["active_steps"])):
            raise ValueError(f"归档与服务原始记录或摘要不符：{name}")
        traces[name] = [row | limits for row in rows]
        valid = list(valid_steps(rows))
        inventory[name] = dict(split="holdout" if name in HOLDOUT else "train", service=service, **limits,
                               sha256=hashlib.sha256(file.read_bytes()).hexdigest(), raw=len(rows),
                               empty=len(rows)-active, first_active=active-len(valid), valid=len(valid),
                               estimated_area_steps=sum(r["num_prefill_tokens"] > 0 and
                                                        r.get("prefill_chunks") is None for r in valid))
    if set(traces) != {p.parent.relative_to(full).as_posix() for p in full.rglob("iterations.jsonl")}:
        raise ValueError("实际 trace 名单与历史测点清单不符")
    return traces, inventory


def fit_baseline(traces):
    training = {k: v for k, v in traces.items() if k not in HOLDOUT}
    rows, names, targets = [], [], []
    mixed = []
    for name, trace in training.items():
        for row in valid_steps(trace):
            f = features(row)
            if f["path"] == "pure_decode":
                rows.append(f)
                names.append(name)
                targets.append(row["step_duration_ms"])
            else:
                mixed.append(f)
    groups, y = np.array(names), np.array(targets)
    candidates = []
    for token_term in ("num_decode_tokens", "padded_tokens"):
        for include_max in (False, True):
            terms = decode_terms(token_term, include_max)
            x = matrix(rows, terms)
            pred = np.empty_like(y)
            folds = {}
            for name in training:
                test = groups == name
                coef = fit_coefficients(x[~test], y[~test])
                pred[test] = x[test] @ coef
                folds[name] = dict(wape_pct=100 * np.abs(pred[test] - y[test]).sum() / y[test].sum(),
                                   c_max=float(coef[-1]) if include_max else None)
            candidates.append(dict(token_term=token_term, include_max=include_max, folds=folds,
                                   coefficients=dict(zip(terms, fit_coefficients(x, y), strict=True)),
                                   cv_wape_pct=100 * np.abs(pred - y).sum() / y.sum()))
    best = min(candidates, key=lambda c: c["cv_wape_pct"])
    model = CostModel(best["token_term"], best["include_max"]).fit(*training.values())
    decode_cols = ("num_decode_tokens", "padded_tokens", "kv_tokens_sum", "kv_tokens_max")
    corr = {}
    for path, samples, terms in (("pure_decode", rows, decode_cols), ("prefill_or_mixed", mixed, MIXED[1:])):
        values = matrix(samples, terms)
        corr[path] = dict(columns=terms, pearson=np.corrcoef(values.T).tolist(),
                          standardized_condition=float(np.linalg.cond((values-values.mean(0))/values.std(0))))
    return model, dict(candidates=candidates, train_feature_correlations=corr)


def run(root, out):
    traces, inventory = load_archive(root)
    model, diagnostics = fit_baseline(traces)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.json")
    saved = CostModel.load(out / "model.json")
    holdout = [traces[k] for k in HOLDOUT]
    report = dict(inventory=inventory, coefficients=saved.explain_coefficients(), **diagnostics,
                  holdout={**{name: evaluate(saved, traces[name]) for name in HOLDOUT},
                           "pooled": evaluate(saved, *holdout)})
    (out / "baseline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                                       + "\n", encoding="utf-8")
    print(json.dumps(report["holdout"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.archive, args.out)
