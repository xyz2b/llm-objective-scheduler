"""同一冻结的 400 条 mixed 输入，固定泊松样本和租户，分别改变到达率与 waiting 策略。"""
import argparse
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

from observer.schema import objects
from sweep.results import csv_file

from .archive import OUT, ROOT, STAGE1, grid_case, model, read_csv
from .engine import simulate
from .policies import POLICY_REGISTRY
from .types import RequestSpec

RATES = {"medium": 3.5, "overload": 8.0}


def workload(rate, dataset=ROOT / "sweep/datasets/mixed.jsonl"):
    rng = random.Random(207)
    now = 0.
    nshort = 0
    requests = []
    for r in objects(dataset):
        now += rng.expovariate(rate)
        tenant = "long"
        if r["kind"] == "short":
            tenant = f"chat{nshort % 8 + 1}"
            nshort += 1
        requests.append(RequestSpec(r["id"], now, r["input_tokens"], r["request"]["max_completion_tokens"],
                                    req_class=r["kind"], tenant_id=tenant, slo_ttft_ms=1000))
    return requests


def experiment(requests, cfg, version=1):
    v = simulate(requests, cfg, model(version=version))
    summary = v.summary
    row = {"sim_wall_ms": summary["sim_wall_ms"]}
    tenants = defaultdict(list)
    by_class = defaultdict(list)
    for spec, record in zip(requests, v.records, strict=True):
        ms = 1000 * (record["first_s"] - record["send_s"])
        tenants[spec.tenant_id].append(ms)
        by_class[spec.req_class].append(ms)
    for prefix, ttfts in (("", by_class["short"] + by_class["long"]),
                          ("short_", by_class["short"]), ("long_", by_class["long"])):
        for k in ("ttft_ms_p50", "ttft_ms_p99", "tbt_ms_p99", "requests_s", "output_tokens_s", "goodput_rps"):
            row[prefix+k] = summary[prefix+k]
        row[prefix+"ttft_ms_max"] = max(ttfts)
        row[prefix+"joint_slo_fraction"] = summary[prefix+"slo_met"] / len(ttfts)
        row[prefix+"ttft_slo_fraction"] = sum(t <= 1000 for t in ttfts) / len(ttfts)
    row["long_max_queue_ms"] = 1000 * max(v.first_admit_s[r.req_id] - r.arrival_s for r in requests
                                          if r.req_class == "long")
    averages = {tenant: mean(values) for tenant, values in sorted(tenants.items())}
    quality = [1/t for t in averages.values()]
    row["jain_inverse_mean_ttft"] = sum(quality)**2 / (len(quality)*sum(q*q for q in quality))
    row.update({"tenant_mean_ttft_ms_"+tenant: t for tenant, t in averages.items()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model-version", type=int, choices=(1,2), default=1)
    args = parser.parse_args()
    args.out = args.out or (OUT if args.model_version == 1 else OUT.with_name(OUT.name + "b"))
    args.out.mkdir(parents=True, exist_ok=True)
    source = next(r for r in read_csv(STAGE1 / "sweep_summary.csv") if r["phase"] == "grid"
                  and r["workload"] == "mixed" and r["config_id"] == "b2048-s64")
    _, cfg, _ = grid_case(source, args.model_version)
    results, sensitivity = [], []
    for load, rate in RATES.items():
        requests = workload(rate)
        for name in POLICY_REGISTRY:
            row = dict(load=load, rate=rate, policy=name, budget=cfg.max_num_batched_tokens,
                       seqs=cfg.max_num_seqs, kv_blocks=cfg.kv_blocks)
            results.append(row | experiment(requests, replace(cfg, policy=name), args.model_version))
        for tau in (0.5, 2, 8):
            config = replace(cfg, policy="aging", policy_params={"aging_tau_s": tau})
            metrics = experiment(requests, config, args.model_version)
            sensitivity.append(dict(load=load, aging_tau_s=tau, **{k: metrics[k] for k in (
                "ttft_ms_p99","short_ttft_ms_p99","long_ttft_ms_p99","long_max_queue_ms")}))
    csv_file(args.out / "policy_comparison.csv", results)
    csv_file(args.out / "aging_sensitivity.csv", sensitivity)
    from .plots import policies
    policies(args.out, results)


if __name__ == "__main__":
    main()
