"""冻结模型的 Stage 1 / 2 校准与逐步归因。python -m simulator.calibrate --help"""
import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from bench.benchmark import percentile
from cost_model.evaluate import evaluate
from observer.schema import objects
from sweep.results import csv_file, json_file

from .archive import OUT, REFERENCE, STAGE1, STAGE2, grid_case, model, observer_case, prefix_inputs, read_csv
from .engine import simulate

TARGETS = ("ttft_ms_p99", "tbt_ms_p99", "requests_s", "output_tokens_s")
METRICS = (*TARGETS, "ttft_ms_p50", "tbt_ms_p50", "tpot_ms_p50", "tpot_ms_p99",
           "kv_cache_usage_perc_peak", "num_preemptions_total_delta",
           *(f"{kind}_{metric}" for kind in ("short", "long") for metric in TARGETS[:2]))
CASES = ("b512", "b1024", "b2048", "b8192", "seq32", "seq64", "seq256", "stress",
         *(f"prefix/{mode}-{k}" for k in ("0", "50", "80", "95", "minecraft") for mode in ("off", "on")))


def compare(row, metrics, actual, simulated):
    for key in metrics:
        if key not in actual or actual[key] in (None, ""):
            continue
        real, sim = float(actual[key]), simulated[key]
        row[f"real_{key}"] = real
        row[f"sim_{key}"] = sim
        row[f"error_pct_{key}"] = 100 * (sim / real - 1) if real else None


def ranks(values):
    ordered = sorted(values)
    return [mean(i for i, v in enumerate(ordered, 1) if v == x) for x in values]


def grid_stats(grid):
    result = []
    for kind in ("short", "long", "mixed"):
        rows = [r for r in grid if r["workload"] == kind]
        for metric in TARGETS:
            real = [r["real_"+metric] for r in rows]
            sim = [r["sim_"+metric] for r in rows]
            err = [abs(r["error_pct_"+metric]) for r in rows]
            best = max if metric.endswith("_s") else min
            real_id = rows[real.index(best(real))]["config_id"]
            sim_id = rows[sim.index(best(sim))]["config_id"]
            result.append(dict(workload=kind, metric=metric, mdape=median(err), mape=mean(err),
                               worst_pct=max(err), worst=rows[err.index(max(err))]["config_id"],
                               within_10=sum(e < 10 for e in err),
                               spearman=float(np.corrcoef(ranks(real), ranks(sim))[0,1]),
                               real_best=real_id, sim_best=sim_id, best_hit=real_id == sim_id))
    return result


def stage1(out, version=1):
    source = read_csv(STAGE1 / "sweep_summary.csv")
    groups = {}
    for phase, name, expected in (("grid", "stage1_grid_calibration", 33),
                                  ("candidate", "stage1_slo_candidates", 48),
                                  ("pilot", "stage1_4b_pilot", 4)):
        rows = []
        start = perf_counter()
        for r in sorted((r for r in source if r["phase"] == phase),
                        key=lambda r: (r["workload"], int(r["max_num_seqs"]),
                                       int(r["max_num_batched_tokens"]), float(r["rate"]))):
            requests, config, predictor = grid_case(r, version)
            sim = simulate(requests, config, predictor).summary
            row = {k: r[k] for k in ("workload", "config_id", "engine_id", "run_dir", "rate",
                                     "max_num_batched_tokens", "max_num_seqs", "kv_blocks", "sent")}
            row.update(block_size=config.block_size, decode_capture_limit=config.decode_capture_limit,
                       prefill_capture_limit=config.prefill_capture_limit, sim_wall_ms=sim["sim_wall_ms"])
            compare(row, METRICS, r, sim | {"num_preemptions_total_delta": sim["num_preemptions_total"]})
            rows.append(row)
        seconds = perf_counter() - start
        if len(rows) != expected:
            raise ValueError(f"{phase} 档位数不符")
        csv_file(out / f"{name}.csv", rows)
        groups[phase] = rows
        if phase == "grid":
            json_file(out / "grid_timing.json", dict(grid_seconds_including_io=seconds,
                      simulation_seconds=sum(r["sim_wall_ms"] for r in rows)/1000, cases=len(rows)))
    grid = groups["grid"]
    failed = [{k: r[k] for k in ("workload", "config_id")} | {
              "failed_metrics": [k for k in TARGETS if abs(r["error_pct_"+k]) >= 10]}
              for r in grid if any(abs(r["error_pct_"+k]) >= 10 for k in TARGETS)]
    json_file(out / "stage1_gate.json", dict(threshold_absolute_pct_strictly_below=10,
              all_pass=not failed, passed=len(grid)-len(failed), total=len(grid), failed=failed))
    stats = grid_stats(grid)
    csv_file(out / "stage1_grid_statistics.csv", stats)
    ablation = []
    for r in (r for r in source if r["phase"] == "grid"):
        requests, cfg, pred = grid_case(r, version)
        sync = simulate(requests, replace(cfg, async_scheduling=False), pred).summary
        final = next(t for t in groups["grid"] if t["run_dir"] == r["run_dir"])
        row = dict(workload=r["workload"], config_id=r["config_id"])
        for k in TARGETS:
            row["sync_error_pct_"+k] = 100 * (sync[k]/float(r[k])-1)
            row["async_error_pct_"+k] = final["error_pct_"+k]
        ablation.append(row)
    csv_file(out / "stage1_async_ablation.csv", ablation)
    bounds = []
    for kind, cfg in sorted({(r["workload"], r["config_id"]) for r in groups["candidate"]}):
        candidates = [r for r in groups["candidate"] if (r["workload"], r["config_id"]) == (kind, cfg)]
        row = dict(workload=kind, config_id=cfg)
        for label in ("real", "sim"):
            ok = [r for r in candidates if r[label+"_ttft_ms_p99"] <= 1000]
            best = max(ok, key=lambda r: r[label+"_requests_s"]) if ok else None
            row[label+"_rate"] = float(best["rate"]) if best else None
            row[label+"_requests_s"] = best[label+"_requests_s"] if best else None
        row["classification_matches"] = sum((r["real_ttft_ms_p99"] <= 1000) ==
                                            (r["sim_ttft_ms_p99"] <= 1000) for r in candidates)
        bounds.append(row)
    csv_file(out / "stage1_slo_boundaries.csv", bounds)
    return groups["grid"]


def diagnose(trace, cfg, observed_requests, simulation, predictor):
    observed_requests = list(observed_requests)
    admissions = {a["req_id"]: a for r in trace for a in r["admissions"]}
    ingress = [1000*(admissions[r["engine_request_id"]]["enqueued_s"] - r["arrival_s"])
               for r in observed_requests if r["engine_request_id"] in admissions]
    prior = [1000*(a["admitted_s"] - trace[i-1]["ts_wall_s"]) for i, s in enumerate(trace)
             if i > 1 for a in s["admissions"]]
    earlier = [1000*(a["admitted_s"] - trace[i-2]["ts_wall_s"]) for i, s in enumerate(trace)
               if i > 1 for a in s["admissions"]]
    tagged = [r | dict(decode_capture_limit=cfg.decode_capture_limit,
                       prefill_capture_limit=cfg.prefill_capture_limit) for r in trace]
    # 相同真实请求 ID 拆首字尾部，可分别看到等待和准入后时间的偏差。
    target = percentile([r["ttft_ms"] for r in observed_requests], 99)
    tail = min(observed_requests, key=lambda r: abs(r["ttft_ms"]-target))
    sim = next(r for r in simulation.records if r["id"] == tail["id"])
    admit = simulation.first_admit_s[tail["id"]]
    decomposition = dict(req_id=tail["id"], real_ttft_ms=tail["ttft_ms"],
                         real_queue_ms=tail["send_to_admit_ms"],
                         real_after_admit_ms=tail["ttft_ms"]-tail["send_to_admit_ms"],
                         sim_queue_ms=1000*(admit-sim["send_s"]),
                         sim_after_admit_ms=1000*(sim["first_s"]-admit))
    active = [r for r in tagged if r["num_scheduled_tokens"]]
    fields = ("num_prefill_tokens", "num_decode_tokens", "kv_tokens_sum", "kv_tokens_max")
    divergence = None
    for i, (real, step) in enumerate(zip(active, simulation.steps)):
        observed = tuple(real[k] for k in fields)
        predicted = tuple(getattr(step,k) for k in fields)
        if observed != predicted:
            divergence = dict(matched_leading_steps=i, measured_step_id=real["step_id"],
                              simulator_step_id=step.step_id, fields=fields,
                              measured=observed, simulated=predicted)
            break
    return dict(real_batch_cost=evaluate(predictor, tagged), tail_request=decomposition,
                first_batch_divergence=divergence,
                real_prefill_steps=sum(bool(r["num_prefill_tokens"]) for r in active),
                sim_prefill_steps=sum(bool(t.num_prefill_tokens) for t in simulation.steps),
                admission_minus_prior_completion_ms_p50=percentile(prior, 50),
                admission_minus_two_steps_back_ms_p50=percentile(earlier, 50),
                send_to_engine_dequeue_ms_p50=percentile(ingress, 50))


def stage2(out, tokenizer, version=1):
    predictor = model(version=version)
    rows, diag, timeline = [], {}, []
    prefixes = prefix_inputs(tokenizer)
    json_file(out / "stage2_prefix_blocks.json", prefixes)
    evidence = json.loads((STAGE2 / "analysis/full/evidence.json").read_text())
    for case in CASES:
        requests, cfg = observer_case(case, prefixes)
        v = simulate(requests, cfg, predictor, record_steps=True)
        s = v.summary
        folder = STAGE2 / "analysis/full" / case
        a = json.loads((folder / "analysis.json").read_text())
        trace = list(objects(folder / "iterations.jsonl"))
        lost = sum(t["recomputed_tokens"] for t in trace)
        if lost != a["recomputed_tokens"]:
            raise ValueError(f"归档重算量不符 {case}")
        actual = dict(a["client"], active_steps=a["active_steps"], preemptions=a["preemptions"],
                      lost=a["computed_tokens_lost"], recovered=evidence.get(case, {}).get("resumed_tokens",0),
                      recomputed=lost, recompute_fraction=lost/a["scheduled_tokens"],
                      hit_rate=a["counter_hit_fraction"], cached_tokens=a["cached_tokens"],
                      prefill_tokens=a["prefill_tokens"], kv_peak=a["kv_blocks_used_peak"])
        predicted = s | dict(active_steps=len(v.steps), preemptions=s["num_preemptions_total"],
                          lost=s["computed_tokens_lost"], recovered=s["recovered_tokens"],
                          recomputed=s["recomputed_tokens_total"],
                          recompute_fraction=s["recomputed_tokens_total"]/s["scheduled_tokens"],
                          hit_rate=s["prefix_cache_hit_rate"], cached_tokens=s["prefix_cache_hits"],
                          prefill_tokens=sum(t.num_prefill_tokens for t in v.steps),
                          kv_peak=max(t.kv_blocks_used for t in v.steps))
        row = dict(case=case, kv_blocks=cfg.kv_blocks, observed_steps_including_empty=a["steps"],
                   decode_capture_limit=cfg.decode_capture_limit, prefill_capture_limit=cfg.prefill_capture_limit)
        compare(row, ("active_steps","preemptions","lost","recovered","recomputed","recompute_fraction",
                      "hit_rate","cached_tokens","prefill_tokens","kv_peak","ttft_ms_p50",*TARGETS),
                actual, predicted)
        rows.append(row)
        diag[case] = diagnose(trace, cfg, objects(folder/"requests.jsonl"), v, predictor)
        if case == "stress":
            for t in trace:
                timeline.append(dict(source="real", step=t["step_id"], time_s=t["ts_wall_s"]-a["start_epoch_s"],
                                     used=t["kv_blocks_used"], preemptions=len(t["preempted_reqs"])))
            for t in v.steps:
                timeline.append(dict(source="sim", step=t.step_id, time_s=t.end_s, used=t.kv_blocks_used,
                                     preemptions=len(t.preempted_reqs)))
    csv_file(out / "stage2_mechanisms.csv", rows)
    csv_file(out / "stress_timeline.csv", timeline)
    json_file(out / "stage2_step_diagnosis.json", diag)
    return rows, timeline


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model-version", type=int, choices=(1,2), default=1)
    ap.add_argument("--tokenizer", type=Path, default=os.environ.get("QWEN32_TOKENIZER"),
                    help="可选。用冻结分词器重新构造共享块索引，默认校验并读取归档索引")
    args = ap.parse_args()
    args.out = args.out or (OUT if args.model_version == 1 else OUT.with_name(OUT.name + "b"))
    args.out.mkdir(parents=True, exist_ok=True)
    grid = stage1(args.out, args.model_version)
    mechanisms, timeline = stage2(args.out, args.tokenizer, args.model_version)
    from .plots import calibration
    baseline = read_csv(REFERENCE / "stage1_grid_calibration.csv") if args.model_version == 2 else ()
    calibration(args.out, grid, mechanisms, timeline, baseline=baseline)


if __name__ == "__main__":
    main()
