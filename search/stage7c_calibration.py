"""CPU 回放。python -m search.stage7c_calibration 重新生成取证、校准与拓扑搜索产物。"""
import re
from dataclasses import replace
from statistics import median

from apply.deployer import referenced_profile
from apply.epp_config import render_cluster_bundle
from bench.benchmark import summarize
from cost_model.model import CostModel
from simulator import EPPConfig, RequestSpec, simulate_cluster
from spec import parse
from sweep.results import json_file
from .cluster_grid import engine_config, search
from .stage7c_diagnosis import (ABLATION, DEFAULT, OUT, RAW, RECOMMENDED, RESULTS, SEGMENTS, evidence,
                                quantiles, read, rows, server_counts, ttft)

AGG_KEYS = ("ttft_ms_p50", "ttft_ms_p99", "tbt_ms_p99", "chat_ttft_ms_p99", "chat_tbt_ms_p99",
            "prefix_cache_hit_rate", "batch_shed", "batch_goodput_rps")
DUEL_KEYS = ("ttft_ms_p50", "ttft_ms_p99", "tbt_ms_p50", "tbt_ms_p99", "tpot_ms_p99", "output_tokens_s")


def trace(path):
    return [RequestSpec(**r) for r in rows(path)]


def select(summary, keys):
    return {k: summary.get(k) for k in keys}


def agg_metrics(result):
    return select(result.summary, AGG_KEYS) | dict(load=[r["accepted"] for r in result.summary["per_replica"]])


def measured_aggregate(name, slos):
    folder = RAW / name
    rec, meta = rows(folder / "requests.jsonl"), read(folder / "summary.json")
    elapsed = meta["elapsed_s"]
    metrics = summarize(rec, elapsed)
    for cls in ("chat", "batch"):
        group = [r for r in rec if r["req_class"] == cls]
        if group:
            metrics.update({cls+"_"+k: v for k, v in summarize(group, elapsed, *slos[cls]).items()})
            metrics[cls+"_shed"] = sum(r["http_status"] == 429 for r in group)
    reset = meta["cache_reset"]
    def cache_delta(key):
        return sum(v[key] - reset["after"][port][key] for port, v in reset["end"].items())
    metrics["prefix_cache_hit_rate"] = cache_delta("prefix_cache_hits_total") / cache_delta("prefix_cache_queries_total")
    return select(metrics, AGG_KEYS) | dict(load=server_counts(name))


def delta(sim, real):
    return {k: ([a-b for a, b in zip(v, real[k])] if isinstance(v, list) else v-real[k])
            if v is not None and real[k] is not None else None for k, v in sim.items()}


def aggregate(env, cost, prep):
    trials, old, fit, paired = {}, {}, {}, []
    for name in SEGMENTS:
        key = "cluster_agent_prefix" if "_73_" in name else "cluster_mixed_slo"
        doc = prep[key]
        spec = read(RAW / "inputs" / (key + ".json"))
        reqs = trace(RAW / "inputs" / spec["workload"]["trace"])
        label = ("baseline_rr" if name.endswith("_rr") else "baseline_llm_d_default" if name == DEFAULT
                 else "recommended")
        row = doc[label]
        engine_row = doc["baseline_rr"] if name == "block1_73_epp" else row
        cfg = EPPConfig.from_dict(row["epp"])
        if name == ABLATION:
            cfg = replace(cfg, shed_enabled=False)
        engine = engine_config(env, engine_row["params"], engine_row["hardware"])
        slos = {k: (v.get("ttft_slo_ms",1000), v.get("tpot_slo_ms",50)) for k,v in spec["classes"].items()}
        trials[name] = (reqs, engine, cfg, slos)
        old[name] = simulate_cluster(reqs, engine, cost, 4, cfg, class_slos=slos)
        if "_73_" in name:
            real = rows(RAW / name / "requests.jsonl")
            sim = {r["id"]: r for r in old[name].records}
            residual = [ttft(r)-ttft(sim[r["id"]]) for r in real]
            paired.extend(residual)
            fit[name] = quantiles(residual)
    overhead = max(0., median(paired))
    result, diagnosis = {}, {}
    observed = read(RAW / "analysis.json")
    for name, (reqs, engine, cfg, slos) in trials.items():
        def run(**changes):
            return simulate_cluster(reqs, engine, cost, 4, replace(cfg, **changes), class_slos=slos)
        scraped = run(metrics_scrape_interval_s=.1)
        calibrated = run(metrics_scrape_interval_s=.1, gateway_overhead_ms=overhead)
        flow = run(metrics_scrape_interval_s=.1, gateway_overhead_ms=overhead, flow_control=cfg.routing_mode=="epp")
        real = measured_aggregate(name, slos)
        assert select(real, AGG_KEYS) == select(observed[name]["observed"], AGG_KEYS)
        values = dict(real=real, old=agg_metrics(old[name]), scrape_only=agg_metrics(scraped),
                      calibrated=agg_metrics(calibrated), calibrated_flow=agg_metrics(flow))
        result[name] = values | dict(error_sim_minus_real={k: delta(v, real) for k,v in values.items() if k!="real"})
        if name in (ABLATION, DEFAULT):
            diagnosis[name] = evidence(name, old[name], flow)
        if name == DEFAULT:
            diagnosis[name]["scrape_experiment"] = {k: values[k] for k in ("old","scrape_only","real")}
            diagnosis[name]["scrape_no_prefix"] = agg_metrics(run(metrics_scrape_interval_s=.1, w_prefix=0))
    m = result[RECOMMENDED]
    key = "chat_ttft_ms_p99"
    fit.update(gateway_overhead_ms=overhead, estimator="median of 96 ID-paired (hardware TTFT - old model TTFT) values",
               recommended_p99_ms=dict(total=m["real"][key]-m["old"][key], fixed=overhead,
                    scrape_effect=m["scrape_only"][key]-m["old"][key], residual=m["real"][key]-m["calibrated"][key]))
    diagnosis["overhead_fit"] = fit
    json_file(OUT / "diagnosis.json", diagnosis)
    return result, fit


def pd_checks(env, cost, prep):
    baseline = prep["cluster_agent_prefix"]["baseline_rr"]
    engine = engine_config(env, baseline["params"], baseline["hardware"])
    comparison = read(RAW / "block3_comparison.json")
    payloads = {c["kv_bytes"] // int(n) for n,c in comparison["curve"].items()}
    assert len(payloads) == 1
    kv = payloads.pop()
    for mode in ("agg", "pd"):
        serial = rows(RAW / ("block3_curve_"+mode) / "requests.jsonl")
        assert len(serial) == 20
        for n, point in comparison["curve"].items():
            group = [r for r in serial if r["input_tokens"] == int(n)]
            assert len(group) == 5 and median(ttft(r) for r in group) == point[mode]["p50_ms"]
            if mode == "pd":
                for r in group:
                    before, after = r["nixl_before"], r["nixl_after"]
                    assert after["nixl_xfer_time_seconds_count"]-before["nixl_xfer_time_seconds_count"] == 1
                    assert after["nixl_bytes_transferred_sum"]-before["nixl_bytes_transferred_sum"] == kv * int(n)
    total_bytes = sum(5 * point["kv_bytes"] for point in comparison["curve"].values())
    assert total_bytes == comparison["native_curve"]["nixl_bytes_transferred_sum"]
    assert total_bytes == comparison["curve_nvlink_bytes"]["0"]["Tx"] == comparison["curve_nvlink_bytes"]["1"]["Rx"]
    sizes = {}
    for mode in ("agg", "pd"):
        capacities = {int(re.search(r'^vllm:cache_config_info\{[^\n]*?\bnum_gpu_blocks="(\d+)"',
                                    p.read_text(), re.M).group(1))
                      for p in (RAW/("block3_curve_"+mode)).glob("before-*.prom")}
        assert len(capacities) == 1
        sizes[mode] = capacities.pop()
    assert sizes["agg"] == engine.kv_blocks
    agg = EPPConfig(routing_mode="round_robin", propagate_priority=False)
    pd = replace(agg, mode="disaggregated", prefill_replicas=1, decode_replicas=1, kv_bytes_per_token=kv,
                 pd_kv_blocks=sizes["pd"])
    # 串行实验直连 vLLM / sidecar，不经过 7.3 的 Envoy/EPP。
    curves = {}
    for n, actual in comparison["curve"].items():
        req = RequestSpec("cold", 0., int(n), 16)
        p50 = {}
        for label, cfg, replicas in (("agg", agg, 1), ("pd", pd, 2)):
            p50[label] = simulate_cluster([req], engine, cost, replicas, cfg).summary["ttft_ms_p50"]
        tax = p50["pd"]-p50["agg"]
        curves[n] = dict(measured=actual, sim_p50_ms=p50, sim_tax_ms=tax, tax_error_ms=tax-actual["ttft_tax_ms"])
    duel = {}
    reqs = trace(RAW / "block3_load.jsonl")
    for name, cfg in (("block3_77_1p1d", pd), ("block3_77_2agg", agg)):
        folder = RAW / name
        real = select(summarize(rows(folder / "requests.jsonl"), read(folder / "summary.json")["elapsed_s"]), DUEL_KEYS)
        result = simulate_cluster(reqs, engine, cost, 2, cfg)
        sim = select(result.summary, DUEL_KEYS)
        duel[name] = dict(real=real, sim=sim, error=delta(sim, real))
    return dict(curve=curves, duel=duel, fit=comparison["fit"], kv_bytes_per_token=kv, kv_blocks=sizes,
                native=comparison["native_curve"], nvlink=comparison["curve_nvlink_bytes"])


def auto_demo(env, cost, pd, overhead):
    path = RAW / "block3_load.jsonl"
    reqs = trace(path)
    output = OUT / "pd_auto_demo"
    output.mkdir(exist_ok=True)
    summary = {}
    for label, constraints in (("strict_itl", [dict(metric="tbt_ms_p99", op="<=", threshold=100)]), ("throughput", [])):
        spec = dict(name=label, description="同一 7.7 长短混合 trace 的四卡拓扑比较", model=env.model["served_name"],
                    workload=dict(trace="../../2026-12-08_stage7c_a800/block3_load.jsonl"),
                    primary=dict(metric="output_tokens_s", direction="maximize"), constraints=constraints,
                    cluster=dict(mode="auto", replicas=4, kv_bytes_per_token=pd["kv_bytes_per_token"],
                                 pd_kv_blocks=pd["kv_blocks"]["pd"], metrics_scrape_interval_s=.1,
                                 gateway_overhead_ms=overhead),
                    search_space=dict(policies=["fcfs"], max_num_batched_tokens=[8192], max_num_seqs=[1024],
                                      epp=dict(scorer_profiles=["llm_d_default"], shed_profiles=["no_shed"])))
        result = search(parse(spec), reqs, cost, profile=env)
        del result["elapsed_seconds"]
        json_file(output / (label+".json"), result)
        summary[label] = dict(recommended=result["recommended"]["topology"] if result["recommended"] else None,
                              candidates=[dict(topology=r["topology"], metrics=select(r["metrics"], DUEL_KEYS),
                                  feasible=r["strict"]["feasible"]) for r in result["candidates"]])
        best = result["recommended"]
        expected = "disaggregated" if constraints else "aggregated"
        assert best and best["epp"]["mode"] == expected, (label, summary[label])
        if constraints:
            assert all(not r["strict"]["feasible"] for r in result["candidates"] if r["epp"]["mode"] == "aggregated")
            render_cluster_bundle(result, output)
    return summary


def calibration_inputs():
    prep = {k: read(RESULTS / "2026-12-07_stage7c_a800" / k / "recommendation.json")
            for k in ("cluster_agent_prefix", "cluster_mixed_slo")}
    base = prep["cluster_agent_prefix"]
    env = referenced_profile(base["objective"]["model"], base["profile"])
    cost = CostModel.load(env.cost_path)
    return env, cost, prep


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env, cost, prep = calibration_inputs()
    agg, fit = aggregate(env, cost, prep)
    pd = pd_checks(env, cost, prep)
    demo = auto_demo(env, cost, pd, fit["gateway_overhead_ms"])
    json_file(OUT / "calibration_summary.json", dict(aggregated=agg, overhead_fit=fit, pd=pd, auto_demo=demo))


if __name__ == "__main__":
    main()
