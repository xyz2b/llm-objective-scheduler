"""按固定语料、回放日期与现役基线复现 8A；全程只使用 CPU。"""
from dataclasses import asdict, replace
import json
from pathlib import Path

from cost_model.profile import ROOT, load_profile, portable
from simulator.compare_policies import workload
from spec import load, parse
from sweep.results import digest, json_file
from .advisor import advise, write_advisory
from .archive import LocalFileTraceSource, archive_day, load_day_archive
from .backtest import backtest
from .interfaces import BaseTraceSource, GpuSample, RawRequestRecord, SCOPES
from .topology import discover_from_bundle, from_recommendation

RESULTS = ROOT / "search/results"
RAW = RESULTS / "2026-12-08_stage7c_a800"
CALIB = RESULTS / "2026-12-08_stage7c_calib"
PREP = RESULTS / "2026-12-07_stage7c_a800"
OUT = ROOT / "control_loop/results/2026-12-08_stage8a"


def read(path):
    return json.loads(path.read_text())


class SingleDay(BaseTraceSource):
    def __init__(self, rows, samples=None):
        self.rows, self.samples = rows, samples

    def read_requests(self):
        return [RawRequestRecord.from_dict(asdict(r)) for r in self.rows]

    def read_gpu_samples(self):
        return self.samples


def single(out):
    legacy = RESULTS / "2026-12-05_stage5/obj1_smooth_chat/deployable/recommendation.json"
    top = from_recommendation(legacy, topology_id="single-serving")
    env = load_profile(ROOT / top.profile_path)
    top = replace(top, current_engine=top.current_engine.from_dict(
        {k: env.baseline[k] for k in top.current_engine.to_dict()}))
    spec = load(ROOT / "spec/examples/obj1_smooth_chat.json")
    base = workload(1.)
    days = []
    rates = [1.45, 1.50, 1.55, 1.50]
    for i, rate in enumerate(rates):
        part = base[i * 100:(i + 1) * 100]
        rows = [replace(r, arrival_s=(r.arrival_s - part[0].arrival_s) / rate) for r in part]
        samples = None
        if i == 3:
            samples = [GpuSample(float(n), 0, env.gpu["max_temp_c"], env.gpu["min_sm_mhz"] - 1, 100)
                       for n in range(env.gpu["max_low_clock_samples"] + 1)]
        days.append(archive_day(SingleDay(rows, samples), out / "days", f"2026-12-0{i+1}", profile=env))
    assert sum(load_day_archive(d, allow_dirty=True)[0]["counts"]["total"] for d in days) == len(base) == 400
    json_file(out / "topology.json", top.to_dict())
    json_file(out / "objective.json", read(ROOT / "spec/examples/obj1_smooth_chat.json"))
    results = backtest(spec, top, days)
    json_file(out / "backtest.json", results)
    write_advisory(advise(spec, top, days[0]), out / "first_day")
    write_advisory(advise(spec, top, days[-1]), out / "thermal")
    pilot = ROOT / "observer/results/2026-11-24_stage2/analysis/full/pilot/on-0"
    cold = archive_day(LocalFileTraceSource(pilot), out / "cold_start/days", "2026-11-24")
    cold_result = advise(spec, replace(top, profile_path=None), cold)
    write_advisory(cold_result, out / "cold_start")
    return dict(source=portable(ROOT / "sweep/datasets/mixed.jsonl"), rates=rates, counts=[100]*4,
                injected_thermal_day=days[-1].name, cold_iterations=cold_result["iterations_count"], **results["summary"])


def scope_comparison(out, discovered, measured):
    day = archive_day(LocalFileTraceSource(RAW / "block3_load.jsonl"), out / "strict_itl/days", "2026-12-01")
    env = load_profile(ROOT / discovered.profile_path)
    # 以同一份已标定硬件的聚合运行态为起点，隔离放权改变的影响。
    top = replace(discovered, deployment_mode="cluster_aggregated", prefill_replicas=None, decode_replicas=None,
                  epp_template=None, endpoint_template=(), kv_bytes_per_token=measured["pd"]["kv_bytes_per_token"],
                  gateway_overhead_ms=measured["overhead_fit"]["gateway_overhead_ms"])
    doc = read(CALIB / "pd_auto_demo/strict_itl.json")["objective"]
    doc["search_space"] = dict(max_num_batched_tokens=[1024, env.baseline["max_num_batched_tokens"]],
                               max_num_seqs=[16, env.baseline["max_num_seqs"]], policies=["fcfs"],
                               epp=dict(scorer_profiles=["llm_d_default", "load_balanced"],
                                        shed_profiles=["no_shed", "moderate_shed"]))
    spec = parse(doc)
    json_file(out / "strict_itl/objective.json", doc)
    json_file(out / "strict_itl/topology.json", top.to_dict())
    actions = {}
    for scope, supported in [*((s, True) for s in SCOPES), ("full_topology", False)]:
        name = scope if supported else "full_topology_no_pd"
        a = advise(spec, replace(top, mutable_scope=scope, pd_supported=supported), day)
        write_advisory(a, out / "strict_itl" / name)
        actions[name] = dict(action=a["action"], candidates=a["candidates_count"],
                             current=a["current_eval"]["metrics"], best=(a.get("recommended_eval") or {}).get("metrics"),
                             diff=a.get("diff", {}))
    return actions


def cluster(out):
    discovered = discover_from_bundle(CALIB / "pd_auto_demo")
    assert (discovered.prefill_replicas, discovered.decode_replicas, discovered.pd_kv_blocks) == (2, 2, 526)
    out.mkdir(parents=True, exist_ok=True)
    json_file(out / "discovered.json", discovered.to_dict())
    measured = read(CALIB / "calibration_summary.json")
    scopes = scope_comparison(out, discovered, measured)
    agent = RAW / "inputs/cluster_agent_prefix.jsonl"
    mixed = RAW / "inputs/cluster_mixed_slo.jsonl"
    source = [LocalFileTraceSource(agent), LocalFileTraceSource(RAW / "block1_73_epp", metadata=agent),
              LocalFileTraceSource(RAW / "block2_79_recommended", metadata=mixed), LocalFileTraceSource(mixed)]
    env = load_profile(ROOT / discovered.profile_path)
    days = [archive_day(s, out / "days", f"2026-12-0{i}", profile=env) for i, s in enumerate(source, 1)]
    manifest, _ = load_day_archive(days[2])
    assert manifest["counts"]["backfilled_dropped"] == manifest["counts"]["dropped_429"] == 82
    assert not manifest["survivorship_bias_warning"]
    params = dict(metrics_scrape_interval_s=.1, flow_control=True,
                  gateway_overhead_ms=measured["overhead_fit"]["gateway_overhead_ms"])
    anchor_top = from_recommendation(PREP / "cluster_mixed_slo/recommendation.json", **params)
    incumbent = anchor_top
    doc = read(RAW / "inputs/cluster_agent_prefix.json")
    doc["name"] = "四卡多日 Agent P99"
    doc["constraints"] = [dict(metric="agent_ttft_ms_p99", op="<=", threshold=3500)]
    doc["search_space"] = dict(max_num_batched_tokens=[256, 1024, 8192], max_num_seqs=[8, 16],
                               policies=["fcfs", "priority"], epp=dict(shed_profiles=["no_shed", "aggressive_shed"],
                               scorer_profiles=["llm_d_default", "prefix_length_aware", "load_balanced"]))
    anchors = {days[2].name: dict(topology=anchor_top.to_dict(), summary=portable(RAW / "block2_79_recommended/summary.json"),
                                  metrics=["chat_ttft_ms_p99", "agent_ttft_ms_p99"])}
    regimes = {d.name: ("agent" if i < 2 else "mixed") for i, d in enumerate(days)}
    json_file(out / "topology.json", incumbent.to_dict())
    json_file(out / "objective.json", doc)
    json_file(out / "anchors.json", anchors)
    json_file(out / "regimes.json", regimes)
    results = backtest(parse(doc), incumbent, days, anchors=anchors, regimes=regimes)
    json_file(out / "backtest.json", results)
    return dict(scopes=scopes, by_regime=results["by_regime"], needs_recalibration=results["needs_recalibration"],
                backfilled=manifest["counts"], summary=results["summary"])


def main(out=OUT):
    out = Path(out)
    results = dict(single=single(out / "single"), cluster=cluster(out / "cluster"))
    json_file(out / "summary.json", results)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p != out / "sha256.json")
    json_file(out / "sha256.json", {str(p.relative_to(out)): digest(p) for p in files})
    return results


if __name__ == "__main__":
    main()
