"""重放冻结的 7C 请求。窗口末作决定，下一窗口使用已发布配置。"""
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from apply.epp_config import render_epp_config
from cost_model.profile import ROOT
from spec import parse
from sweep.results import digest, json_file
from .advisor import Replay, advise
from .applier import atomic_write, locked
from .archive import LocalFileTraceSource, archive_day, load_day_archive
from .dynamo_bridge import DynamoBridge, JsonlScalerSignalSink, PlannerAllocationEvent
from .hot_reload import FileHotReloadApplier, JsonlAuditNotificationSink, read_audit_log
from .interfaces import ApplyPlan, RawRequestRecord
from .regime import RegimeDetector, RegimeThresholds, extract_windows
from .stage8a_demo import OUT as STAGE8A, PREP, RAW, SingleDay, read
from .switcher import OnlineSwitcher, SwitcherPolicy
from .topology import DeployedTopology

OUT = ROOT / "control_loop/results/2026-12-08_stage8b"
CLUSTER = STAGE8A / "cluster"
DATE = "2026-12-08T00:00:00+00:00"
START = datetime.fromisoformat(DATE).timestamp()
WINDOW = 32
WEIGHTS = {"prefix": (6, 1, 1), "prefix_kv": (.5, 0, 1), "queue": (0, 1, 0), "bad_route": (0, 2, 5)}
WEIGHT_KEYS = ("w_prefix", "w_queue", "w_kv")


def _day(i):
    return load_day_archive(CLUSTER / "days" / f"2026-12-0{i}")[1]


def _top():
    return DeployedTopology.from_dict(read(CLUSTER / "topology.json"))


def _features(requests, start):
    records = [RawRequestRecord.from_dict(asdict(r)) for r in requests]
    window, = extract_windows(records, window_s=WINDOW, step_s=WINDOW)
    return replace(window, window_start_s=start, window_end_s=start + WINDOW)


class _ReplayApplier(FileHotReloadApplier):
    """临时独占部署目录按提交序号命名，审计可独立逐字节复现。"""
    def _revision_id(self):
        self.sequence = getattr(self, "sequence", 0) + 1
        return f"replay-{self.sequence:04d}"


def _switcher(work, out, catalog):
    plans = {k: ApplyPlan.from_dict(p) for k, p in catalog["regime_plans"].items()}
    initial = catalog["current_regime"]
    path = work / "epp_config.yaml"
    path.write_text(plans[initial].rendered_epp_yaml)
    adapter = _ReplayApplier(path)
    receipt = adapter.apply(plans[initial])
    return OnlineSwitcher(RegimeDetector(RegimeThresholds.from_dict(catalog["thresholds"])),
                          SwitcherPolicy.from_dict(catalog["policy"]), plans, adapter,
                          JsonlAuditNotificationSink(out), current_regime=initial, active_receipt=receipt,
                          plan_evidence=catalog.get("plan_evidence"))


def _offline_catalog(top):
    """冻结需求用于预搜，实发日只用于之后的检验。"""
    spec = parse(read(CLUSTER / "objective.json"))
    template = read(PREP / "cluster_mixed_slo/recommendation.json")
    plans, candidates = {}, {}
    for label, weights in WEIGHTS.items():
        epp = top.current_epp | dict(zip(WEIGHT_KEYS, weights))
        candidate = replace(top, current_epp=epp)
        candidates[label] = candidate
        cfg = template["recommended"]["epp"] | epp
        cfg["metrics_scrape_interval_s"] = top.metrics_scrape_interval_s
        doc = template | dict(recommended=template["recommended"] | dict(epp=cfg))
        plans[label] = ApplyPlan(label, top.topology_id, "epp_routing_only", "routing_hot_reload", DATE,
                                 rendered_epp_yaml=render_epp_config(doc, include_priority_bands=True))
    training, states = {}, {}
    evidence = {"bad_route": "故障注入，主动撤掉前缀权重以验证回滚"}
    mixed = _day(4)
    light = [r for r in mixed if r.req_class == "chat"][:4]
    _, duel = load_day_archive(CLUSTER / "strict_itl/days/2026-12-01")
    long = [r for r in duel if r.input_tokens >= 2048]
    for state, source, rows, goal in (
            ("light", "mixed 冻结需求的前四条 Chat", light, "chat_ttft_ms_p99"),
            ("agent_prefix", "agent 冻结需求", _day(1), "agent_ttft_ms_p99"),
            ("long_prefill", "7C P/D 对决中输入至少 2048 的请求", long, "agent_ttft_ms_p99"),
            ("mixed_overload", "mixed 冻结需求", mixed, "chat_ttft_ms_p99")):
        replay = Replay(spec, top, rows)
        order = ("queue", "prefix", "prefix_kv") if state == "light" else ("prefix", "prefix_kv", "queue")
        scores = {k: replay.evaluate(candidates[k])["metrics"][goal] for k in order}
        states[state] = min(scores, key=scores.get)
        winner = states[state]
        training[state] = dict(source=source, requests=len(rows), metric=goal, scores_ms=scores, winner=winner)
        note = f"{state} 预搜 {goal}={scores[winner]:.2f} ms"
        evidence[winner] = "，".join(filter(None, (evidence.get(winner), note)))
    catalog = dict(current_regime="light", plan_evidence=evidence, thresholds=RegimeThresholds(enter_overload_rps=4., exit_overload_rps=3.).to_dict(),
                   policy=SwitcherPolicy(rollback_ttft_p99_ms=3500., rollback_tbt_p99_ms=180.).to_dict(),
                   regime_plans={s: plans[label].to_dict() for s, label in states.items()})
    return catalog, training, plans, candidates


def _metrics(replay, topology):
    m = replay.evaluate(topology)["metrics"]
    keys = ("seconds", "chat_ttft_ms_p99", "agent_ttft_ms_p99", "chat_tbt_ms_p99", "agent_tbt_ms_p99",
            "chat_admit_rate", "batch_goodput_rps", "batch_shed", "batch_sent", "batch_shed_rate", "shed_rate",
            "kv_cache_usage_perc_peak")
    return {k: m[k] for k in keys if k in m}


def online_demo(work, out):
    top = _top()
    catalog, training, plans, candidates = _offline_catalog(top)
    json_file(out / "catalog.json", catalog)
    json_file(out / "training.json", training)
    switcher = _switcher(work, out, catalog)
    objective = read(CLUSTER / "objective.json")
    objective["classes"] = read(RAW / "inputs/cluster_mixed_slo.json")["classes"]
    spec = parse(objective)
    agent, mixed = _day(2), _day(3)
    light = [r for r in mixed if r.req_class == "chat"][:4]
    static = training["agent_prefix"]["winner"]
    phases = [("前缀", agent, 4), ("突发", mixed, 5), ("故障注入", agent, 6), ("恢复", light, 4)]
    stream = []
    index = 0
    for _, requests, count in phases:
        for _ in range(count):
            for r in requests:
                data = asdict(r) | dict(req_id=f"{index}/{r.req_id}", arrival_s=index * WINDOW + r.arrival_s)
                stream.append(RawRequestRecord.from_dict(data))
            index += 1
    windows = extract_windows(stream, window_s=WINDOW, step_s=WINDOW)
    assert len(windows) == index
    timeline = []
    for phase, requests, count in phases:
        if phase == "故障注入":
            # 只替换离线目录里的待选计划，实际发布和回滚仍由快环执行。
            switcher.regime_plans["agent_prefix"] = plans["bad_route"]
        replay = Replay(spec, top, requests)
        for _ in range(count):
            w = windows[len(timeline)]
            stats = replace(w, window_start_s=START + w.window_start_s, window_end_s=START + w.window_end_s)
            active = switcher.active_plan_id
            actual = _metrics(replay, candidates[active])
            assert actual["seconds"] < WINDOW, "窗口末仍有未完成的模拟请求"
            fixed = _metrics(replay, candidates[static])
            cls = "agent" if "agent" in stats.class_shares else "chat"
            stats = replace(stats, observed_ttft_p99_ms=actual[f"{cls}_ttft_ms_p99"],
                            observed_tbt_p99_ms=actual[f"{cls}_tbt_ms_p99"], shed_rate=actual["shed_rate"])
            detected, reason = switcher.detector.classify(stats, switcher.current_regime)
            event = switcher.step(stats)
            # 核对实发文件字节，确保下一窗所用模拟参数对应实际提交的计划。
            assert (work / "epp_config.yaml").read_text() == plans[switcher.active_plan_id].rendered_epp_yaml
            timeline.append(dict(phase=phase, monitored_class=cls, stats=stats.to_dict(), detected=detected,
                                 reason=reason, serving=active, static=static, static_metrics=fixed, metrics=actual,
                                 event=event.event_type if event else None, next_plan=switcher.active_plan_id,
                                 revision=switcher.active_receipt.revision_id))
    audit = read_audit_log(out / "audit.jsonl")
    assert {"rollback", "verified", "blocked_blacklist"} <= {e.event_type for e in audit}
    json_file(out / "windows.json", timeline)


def replay_records(work, out, requests, catalog, window_s, step_s):
    """用外部请求日志复演决策，日志自带的观测用于验收。"""
    switcher = _switcher(work, out, read(catalog))
    windows = extract_windows(LocalFileTraceSource(requests).read_requests(), window_s=window_s, step_s=step_s)
    (out / "audit.jsonl").touch()
    rows = []
    for stats in windows:
        active = switcher.active_plan_id
        event = switcher.step(stats)
        rows.append(dict(stats=stats.to_dict(), serving=active, event=event.event_type if event else None,
                         next_plan=switcher.active_plan_id, revision=switcher.active_receipt.revision_id))
    json_file(out / "windows.json", rows)


def dynamo_demo(work, out):
    top = _top()
    rule = dict(req_class="batch", max_priority=-1, concurrency_saturation_threshold=.30)
    tiers = dict(open=dict(shed_enabled=False, max_concurrency=4),
                 protect=dict(shed_enabled=True, max_concurrency=4, shed_rules=[rule]))
    doc = read(RAW / "inputs/cluster_mixed_slo.json")
    doc["search_space"] = dict(epp=dict(scorer_profiles=["kv_protective"], shed_profiles=tiers))
    spec = parse(doc)
    top = replace(top, mutable_scope="epp_full", current_epp=top.current_epp | tiers["open"] | dict(shed_rules=[]))
    # 三波各保留前 16 个 Batch 的原始需求和全部 Chat/Agent，四倍拉开到达间隔。
    high = [replace(r, arrival_s=r.arrival_s * 4) for r in _day(3)
            if r.req_class != "batch" or int(r.req_id.split("-")[-1]) < 16]
    low = high[::2]
    day = archive_day(SingleDay(high), work / "days", "2026-12-08")
    bridge = DynamoBridge(JsonlScalerSignalSink(out))
    timeline = []

    def sample(label, requests):
        stats = _features(requests, START + len(timeline) * WINDOW)
        m = _metrics(Replay(spec, top, requests), top)
        stats = replace(stats, observed_ttft_p99_ms=m["chat_ttft_ms_p99"],
                        observed_tbt_p99_ms=m["chat_tbt_ms_p99"])
        signal = bridge.evaluate_capacity(stats, top, protected=top.current_epp["shed_enabled"],
                                          low_priority_shed_rate=m["batch_shed_rate"],
                                          kv_usage=m["kv_cache_usage_perc_peak"])
        timeline.append(dict(phase=label, gpus=top.gpu_count, requests=len(requests), protected=top.current_epp["shed_enabled"],
                             metrics=m, signal=signal.to_dict() if signal else None))
        return signal

    sample("低载", low)
    sample("负载翻倍", high)
    protect = advise(spec, top, day)
    assert protect["action"] == "recommend_change"
    top = DeployedTopology.from_dict(protect["recommended_topology"])
    assert top.current_epp["shed_enabled"]
    first_signal = sample("卡内保护", high)
    assert first_signal is None
    signal = sample("持续缺口", high)
    assert signal and signal.suggested_delta_gpus == 4
    event = PlannerAllocationEvent("planner-8", signal.timestamp, top.topology_id,
                                   top.gpu_count + signal.suggested_delta_gpus, "cluster_aggregated",
                                   None, None, "模拟 Planner 完成同型号扩容")
    top = bridge.on_planner_allocation(event, top)
    sample("扩容后沿用保护", high)
    recover = advise(spec, top, day)
    assert recover["action"] == "recommend_change"
    top = DeployedTopology.from_dict(recover["recommended_topology"])
    assert not top.current_epp["shed_enabled"]
    final_signal = sample("恢复吞吐", high)
    assert final_signal is None
    for i in (0, 2, 3, 4, 5):
        m = timeline[i]["metrics"]
        assert m["chat_ttft_ms_p99"] <= 1000 and m["chat_tbt_ms_p99"] <= 180 and m["chat_admit_rate"] >= .99
    assert timeline[-1]["metrics"]["batch_goodput_rps"] > timeline[2]["metrics"]["batch_goodput_rps"]
    json_file(out / "allocation.json", event.to_dict())
    json_file(out / "capacity_windows.json", timeline)
    json_file(out / "capacity_advice.json", {label: {k: advice[k] for k in (
        "action", "diff", "candidates_count", "current_eval", "recommended_eval")}
        for label, advice in (("four_gpu", protect), ("eight_gpu", recover))})


def run(out, *, online=True, dynamo=True, requests=None, catalog=None, window_s=32., step_s=32.):
    """在独立沙箱完成演练，再发布可重复比对的文件；既有审计只允许相同内容。"""
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        result = work / "results"
        result.mkdir()
        if online:
            if requests is not None:
                replay_records(work, result, requests, catalog, window_s, step_s)
            else:
                online_demo(work, result)
        if dynamo:
            dynamo_demo(work, result)
        if online and dynamo:
            mixed = ROOT / "search/results/2026-12-07_stage7b1_offline/mixed/recommendation.json"
            (result / "priority_bands.yaml").write_text(render_epp_config(read(mixed), include_priority_bands=True))
            json_file(result / "sha256.json", {f.name: digest(f) for f in sorted(result.iterdir())})
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        with locked(out):
            for f in result.iterdir():
                dest = out / f.name
                if dest.exists() and f.read_bytes() != dest.read_bytes():
                    raise ValueError(f"{dest} 已有不同的回放结果，请使用独立目录")
            for f in sorted(result.iterdir(), key=lambda f: f.name == "sha256.json"):
                if not (out / f.name).exists():
                    atomic_write(out / f.name, f.read_bytes())
    return out


def main(out=OUT):
    return run(out)


if __name__ == "__main__":
    print(main())
