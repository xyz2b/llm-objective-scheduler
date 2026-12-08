"""读取 7C 原始 HTTP、Prometheus 样本与 EPP 事件，保留两个独立时钟。"""
from collections import Counter
from datetime import datetime
import ast
import json
from pathlib import Path

from bench.benchmark import percentile
from simulator.archive import ROOT
from simulator.cluster import EPPConfig, scores

RESULTS = ROOT / "search/results"
RAW = RESULTS / "2026-12-08_stage7c_a800"
OUT = RESULTS / "2026-12-08_stage7c_calib"
ABLATION = "block2_79_ablation_no_shed"
DEFAULT = "block1_79_base_default_epp"
RECOMMENDED = "block2_79_recommended"
# 服务进程按 reset_prefix_cache 切场；第一场 RR 使用新进程。
SEGMENTS = {"block1_73_rr": ("block1_servers", 0), "block1_73_epp": ("block1_servers_reset", 0),
            "block1_79_base_rr": ("block1_servers_reset", 1), DEFAULT: ("block1_servers_reset", 2),
            RECOMMENDED: ("block2_servers", 0), ABLATION: ("block2_servers", 1)}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def quantiles(values):
    return {f"p{p}": percentile(values, p) for p in (0, 50, 90, 99, 100)}


def ttft(row):
    return (row["first_s"] - row["send_s"]) * 1000


def server_counts(name):
    folder, segment = SEGMENTS[name]
    counts = []
    for path in sorted((RAW / folder).glob("gpu*.log")):
        parts = []
        for line in path.read_text().splitlines():
            if '"POST /reset_prefix_cache ' in line:
                parts.append(0)
            if '"POST /v1/chat/completions ' in line and "200 OK" in line:
                parts[-1] += 1
        counts.append(parts[segment])
    return counts


def default_waves(samples, client):
    # 服务日志的 HTTP 行没有时间戳；同一进程中 GET /metrics 的序号保留先后次序。
    stamps = []
    for path in sorted((RAW / SEGMENTS[DEFAULT][0]).glob("gpu*.log")):
        segment = path.read_text().split('"POST /reset_prefix_cache ')[-1]
        ordinal, http = 0, []
        for line in segment.splitlines():
            ordinal += '"GET /metrics ' in line
            if '"POST /v1/chat/completions ' in line and '200 OK' in line:
                http.append(ordinal)
        stamps.append(http)
    ticks = sorted(set(t for stream in stamps for t in stream))
    cuts = sorted(b for a,b in sorted(zip(ticks, ticks[1:]), key=lambda pair: pair[1]-pair[0])[-2:])
    waves = [[sum(low <= t < high for t in stream) for stream in stamps]
             for low, high in zip([0, *cuts], [*cuts, ticks[-1]+1])]
    assert [sum(wave) for wave in waves] == [48,48,48]
    # 独立的约 0.5 s 客户端采样，仅作 no-hit 条件下的打分反事实。
    snapshots = []
    for t in (1.2, 1.65, 2.5, 2.85):
        metric = []
        for stream in samples:
            v = next(r["values"] for r in reversed(stream) if r["time_s"] <= t)
            metric.append((v["num_requests_waiting"], v["num_requests_running"], v["kv_cache_usage_perc"]))
        snapshots.append(dict(client_time_s=t, waiting_running_kv=metric,
                              no_hit_scores=scores(EPPConfig(), metric, [0]*4, 1, 64)))
    return dict(http200_by_wave=waves, metrics_get_ordinals=stamps, ordinal_wave_starts=[ticks[0], *cuts],
                no_hit_snapshots=snapshots, arrivals_by_class=dict(Counter(r["req_class"] for r in client)))


def evidence(name, old, calibrated):
    folder = RAW / name
    client = rows(folder / "requests.jsonl")
    samples = [rows(p) for p in sorted(folder.glob("replica-*.jsonl"))]
    events = rows(RAW / (name + "_setup") / "epp.log")
    received, dispatched = {}, {}
    bands = Counter()
    for e in events:
        if e["body"] in ("EPP received request", "EPP sent request body response(s) to proxy"):
            group = received if e["body"] == "EPP received request" else dispatched
            group[e["eppRequestID"]] = datetime.fromisoformat(e["timestamp"]).timestamp()
        if e["body"].startswith("Priority band not provisioned"):
            bands[e["originalPriority"]] += 1
    assert received.keys() == dispatched.keys() and len(received) == len(client)
    origin = min(received.values())
    paired = [dict(epp_id=k, received_s=t-origin, forwarded_s=dispatched[k]-origin,
                   wait_ms=(dispatched[k]-t)*1000) for k, t in received.items()]
    # 三波 Chat 各自与同波 Batch/Agent 有超过 300 ms 间隔，可按窗口识别类别。
    chats = [r for r in paired if any(abs(r["received_s"] - x) < .09 for x in (.35, 1.55, 2.75))]
    assert len(chats) == sum(r["req_class"] == "chat" for r in client)
    sim = [{r["id"]: r for r in result.records} for result in (old, calibrated)]
    origin_client = min(r["planned_s"] for r in client)
    cmp = []
    for r in sorted(client, key=lambda r: r["send_s"]):
        k = r["id"]
        cmp.append(dict(id=k, req_class=r["req_class"], send_s=r["send_s"]-origin_client,
                        first_s=r["first_s"]-origin_client, end_s=r["end_s"]-origin_client,
                        old_admit_s=old.first_admit_s[k], old_first_s=sim[0][k]["first_s"], old_end_s=sim[0][k]["end_s"],
                        calibrated_first_s=sim[1][k]["first_s"], calibrated_end_s=sim[1][k]["end_s"],
                        real_ttft_ms=ttft(r), old_ttft_ms=ttft(sim[0][k]), calibrated_ttft_ms=ttft(sim[1][k]),
                        sim_first_admit_s=calibrated.first_admit_s[k], sim_dispatch_s=sim[1][k].get("dispatch_s")))
    timeline = []
    for second in range(int(max(max(r["end_s"], r["old_end_s"], r["calibrated_end_s"]) for r in cmp))+1):
        def during(t):
            return second <= t < second+1
        # 每个一秒区间取末次外部采样，并保留精确采样时刻。
        snapshot = []
        for stream in samples:
            obs = [s for s in stream if during(s["time_s"]-origin_client)]
            if obs:
                v = obs[-1]["values"]
                snapshot.append(dict(t=obs[-1]["time_s"]-origin_client, running=v["num_requests_running"],
                                     waiting=v["num_requests_waiting"], kv=v["kv_cache_usage_perc"]))
            else:
                snapshot.append(None)
        timeline.append(dict(second=second, received=sum(during(r["received_s"]) for r in paired),
                             forwarded=sum(during(r["forwarded_s"]) for r in paired),
                             backlog=sum(r["received_s"] < second+1 <= r["forwarded_s"] for r in paired),
                             chat_first=sum(r["req_class"] == "chat" and during(r["first_s"]) for r in cmp),
                             batch_done=sum(r["req_class"] == "batch" and during(r["end_s"]) for r in cmp),
                             old_batch_done=sum(r["req_class"] == "batch" and during(r["old_end_s"]) for r in cmp),
                             calibrated_batch_done=sum(r["req_class"] == "batch" and during(r["calibrated_end_s"]) for r in cmp),
                             replicas=snapshot))
    flags = next(e["flags"] for e in events if e["body"] == "Flags processed")
    folder_name, _ = SEGMENTS[name]
    startup_args = []
    for path in sorted((RAW / folder_name).glob("gpu*.log")):
        line = next(line for line in path.read_text().splitlines() if "non-default args: " in line)
        args = ast.literal_eval(line.split("non-default args: ", 1)[1])
        startup_args.append({k:args.get(k) for k in ("max_num_seqs", "max_num_batched_tokens", "scheduling_policy")})
    commands = [read(p) for p in sorted((RAW / folder_name).glob("gpu*.cmd.json"))]
    config = (RAW / (name + "_setup") / "epp.yaml").read_text()
    counts = server_counts(name)
    assert len(samples) == len(counts) == 4 and sum(counts) == len(client)
    waves = dict(waves=default_waves(samples, client)) if name == DEFAULT else {}
    return dict(**waves, startup_args=startup_args, server_logs=folder_name + "/gpu[0-3].log", http_200=counts, flow_fallback=dict(bands),
                refresh_ms=flags["refresh-metrics-interval"]/1e6, emit_scores=flags["emit-endpoint-scores"],
                priority_propagation="propagatePriority: true" in config, engine_policy=[
                    c[c.index("--scheduling-policy")+1] if "--scheduling-policy" in c else "fcfs" for c in commands],
                running_peak=[max(s["values"]["num_requests_running"] for s in stream) for stream in samples],
                waiting_peak=[max(s["values"]["num_requests_waiting"] for s in stream) for stream in samples],
                preemptions=[stream[-1]["values"]["num_preemptions_total"]-stream[0]["values"]["num_preemptions_total"]
                             for stream in samples],
                cache_hit_tokens=[stream[-1]["values"]["prefix_cache_hits_total"]-stream[0]["values"]["prefix_cache_hits_total"]
                                  for stream in samples],
                last_received_s=max(r["received_s"] for r in paired), last_forwarded_s=max(r["forwarded_s"] for r in paired),
                epp_wait_ms=quantiles([r["wait_ms"] for r in paired]),
                chat_epp_wait_ms=quantiles([r["wait_ms"] for r in chats]), per_second=timeline,
                epp_events=paired, client_sim_pairs=cmp)


if __name__ == "__main__":
    from .stage7c_calibration import aggregate, calibration_inputs
    OUT.mkdir(parents=True, exist_ok=True)
    aggregate(*calibration_inputs())

