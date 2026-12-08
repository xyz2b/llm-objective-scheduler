"""对同一实测行关联两版回放，并审计 mixed 三个预算的客户端、服务端与 GPU 原始采样。"""
import argparse
import csv
from dataclasses import replace
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from cost_model.model import CostModel
from observer.schema import objects
from sweep.results import csv_file, json_file
from .archive import REFERENCE, STAGE1, grid_case, read_csv
from .engine import simulate
from .calibrate import TARGETS, compare
from .compare_policies import RATES, experiment, workload


def compare_files(out, filename, keys, metrics):
    def index(path):
        records = read_csv(path / (filename + ".csv"))
        result = {tuple(r[k] for k in keys):r for r in records}
        if len(records) != len(result):
            raise ValueError(f"{filename} 行键重复")
        return result
    old, new = index(REFERENCE), index(out)
    if old.keys() != new.keys():
        raise ValueError(f"{filename} 两版档位不一致")
    comparisons = []
    for key, v2 in new.items():
        v1 = old[key]
        row = dict(zip(keys,key))
        for metric in metrics:
            if v1["real_"+metric] != v2["real_"+metric]:
                raise ValueError(f"{filename} 实测值不匹配 {key} {metric}")
            row["real_"+metric] = v2["real_"+metric]
            for label,r in (("v1",v1),("v2",v2)):
                row[label+"_"+metric] = r["sim_"+metric]
                row[label+"_error_pct_"+metric] = r["error_pct_"+metric]
        if filename == "stage1_slo_candidates":
            row.update({key+"_pass": float(row[key+"_ttft_ms_p99"]) <= 1000 for key in ("real","v1","v2")})
        comparisons.append(row)
    csv_file(out / (filename+"_v1_v2.csv"), comparisons)


def audit(out):
    by_id, results = {}, {}
    for r in read_csv(STAGE1 / "sweep_summary.csv"):
        config = r["config_id"]
        if r["phase"] != "grid" or r["workload"] != "mixed" or config not in (
                "b4096-s64","b8192-s64","b16384-s64"):
            continue
        directory = STAGE1 / "runs" / r["run_dir"] / "data"
        meta, = read_csv(directory / "summary.csv")
        start, duration = float(meta["start_s"]), float(meta["seconds"])
        epoch = float(meta["epoch_at_zero"]) + start
        client = sorted(objects(directory / "rate_4.0.jsonl"), key=lambda q:q["index"])
        ttft = np.array([q["first_s"] - q["send_s"] for q in client])
        server = list(objects(directory / "rate_4.0_metrics.jsonl"))
        waiting = [m["values"]["num_requests_waiting"] for m in server]
        busy_gpu = []
        with (directory / "gpu.csv").open() as f:
            for stamp,util,mem,watts,celsius,mhz in csv.reader(f, skipinitialspace=True):
                t = datetime.strptime(stamp,"%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=ZoneInfo("Asia/Shanghai"))
                if 0 <= t.timestamp() - epoch <= duration and float(util) >= 90:
                    busy_gpu.append([float(mhz),float(watts),float(celsius),t.timestamp()-epoch])
        gpu = np.array(busy_gpu)
        timeline = sorted(t-start for q in client for t in q["token_s"])
        output_gaps = sorted(((b-a,a) for a,b in pairwise(timeline)), reverse=True)
        by_id[config] = {q["id"]:dict(input=q["input_tokens"], output=q["output_tokens"],
                planned=q["planned_s"]-start, send=q["send_s"]-start, ttft=q["first_s"]-q["send_s"])
                          for q in client}
        results[config] = dict(source=r["run_dir"], requests=len(client), seconds=duration,
            gpu_busy_samples=len(gpu), sm_mhz_min_p10_p50_p90_max=np.percentile(gpu[:,0],[0,10,50,90,100]).tolist(),
            sm_below_2100_count=int((gpu[:,0]<2100).sum()),
            sample_50_60s=dict(sm_mhz_median=float(np.median(gpu[(gpu[:,3]>=50)&(gpu[:,3]<60),0])),
               waiting_mean=float(np.mean([m["values"]["num_requests_waiting"] for m in server
                                          if 50 <= m["time_s"]-start < 60]))),
            watts_p50=float(np.median(gpu[:,1])), temp_max=float(gpu[:,2].max()),
            ttft_s_p50_p90_p99_max=np.percentile(ttft,[50,90,99,100]).tolist(),
            ttft_s_median_by_25=[float(np.median(ttft[i:i+25])) for i in range(0,len(ttft),25)],
            max_send_lateness_ms=1000*max(q["send_s"]-q["planned_s"] for q in client),
            last_send_s=client[-1]["send_s"]-start, max_waiting=max(waiting),
            max_waiting_at_s=server[waiting.index(max(waiting))]["time_s"]-start,
            waiting_request_seconds=float(sum((b["time_s"]-a["time_s"])*a["values"]["num_requests_waiting"]
                                              for a,b in pairwise(server))),
            peak_running=max(m["values"]["num_requests_running"] for m in server),
            preempt_delta=server[-1]["values"]["num_preemptions_total"]-server[0]["values"]["num_preemptions_total"],
            longest_client_token_gaps_s=[dict(duration=delta,start=t) for delta,t in output_gaps[:5]],
            tail_ids=[client[i]["id"] for i in np.argsort(ttft)[-5:][::-1]])
    center = by_id["b8192-s64"]
    matched = []
    for req_id, q in center.items():
        row = dict(id=req_id, input_tokens=q["input"], output_tokens=q["output"])
        for name, data in sorted(by_id.items()):
            if data.keys() != center.keys() or (data[req_id]["input"],data[req_id]["output"]) != (q["input"],q["output"]):
                raise ValueError("三档请求流无法对齐")
            row.update({name+"_"+key:data[req_id][key] for key in ("send","planned","ttft")})
        matched.append(row)
    csv_file(out / "mixed_anomaly_requests.csv", matched)
    json_file(out / "mixed_anomaly.json", results)


def run(out):
    for name, keys in (("stage1_grid_calibration", ("workload","config_id")),
                       ("stage1_slo_candidates", ("workload","config_id","rate")),
                       ("stage1_4b_pilot", ("workload","config_id")),
                       ("stage2_mechanisms", ("case",))):
        compare_files(out, name, keys, TARGETS)
    audit(out)
    hinge = CostModel.load(out / "qwen3_32b_hinge_only.json")
    ablation = []
    for r in read_csv(STAGE1 / "sweep_summary.csv"):
        if r["phase"] in ("grid", "candidate"):
            requests, cfg, _ = grid_case(r)
            row = {k: r[k] for k in ("phase", "workload", "config_id", "rate")}
            compare(row, TARGETS, r, simulate(requests, cfg, hinge).summary)
            ablation.append(row)
    csv_file(out / "hinge_only_replay.csv", ablation)
    source = next(r for r in read_csv(STAGE1 / "sweep_summary.csv") if
                  (r["phase"], r["workload"], r["config_id"]) == ("grid","mixed","b2048-s64"))
    _, cfg, _ = grid_case(source)
    controls = []
    for load, rate in RATES.items():
        lifted = experiment(workload(rate), replace(cfg, policy="vtc"), version=1)
        for label, directory in (("v1_original", REFERENCE), ("v1_lift", None), ("v2_lift", out)):
            data = lifted if directory is None else next(r for r in read_csv(directory / "policy_comparison.csv")
                                                        if r["load"] == load and r["policy"] == "vtc")
            controls.append(dict(load=load, variant=label, **{k:data[k] for k in (
                "short_ttft_ms_p99","long_ttft_ms_p99","long_max_queue_ms","ttft_slo_fraction",
                "requests_s","jain_inverse_mean_ttft")}))
    csv_file(out / "vtc_ablation.csv", controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
