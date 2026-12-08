"""从拉回的阶段 2B 测点重建分析、三张主图和报告引用的证据表。"""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import StatisticsError, correlation

from bench.benchmark import percentile

from . import analyze, plot
from .schema import iterations, objects

CASES = {"observed": ("observed", "4.0"), "observed-repeat": ("observed", "4.0"),
         "default-long": ("observed", "4.0"), "seq32": ("seq32", "0.9"),
         "seq64": ("b8192", "0.9"), "seq256": ("seq256", "0.9"), "stress": ("seq256", "1.5")}
CASES.update({f"tail{b}": (f"b{b}", "4.0") for b in (1024, 2048)})
BUDGETS = (512, 1024, 2048, 8192)
for budget in BUDGETS:
    CASES[f"b{budget}"] = (f"b{budget}", "4.0")
PREFIX = [*map(str, plot.GROUPS), "minecraft"]
for group in PREFIX:
    CASES[f"on-{group}"] = ("observed", "1.5")
    for mode, service in (("on1", "observed"), ("off1", "cache-off")):
        CASES[f"{mode}-{group}"] = (service, "1.0")


def read(folder, kind):
    return list(objects(folder / (kind + ".jsonl")))


def stalls(folder):
    reqs = read(folder, "requests")
    gaps = read(folder, "itl")
    steps = {s["step_id"]: s for s in read(folder, "iterations")}
    short = [g for g in gaps if not g["is_long"] and g["match"] == "request"]
    p99 = percentile([g["itl_ms"] for g in short], 99)
    typical = min(short, key=lambda g: abs(g["itl_ms"] - p99))
    classes = Counter(bool(steps[g["step_id"]]["num_prefill_reqs"]) for g in gaps if g["step_id"] is not None)
    worst_ttft = []
    for long in (False, True):
        rows = [r for r in reqs if r["is_long"] == long]
        worst = max(rows, key=lambda r: r["ttft_ms"])
        worst_ttft.append(dict(id=worst["id"], is_long=long, ttft_ms=worst["ttft_ms"], queue_ms=worst["queue_ms"],
                               after_admit_ms=1000 * (worst["first_s"] - worst["admitted_s"]),
                               ttft_p99=percentile([r["ttft_ms"] for r in rows], 99),
                               itl_p99=percentile([g["itl_ms"] for g in gaps if g["is_long"] == long], 99)))
    all_ttft = sorted(reqs, key=lambda r: r["ttft_ms"], reverse=True)
    tail = [{k: r[k] for k in ("id", "ttft_ms", "queue_ms", "send_to_admit_ms", "is_long")} for r in all_ttft[:4]]
    slowest = all_ttft[0]
    end = slowest["admitted_s"]
    start = end - slowest["queue_ms"] / 1000
    waiting = [s for s in steps.values() if start < s.get("schedule_decision_s", s["ts_wall_s"]) < end
               and s["num_scheduled_tokens"]]
    full = [s for s in waiting if s["num_running_reqs"] == 64]
    queue_detail = dict(id=slowest["id"], steps=len(waiting), at_limit=len(full),
                        duration_of_full_steps_ms=sum(s["step_duration_ms"] for s in full),
                        queue_ms=slowest["queue_ms"], after_admit_ms=(slowest["first_s"]-end)*1000,
                        slowest_active=[{k: s[k] for k in ("step_id", "num_prefill_tokens", "step_duration_ms")}
                                        for s in sorted(waiting, key=lambda s: -s["step_duration_ms"])[:3]])
    return dict(representative=typical, types_at_itl=dict(classes), tail_ttft=tail, long_short=worst_ttft,
                slowest_queue=queue_detail,
                waiting_peak=max(s["num_waiting_reqs"] for s in steps.values()))


def pressure(folder):
    rows = read(folder, "iterations")
    def snapshot(s):
        return {k: s[k] for k in ("step_id", "num_running_reqs", "num_waiting_reqs", "kv_blocks_used",
                                  "kv_blocks_total", "num_prefill_tokens", "num_decode_tokens")}
    near = [r for r in rows if r["num_running_reqs"] == 27 and r["num_waiting_reqs"]]
    entries, events = [], []
    for i, row in enumerate(rows):
        prev = rows[max(0, i-1)]
        if prev["num_running_reqs"] <= 27 < row["num_running_reqs"]:
            entries.append(dict(before=snapshot(prev), after=snapshot(row), admissions=row["admissions"]))
        if row["preempted_reqs"]:
            events.append(dict(before=snapshot(prev), after=snapshot(row), victims=row["preempted_reqs"]))
    return dict(near_27_steps=len(near), near_27_peak=snapshot(max(near, key=lambda r: r["kv_blocks_used"])) if near else None,
                running_histogram=dict(Counter(s["num_running_reqs"] for s in rows if s["num_scheduled_tokens"])),
                transitions_above_27=entries, preemptions=events,
                resumed_tokens=sum(r["reused_tokens"] for s in rows for r in s.get("resumptions", [])))


def costs(batches):
    groups = {"all": batches, "with_prefill": [s for s in batches if s["num_prefill_reqs"]],
              "decode_only": [s for s in batches if not s["num_prefill_reqs"]]}
    result = {}
    for name, rows in groups.items():
        ms = [r["step_duration_ms"] for r in rows]
        values = {}
        for k in ("num_decode_tokens", "num_prefill_tokens", "kv_tokens_sum", "kv_tokens_max"):
            try:
                values[k] = correlation(ms, [s[k] for s in rows])
            except StatisticsError:
                values[k] = None
        result[name] = dict(count=len(rows), pearson=values)
    return result


def build(root, out):
    out.mkdir(exist_ok=False, parents=True)
    summaries, evidence, batches = {}, {}, []
    cases = dict(CASES)
    if (root / "raw/gate-final").is_dir():
        cases["gate-final"] = ("gate-final", "4.0")
    for service in {service for service, _ in cases.values()}:
        first = next(iterations(root / f"services/{service}/iterations.jsonl"))
        if first["step_id"] != 0:
            raise ValueError(f"{service} 原始服务端 trace 缺少文件起点")
    for label, (service, rate) in cases.items():
        folder = out / label
        if label.startswith(("on1-", "off1-")):
            folder = out / "prefix" / label.replace("1-", "-")
        elif label.startswith("on-"):
            folder = out / "pilot" / label
        dataset = root / f"inputs/{label}.jsonl"
        result = analyze.analyze(root / "raw" / label, rate, root / f"services/{service}/iterations.jsonl", folder, dataset)
        if result["finished_reqs"] != result["client"]["sent"] or result["admissions_matched"] != result["client"]["sent"]:
            raise ValueError(f"{label} 首次准入或完成数与客户端不符")
        if not result["preemptions"] and result["prefill_tokens"] + result["cached_tokens"] != result["prompt_tokens"]:
            raise ValueError(f"{label} 未抢占测点的 prefill 实算量加准入命中量与输入 token 总数不符")
        if result["preemptions"] != result["counter_preemptions"]:
            raise ValueError(f"{label} 抢占事件数与计数器不符")
        if label.startswith(("on1-", "off1-", "on-")) and result["prefix_hits"] not in (None, result["cached_tokens"]):
            raise ValueError(f"{label} 首次准入命中与 Prometheus 增量不符")
        summaries[label] = result
        if label in [f"b{v}" for v in BUDGETS]:
            evidence[label] = stalls(folder)
            batches.extend(s for s in read(folder, "iterations") if s["num_scheduled_tokens"])
        if label in ("tail1024", "tail2048"):
            evidence[label] = stalls(folder)
        if label in ("seq32", "seq64", "seq256", "default-long", "stress"):
            evidence[label] = pressure(folder)
    evidence["cost"] = costs(batches)
    plot.sarathi(out / "b512", out / "b8192", out)
    plot.preemption([out / n for n in ("seq32", "seq64", "stress")], out)
    for group in PREFIX:
        lists = []
        for mode in ("on1", "off1"):
            rows = objects(root / f"inputs/{mode}-{group}.jsonl")
            lists.append([(r["id"], {k: v for k, v in r["request"].items() if k != "cache_salt"}) for r in rows])
        if lists[0] != lists[1]:
            raise ValueError(f"{group} 前缀开关实验的请求体不一致")
    plot.prefix(out / "prefix", out)
    for name, data in (("measurements", summaries), ("evidence", evidence)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.root, args.out)
