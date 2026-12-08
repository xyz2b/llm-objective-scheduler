"""按 benchmark 的 epoch 合并双层 trace，导出请求视图、逐 ITL 归因和测点摘要。"""
import argparse
import bisect
import csv
import json
import math
from collections import Counter
from pathlib import Path

from bench.benchmark import percentile, summarize, summarize_metrics

from .schema import finite, iterations, natural, objects, write_row


def ratio(a, b):
    return a / b if a is not None and b else None


def quantiles(values):
    return {f"p{p}": percentile(values, p) for p in (50, 99)}


def bench_inputs(folder, rate):
    raw = folder / f"rate_{rate}.jsonl" if folder.is_dir() else folder
    folder = raw.parent
    with (folder / "summary.csv").open() as f:
        summary, = (r for r in csv.DictReader(f) if r["rate"] == rate)
    rows = list(objects(raw))
    if not rows or int(summary["sent"]) != len(rows) or int(summary["ok"]) != len(rows):
        raise ValueError("客户端有错误或明细数量不符")
    if sorted(r["index"] for r in rows) != list(range(len(rows))) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("请求索引缺失或请求 ID 重复")
    seconds, epoch, start = (float(summary[k]) for k in ("seconds", "epoch_at_zero", "start_s"))
    if not all(map(math.isfinite, (seconds, epoch, start))) or seconds <= 0 or epoch <= 0:
        raise ValueError("客户端缺少有效的计时或 epoch")
    for row in rows:
        ts = row["token_s"]
        if (row["error"] or not ts or row["first_s"] != ts[0] or len(ts) != len(row["token_ids"])
                or len(ts) != row["output_tokens"] or not natural(row["input_tokens"]) or not finite(row["planned_s"])
                or not all(map(finite, [*ts, row["send_s"], row["end_s"]]))
                or not start <= row["send_s"] <= ts[0] <= ts[-1] <= row["end_s"] <= start + seconds + 1e-6
                or any(b < a for a, b in zip(ts, ts[1:]))):
            raise ValueError(f"客户端请求 {row['id']} 的状态、usage 或时钟不符")
    stats = summarize(rows, seconds)
    for k in ("requests_s", "output_tokens_s", "ttft_ms_p50", "ttft_ms_p99", "tbt_ms_p50", "tbt_ms_p99"):
        if stats[k] is not None and not math.isclose(stats[k], float(summary[k]), rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError(f"客户端明细与汇总 {k} 不符")
    samples = list(objects(folder / f"rate_{rate}_metrics.jsonl"))
    if len(samples) < 2 or any(s.get("error") for s in samples):
        raise ValueError("服务计数器采样不足或出错")
    metrics = summarize_metrics(samples)
    for name in ("prefix_cache_hits_total", "prefix_cache_queries_total", "num_preemptions_total"):
        values = [s["values"].get(name) for s in samples]
        if all(v is None for v in values):
            continue
        if any(not finite(v) or v < 0 for v in values) or any(b < a for a, b in zip(values, values[1:])):
            raise ValueError(f"服务计数器 {name} 缺失或重置")
    return rows, epoch, start, stats, metrics


def overlap_match(steps, ends, start, end, req_id=None):
    """最大正交叠，以完成时间排序。缺少请求 ID 的迭代只提供时间相关候选。"""
    best = None
    largest = 0
    for i in range(bisect.bisect_right(ends, start), len(steps)):
        step = steps[i]
        left = ends[i] - step["step_duration_ms"] / 1000
        if left >= end:
            break
        overlap = min(end, ends[i]) - max(start, left)
        if req_id is not None and (not step["num_decode_reqs"] or
                                   ("decode_req_ids" in step and req_id not in step["decode_req_ids"])):
            continue
        if overlap > largest:
            best, largest = step, overlap
    return best, largest * 1000


def merge_requests(raw, epoch, steps):
    admissions = {}
    for step in steps:
        for event in step.get("admissions", []):
            if event["req_id"] in admissions:
                raise ValueError("首次准入事件重复")
            admissions[event["req_id"]] = event
    ends = [s["ts_wall_s"] for s in steps]
    requests, intervals = [], []
    for row in sorted(raw, key=lambda r: r["index"]):
        times = row["token_s"]
        gaps = [(b - a) * 1000 for a, b in zip(times, times[1:])]
        req_id = row.get("engine_request_id", row["id"])
        event = admissions.get(req_id)
        send = epoch + row["send_s"]
        admitted = event["admitted_s"] if event else None
        first, end = epoch + times[0], epoch + row["end_s"]
        if event and not send <= admitted <= first:
            raise ValueError(f"请求 {req_id} 的准入时间落在发送至首 token 窗口外")
        # 阶段 1 混合集只有 256、4096 两种输入；采用同一长输入界限。
        is_long = row["input_tokens"] >= 4096
        requests.append(dict(id=row["id"], engine_request_id=req_id, index=row["index"],
                             planned_s=epoch + row["planned_s"], arrival_s=send, first_s=first, end_s=end,
                             token_s=[epoch + t for t in times],
                             input_tokens=row["input_tokens"], output_tokens=len(times), is_long=is_long,
                             ttft_ms=(times[0] - row["send_s"]) * 1000, e2e_ms=(row["end_s"] - row["send_s"]) * 1000,
                             tpot_ms=ratio((row["end_s"] - times[0]) * 1000, len(gaps)),
                             itl_p50_ms=percentile(gaps, 50), itl_p99_ms=percentile(gaps, 99),
                             itl_max_ms=max(gaps, default=None), admitted_s=admitted,
                             send_to_admit_ms=(admitted - send) * 1000 if event else None,
                             queue_ms=(admitted-event["enqueued_s"]) * 1000 if event and "enqueued_s" in event else None))
        for index, (a, b, ms) in enumerate(zip(times, times[1:], gaps), 1):
            step, overlap = overlap_match(steps, ends, epoch + a, epoch + b, req_id)
            wall_step, wall_ms = overlap_match(steps, ends, epoch + a, epoch + b)
            intervals.append(dict(wall_step_id=wall_step["step_id"] if wall_step else None,
                                  wall_prefill_tokens=wall_step["num_prefill_tokens"] if wall_step else None,
                                  wall_decode_tokens=wall_step["num_decode_tokens"] if wall_step else None,
                                  wall_overlap_ms=wall_ms, id=row["id"], token_index=index, start_s=epoch + a, end_s=epoch + b,
                                  itl_ms=ms, is_long=is_long, overlap_ms=overlap,
                                  match=("request" if "decode_req_ids" in step else "time") if step else None,
                                  **{k: step[k] if step else None for k in
                                     ("step_id", "step_duration_ms", "num_prefill_tokens", "num_decode_tokens")}))
    return requests, intervals


def step_stats(steps):
    active = [s for s in steps if s["num_scheduled_tokens"]]
    if not active:
        raise ValueError("测量窗口内没有调度 token，请核对 epoch 与 trace 文件")
    types = {}
    for label, group in (("with_prefill", [s for s in active if s["num_prefill_reqs"]]),
                         ("decode_only", [s for s in active if not s["num_prefill_reqs"]])):
        types[label] = dict(count=len(group), fraction=len(group) / len(active),
                            duration_ms=quantiles([s["step_duration_ms"] for s in group]))
    events = [e for s in steps for e in s["preempted_reqs"]]
    victims = Counter(e["req_id"] for e in events)
    lost = sum(e["computed_tokens_lost"] for e in events)
    tokens = sum(s["num_scheduled_tokens"] for s in active)
    repeated = step_equiv = time_equiv = touched = touched_ms = None
    if all("recomputed_tokens" in s for s in active):
        repeated = sum(s["recomputed_tokens"] for s in active)
        shares = [s["recomputed_tokens"] / s["num_scheduled_tokens"] for s in active]
        touched = sum(f > 0 for f in shares)
        touched_ms = sum(s["step_duration_ms"] for s in active if s["recomputed_tokens"])
        step_equiv = sum(shares)
        time_equiv = sum(f * s["step_duration_ms"] for s, f in zip(active, shares))
    return dict(steps=len(steps), active_steps=len(active), step_types=types,
                finished_reqs=sum(s["finished_reqs_count"] for s in steps),
                scheduled_tokens=tokens, prefill_tokens=sum(s["num_prefill_tokens"] for s in active),
                cached_tokens=sum(s["prefix_cached_tokens_admitted"] for s in steps),
                running_peak=max(s["num_running_reqs"] for s in steps),
                waiting=quantiles([s["num_waiting_reqs"] for s in steps]),
                kv_blocks_used_peak=max(s["kv_blocks_used"] for s in steps),
                preemptions=len(events), affected_requests=len(victims),
                preemption_histogram=dict(sorted(Counter(victims.values()).items())),
                computed_tokens_lost=lost, lost_fraction=lost / tokens, recomputed_tokens=repeated,
                estimated_extra_steps=step_equiv, estimated_extra_ms=time_equiv,
                steps_with_recompute=touched, duration_of_steps_with_recompute_ms=touched_ms,
                estimated_time_fraction=ratio(time_equiv, sum(s["step_duration_ms"] for s in active)))


def analyze(folder, rate, trace, out, dataset=None):
    raw, epoch, start, stats, metrics = bench_inputs(folder, rate)
    lo = epoch + start
    hi = lo + stats["seconds"]
    steps = [s for s in iterations(trace) if lo <= s["ts_wall_s"] <= hi]
    result = step_stats(steps)
    requests, gaps = merge_requests(raw, epoch, steps)
    matched = [g for g in gaps if g["step_id"] is not None]
    decode = [s for s in steps if s["num_decode_reqs"]]
    hits = metrics["prefix_cache_hits_total_delta"]
    queries = metrics["prefix_cache_queries_total_delta"]
    prompt = sum(r["input_tokens"] for r in raw)
    theory = None
    if dataset is not None:
        items = {r["id"]: r for r in objects(dataset)}
        measured = [items[r["id"]] for r in sorted(raw, key=lambda r: r["index"])]
        for r in raw:
            item = items[r["id"]]
            if (r["output_tokens"] != item["request"]["max_completion_tokens"] or
                    (item.get("input_tokens") is not None and item["input_tokens"] != r["input_tokens"])):
                raise ValueError(f"请求 {r['id']} 的实测长度与数据集不符")
        if all("reusable_tokens" in r for r in measured):
            if [r["id"] for r in measured] != list(items)[:len(raw)]:
                raise ValueError("理论复用率要求按数据集原序回放")
            theory = sum(r["reusable_tokens"] for r in measured) / prompt
    result.update(theory_fraction=theory, client={k: stats[k] for k in ("sent", "seconds", "requests_s", "output_tokens_s",
                        "ttft_ms_p50", "ttft_ms_p99", "tbt_ms_p50", "tbt_ms_p99")},
                  start_epoch_s=lo, end_epoch_s=hi, prompt_tokens=prompt, prefix_hits=hits, prefix_queries=queries,
                  counter_hit_fraction=ratio(hits, queries), admitted_hit_fraction=ratio(result["cached_tokens"], prompt),
                  counter_preemptions=metrics["num_preemptions_total_delta"],
                  queue_ms={k: quantiles([r["queue_ms"] for r in requests if r["is_long"] == flag
                                         and r["queue_ms"] is not None]) for k, flag in (("long", True), ("short", False))},
                  admissions_matched=sum(r["admitted_s"] is not None for r in requests),
                  alignment=dict(total_itls=len(gaps), zero_itls=sum(g["itl_ms"] == 0 for g in gaps),
                                 matched=len(matched), request_matched=sum(g["match"] == "request" for g in matched),
                                 step_ms=quantiles([s["step_duration_ms"] for s in decode]),
                                 client_itl_ms=quantiles([g["itl_ms"] for g in gaps]),
                                 paired_step_ms=quantiles([g["step_duration_ms"] for g in matched]),
                                 paired_abs_error_ms=quantiles([abs(g["step_duration_ms"] - g["itl_ms"]) for g in matched]),
                                 overlap_fraction=quantiles([g["overlap_ms"] / g["itl_ms"] for g in matched])),
                  top_stalls=sorted(gaps, key=lambda g: -g["itl_ms"])[:20])
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("requests", requests), ("iterations", steps), ("itl", gaps)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                write_row(stream, row)
    (out / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result


def overhead(baseline, observed, rate):
    original, _, _, a, _ = bench_inputs(baseline, rate)
    plugged, _, _, b, _ = bench_inputs(observed, rate)

    def signature(rows):
        min_start = min(r["planned_s"] for r in rows)
        return sorted((r["index"], r["id"], r["input_tokens"], r["output_tokens"], r["planned_s"] - min_start)
                      for r in rows)

    # 泊松计划相对预热结束的偏移在两个进程中不同，比较相邻计划间隔。
    first = signature(original)
    second = signature(plugged)
    if len(first) != len(second) or any(x[:4] != y[:4] or abs(x[4] - y[4]) > 1e-6 for x, y in zip(first, second)):
        raise ValueError("对照组请求顺序、长度或到达计划不一致")
    keys = ("requests_s", "output_tokens_s", "ttft_ms_p50", "tbt_ms_p50", "ttft_ms_p99", "tbt_ms_p99")
    change = {k: (b[k] / a[k] - 1) * 100 if a[k] and b[k] is not None else None for k in keys}
    return dict(baseline={k: a[k] for k in keys}, observed={k: b[k] for k in keys},
                delta_pct=change, within_5pct=all(change[k] is not None and abs(change[k]) <= 5 + 1e-9 for k in keys[:4]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("client", type=Path)
    run.add_argument("trace", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--dataset", type=Path)
    gate = sub.add_parser("overhead")
    gate.add_argument("baseline", type=Path)
    gate.add_argument("observed", type=Path)
    for parser in (run, gate):
        parser.add_argument("--rate", required=True)
    args = ap.parse_args()
    if args.action == "run":
        analyze(args.client, args.rate, args.trace, args.out, args.dataset)
    else:
        print(json.dumps(overhead(args.baseline, args.observed, args.rate), indent=2, allow_nan=False))
