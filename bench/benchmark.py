"""OpenAI Chat 流式回放。每个输出 ID 使用携带该 ID 的 SSE 帧在客户端的到达时间。"""
import argparse
import asyncio
import csv
import json
import math
import random
import re
import time
from pathlib import Path

try:
    import aiohttp
except ImportError:
    aiohttp = None

METRICS = {"num_requests_running", "num_requests_waiting", "kv_cache_usage_perc",
           "num_preemptions_total", "prefix_cache_hits_total", "prefix_cache_queries_total",
           "waiting_capacity", "waiting_deferred"}


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * pct / 100
    lo = math.floor(index)
    return ordered[lo] + (ordered[math.ceil(index)] - ordered[lo]) * (index - lo)


def summarize(records, elapsed, ttft_slo_ms=1000, tpot_slo_ms=50, *, output_offset_ms=0.):
    """输出端固定延迟只计入 TTFT/E2E，间隔直接使用引擎原始时间差。"""
    ok = [r for r in records if not r["error"]]
    summary = dict(sent=len(records), ok=len(ok), seconds=elapsed,
                   error_rate=(len(records)-len(ok))/len(records) if records else None,
                   requests_s=len(ok)/elapsed, output_tokens_s=sum(r["output_tokens"] for r in ok)/elapsed)
    intervals = [(b-a)*1000 for r in ok for a,b in zip(r["token_s"], r["token_s"][1:])]
    tpots = []
    satisfied = 0
    for r in ok:
        if r["output_tokens"] > 1:
            tpot = 1000 * (r["end_s"] - r["token_s"][0]) / (r["output_tokens"] - 1)
            tpots.append(tpot)
            ttft = 1000 * (r["token_s"][0] - r["send_s"]) + output_offset_ms
            satisfied += ttft <= ttft_slo_ms and tpot <= tpot_slo_ms
    summary.update(tpot_eligible=len(tpots), slo_met=satisfied, goodput_rps=satisfied / elapsed)
    for name, values, pcts in [
        ("ttft_ms", [(r["token_s"][0]-r["send_s"])*1000 + output_offset_ms for r in ok], (50, 90, 99)),
        ("tbt_ms", intervals, (50, 90, 99)),
        ("tpot_ms", tpots, (50, 99)),
        ("e2e_ms", [(r["end_s"]-r["send_s"])*1000 + output_offset_ms for r in ok], (50, 99))]:
        summary.update({f"{name}_p{p}": percentile(values, p) for p in pcts})
    return summary


async def request(session, url, model, item, now, planned, *, headers=None, endpoint=None, token_ids=True, on_tokens=None):
    body = dict(item["request"], model=model, stream=True,
                stream_options={"include_usage": True})
    if token_ids:
        body["return_token_ids"] = True
    row = dict(id=item["id"], planned_s=planned, send_s=now(), first_s=None, token_s=[], token_ids=[],
               end_s=None, input_tokens=None, output_tokens=None, error=None, multi_id_chunks=0,
               reasoning_chunks=0, tool_chunks=0)
    try:
        async with session.post(endpoint or url+"/v1/chat/completions", json=body, headers=headers) as res:
            row["http_status"] = res.status
            row["drop_reason"] = res.headers.get("x-llm-d-request-dropped-reason")
            if res.status != 200:
                raise ValueError(f"HTTP {res.status} {(await res.text())[:500]}")
            done = False
            async for line in res.content:
                arrived = now()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise ValueError(str(event["error"])[:500])
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    row["reasoning_chunks"] += bool(delta.get("reasoning") or delta.get("reasoning_content"))
                    row["tool_chunks"] += bool(delta.get("tool_calls"))
                    ids = choice.get("token_ids") or []
                    # 标准 OpenAI 流没有 token IDs，只记录首个有效增量，避免把帧间隔当作 TBT。
                    if not token_ids and not row["token_s"] and any(delta.get(k) for k in
                            ("content", "reasoning", "reasoning_content", "tool_calls")):
                        row["token_s"].append(arrived)
                    if not token_ids:
                        ids = []
                    if ids and on_tokens is not None:
                        on_tokens(row, arrived, len(ids))
                    row["token_s"].extend([arrived]*len(ids))
                    row["token_ids"].extend(ids)
                    row["multi_id_chunks"] += int(len(ids)>1)
                    if choice.get("finish_reason"):
                        row["finish_reason"] = choice["finish_reason"]
                if event.get("usage"):
                    usage = event["usage"]
                    row.update(input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"])
            if (not done or not row["token_s"] or not row["output_tokens"]
                    or (token_ids and len(row["token_ids"]) != row["output_tokens"])):
                raise ValueError(f"不完整的流或 token IDs 与 usage 不一致: {len(row['token_ids'])}/{row['output_tokens']}, DONE={done}")
    except (TimeoutError, aiohttp.ClientError, ValueError, KeyError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["first_s"] = next(iter(row["token_s"]), None)
    row["end_s"] = now()
    return row


def summarize_metrics(samples):
    result = {}
    for name in sorted(METRICS):
        values = [s["values"][name] for s in samples if name in s["values"]]
        if name.endswith("_total"):
            result[name + "_delta"] = values[-1] - values[0] if len(values) >= 2 else None
        else:
            result[name + "_peak"] = max(values, default=None)
    result["metrics_samples"] = len(samples)
    result["metrics_errors"] = sum(bool(s.get("error")) for s in samples)
    return result


async def sample_metrics(session, url, now, target, stop, interval, *, ready=None, on_sample=None):
    samples = []
    while True:
        sample = {"time_s": now(), "values": {}}
        try:
            async with session.get(url+"/metrics", timeout=aiohttp.ClientTimeout(total=5)) as r:
                r.raise_for_status()
                for line in (await r.text()).splitlines():
                    if not line.startswith("vllm:"):
                        continue
                    name = line.split("{", 1)[0].split()[0][5:]
                    if name == "num_requests_waiting_by_reason":
                        reason = re.search(r'[{,]reason="(capacity|deferred)"', line)
                        if reason:
                            name = "waiting_" + reason[1]
                    if name in METRICS:
                        sample["values"][name] = sample["values"].get(name,0) + float(line.split()[-1])
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            sample["error"] = str(exc)
        target.write(json.dumps(sample)+"\n")
        samples.append(sample)
        if on_sample is not None:
            on_sample(sample)
        if ready is not None:
            ready.set()
        if stop.is_set():
            return summarize_metrics(samples)
        try:
            await asyncio.wait_for(stop.wait(), interval)
        except TimeoutError:
            pass


def plot(summaries, path, knee=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [s for s in summaries if s["rate"] not in ("serial", "recorded")]
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
    rates = [float(s["rate"]) for s in rows]
    for ax, label, fields in zip(axes.flat, ["TTFT (ms)", "ITL (ms)", "Output (token/s)"],
            [["ttft_ms_p50", "ttft_ms_p99"], ["tbt_ms_p50", "tbt_ms_p99"], ["output_tokens_s"]]):
        for field in fields:
            label_text = "Output throughput" if field == "output_tokens_s" else field.rsplit("_",1)[-1].upper()
            ax.plot(rates, [s[field] for s in rows], "o-", label=label_text)
        if knee is not None:
            ax.axvline(knee, color="#a83a32", ls=":", label=f"Knee at {knee:g} req/s")
        ax.set(xlabel="Offered requests/s", ylabel=label)
        ax.grid(alpha=.25)
        if len(fields)>1 or knee is not None:
            ax.legend()
    ax = axes[1, 1]
    right = ax.twinx()
    ax.plot(rates, [100*s["kv_cache_usage_perc_peak"] if s["kv_cache_usage_perc_peak"] is not None
                    else float("nan") for s in rows], "o-", color="tab:blue")
    right.plot(rates, [s["num_requests_waiting_peak"] for s in rows], "s--", color="tab:orange")
    ax.set(xlabel="Offered requests/s", ylim=(0, 105))
    ax.set_ylabel("Peak KV use (%)", color="tab:blue")
    right.set_ylabel("Peak waiting requests", color="tab:orange")
    queue_max = max((s["num_requests_waiting_peak"] or 0 for s in rows), default=0)
    right.set_ylim(0, max(1, queue_max * 1.08))
    from matplotlib.ticker import MaxNLocator
    right.yaxis.set_major_locator(MaxNLocator(integer=True))
    if knee is not None:
        ax.axvline(knee, color="#a83a32", ls=":")
    if len(set(rates)) > 1:
        for panel in axes.flat:
            panel.set_xscale("log", base=2)
            panel.set_xticks(rates, [f"{rate:g}" for rate in rates])
    fig.suptitle(rows[0]["model"])
    fig.savefig(path, dpi=160)
    plt.close(fig)


async def main(args):
    url = args.base_url.rstrip("/")
    if args.dataset:
        items = [json.loads(line) for line in args.dataset.open()]
        if args.source_model:
            items = [r for r in items if r["request"].get("model")==args.source_model]
    else:
        rng = random.Random(args.seed)
        items = [dict(id=f"random-{i}", request=dict(messages=[{"role":"user", "content":
                 " ".join(str(rng.randrange(10000)) for _ in range(args.random_words))}],
                 temperature=0, max_tokens=args.random_output, ignore_eos=True)) for i in range(256)]
    if not items:
        raise ValueError("空数据集")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    (args.out/"config.json").write_text(json.dumps(meta, indent=2))
    summaries = []
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:
        for rate in args.rates.split(","):
            serial = rate=="serial"
            recorded = rate=="recorded"
            if recorded and (args.count != len(items) or not args.dataset):
                raise ValueError("recorded 需要带 arrival_s 的数据集，count 须等于行数")
            if not serial and not recorded and (not math.isfinite(float(rate)) or float(rate)<=0):
                raise ValueError("rate 必须为正数")
            order = list(items)
            if not recorded and not args.dataset_order:
                random.Random(args.seed).shuffle(order)
            if args.cache_salt:
                order = [dict(item, request=dict(item["request"], cache_salt=args.cache_salt + ":" + rate))
                         for item in order]
            arrival_rng = random.Random(args.seed+1)
            origin = time.perf_counter()
            now = lambda: time.perf_counter()-origin
            for i in range(args.warmup):
                item = order[0] if recorded else order[-1-i%len(order)]
                if args.cache_salt:
                    item = dict(item, request=dict(item["request"], cache_salt=f"{args.cache_salt}:warm:{rate}:{i}"))
                warm = await request(session,url,args.model,item,now,0)
                if warm["error"]:
                    raise RuntimeError("预热失败 "+warm["error"])
            jobs, completed = [], []
            tag = "rate_"+rate
            stop = asyncio.Event()
            with (args.out/(tag+"_metrics.jsonl")).open("w") as mf, (args.out/(tag+".jsonl")).open("w") as raw:
                monitor = asyncio.create_task(sample_metrics(session,url,now,mf,stop,args.metrics_interval))
                async def send(i, planned):
                    row = await request(session,url,args.model,order[i%len(order)],now,planned)
                    row["index"] = i
                    raw.write(json.dumps(row,separators=(",",":"))+"\n")
                    completed.append(row)
                start = now()
                epoch = time.time() - start
                i, planned = 0, start
                while args.count is None or i < args.count:
                    if recorded:
                        planned = start + order[i]["arrival_s"]
                    elif not serial:
                        planned += arrival_rng.expovariate(float(rate))
                    if args.seconds is not None and planned-start >= args.seconds:
                        break
                    if args.dataset_order and i >= len(order):
                        raise ValueError("有序回放耗尽独立请求，请扩大数据集")
                    await asyncio.sleep(max(0, planned-now()))
                    if serial:
                        await send(i, now())
                        planned = now()
                    else:
                        jobs.append(asyncio.create_task(send(i, planned)))
                    i += 1
                if args.seconds is not None:
                    await asyncio.sleep(max(0,start+args.seconds-now()))
                await asyncio.gather(*jobs)
                elapsed = now()-start
                stop.set()
                server_metrics = await monitor
            summary = dict(model=args.model, rate=rate, epoch_at_zero=epoch, start_s=start,
                           **summarize(completed, elapsed, args.ttft_slo_ms, args.tpot_slo_ms),
                           **server_metrics)
            summaries.append(summary)
            with (args.out/"summary.csv").open("w",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=summaries[0])
                writer.writeheader()
                writer.writerows(summaries)
            print(json.dumps(summary),flush=True)
    if not args.no_plot:
        plot(summaries,args.out/"curves.png",args.knee)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--cache-salt", help="按压测档位隔离缓存，预热独立加盐")
    ap.add_argument("--dataset-order", action="store_true", help="按数据集原序且不重复回放")
    ap.add_argument("--no-plot", action="store_true", help="由外层扫描器统一绘图")
    ap.add_argument("--source-model")
    ap.add_argument("--random-words",type=int,default=128)
    ap.add_argument("--random-output",type=int,default=64)
    ap.add_argument("--rates", required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--count",type=int)
    group.add_argument("--seconds",type=float)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--seed", type=int, default=206)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--metrics-interval", type=float, default=1)
    ap.add_argument("--ttft-slo-ms", type=float, default=1000)
    ap.add_argument("--tpot-slo-ms", type=float, default=50)
    ap.add_argument("--knee",type=float)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    if (args.count is not None and args.count<=0 or args.seconds is not None and args.seconds<=0 or
        args.warmup<0 or args.timeout<=0 or args.metrics_interval<=0 or
        not all(math.isfinite(v) and v >= 0 for v in (args.ttft_slo_ms, args.tpot_slo_ms))):
        ap.error("请求数、持续时间和超时必须为正，预热次数必须非负")
    asyncio.run(main(args))
