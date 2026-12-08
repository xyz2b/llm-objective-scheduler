"""从一组扫描和复跑的原始目录重新生成曲线、负载摘要和逐指标偏差。"""
import argparse
import csv
import json
from pathlib import Path

from benchmark import percentile, plot


def read_scans(directories, *, summary_only=False):
    rates = {}
    for directory in directories:
        with (directory / "summary.csv").open() as f:
            for row in csv.DictReader(f):
                rate = row["rate"]
                if rate in rates:
                    raise ValueError(f"重复的速率 {rate}，请指定同一轮扫描")
                data = {k: (float(v) if v else None) for k, v in row.items()
                        if k not in {"rate", "model"}}
                if summary_only:
                    rates[rate] = dict(model=row["model"], rate=rate, **data)
                    continue
                raw = [json.loads(line) for line in (directory/f"rate_{rate}.jsonl").read_text().splitlines()]
                ok = [r for r in raw if not r["error"]]
                if len(raw) != data["sent"] or len(ok) != data["ok"]:
                    raise ValueError(f"{directory} 速率 {rate} 原始条数与 CSV 不一致")
                samples = [json.loads(line)["values"] for line in
                           (directory/f"rate_{rate}_metrics.jsonl").read_text().splitlines()]
                queue = [s["num_requests_waiting"] for s in samples if "num_requests_waiting" in s]
                kv = [s["kv_cache_usage_perc"]*100 for s in samples if "kv_cache_usage_perc" in s]
                queries = data["prefix_cache_queries_total_delta"]
                hits = data["prefix_cache_hits_total_delta"]
                rates[rate] = dict(model=row["model"], rate=rate, **data,
                    input_p50=percentile([r["input_tokens"] for r in ok], 50),
                    output_p50=percentile([r["output_tokens"] for r in ok], 50),
                    output_p99=percentile([r["output_tokens"] for r in ok], 99),
                    reasoning_requests=sum(r["reasoning_chunks"] > 0 for r in ok),
                    tool_requests=sum(r["tool_chunks"] > 0 for r in ok),
                    length_limited=sum(r.get("finish_reason") == "length" for r in ok),
                    dispatch_lag_p99_ms=percentile([(r["send_s"]-r["planned_s"])*1000 for r in raw], 99),
                    queue_nonempty_fraction=sum(q>0 for q in queue)/len(queue) if queue else None,
                    queue_p95=percentile(queue, 95), kv_p95_percent=percentile(kv, 95),
                    prefix_hit_fraction=hits/queries if queries and hits is not None else None)
    return rates


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--repeat", type=Path, nargs="*", default=[])
    parser.add_argument("--knee", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = read_scans(args.baseline)
    rows = [baseline[r] for r in sorted(baseline, key=float)]
    save(args.out/"observations.csv", rows)
    plot(rows, args.out/"curves.png", args.knee)
    comparisons = []
    for rate, repeat in read_scans(args.repeat, summary_only=True).items():
        first = baseline[rate]
        if repeat["model"] != first["model"]:
            raise ValueError("复跑模型与基线不同")
        for metric in first:
            if not (metric.startswith(("ttft_ms_", "tbt_ms_", "tpot_ms_", "e2e_ms_"))
                    or metric in {"requests_s", "output_tokens_s", "goodput_rps", "error_rate"}):
                continue
            a, b = first[metric], repeat[metric]
            diff = None if a is None or b is None else b - a
            pct = 100 * abs(diff/a) if a and diff is not None else 0 if diff == 0 else None
            comparisons.append(dict(rate=rate, metric=metric, first=a, repeat=b,
                                    change=diff, abs_percent=pct))
    if comparisons:
        save(args.out/"repeat.csv", comparisons)


if __name__ == "__main__":
    main()
