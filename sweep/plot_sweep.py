"""从已校验原始结果重建各阶段图表。"""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

from results import collect, csv_file, repro

WORKLOADS = ("short", "long", "mixed")
TTFT, ITL, REQS, OUT = "ttft_ms_p99", "tbt_ms_p99", "requests_s", "output_tokens_s"
LABEL = {TTFT: "TTFT P99 (ms)", ITL: "ITL P99 (ms)", REQS: "Requests/s", OUT: "Output tokens/s",
         "tbt_ms_p50": "ITL P50 (ms)", "ttft_ms_p50": "TTFT P50 (ms)",
         "num_requests_running_peak": "Peak running requests", "kv_cache_usage_perc_peak": "Peak KV usage (%)",
         "num_preemptions_total_delta": "Preemptions", "rate": "Offered requests/s",
         "max_num_seqs": "Max sequences", "max_num_batched_tokens": "Token budget"}
B, S = "max_num_batched_tokens", "max_num_seqs"
NAMES = {}
fonts = font_manager.get_font_names()
for font in ("Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei", "WenQuanYi Zen Hei", "Arial Unicode MS"):
    if font in fonts:
        plt.rcParams["font.sans-serif"] = [font, *plt.rcParams["font.sans-serif"]]
        LABEL.update({REQS: "实际请求吞吐（请求/秒）", OUT: "输出吞吐（token/秒）", "rate": "到达速率（请求/秒）",
                      B: "单轮 token 预算", S: "并发上限", "num_requests_running_peak": "同时运行的请求数峰值",
                      "kv_cache_usage_perc_peak": "KV 占用率峰值", "num_preemptions_total_delta": "抢占次数"})
        NAMES = {"short": "全短", "long": "全长", "mixed": "混合", "default": "默认配置", "1 s SLO": "1 秒延迟约束"}
        break


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def panels(out, name, series, x, metrics, order=None, annotate=False):
    if not series:
        return
    fig, axes = plt.subplots((len(metrics)+1)//2, 2, squeeze=False, figsize=(12, 3.8*((len(metrics)+1)//2)),
                             layout="constrained")
    for ax, (xkey, metric) in zip(axes.flat, [(x or a, b) for a, b in metrics]):
        for index, (label, values) in enumerate(series.items()):
            rows = sorted(values, key=lambda r: r[order or xkey])
            ax.plot([r[xkey] for r in rows], [r[metric] for r in rows], marker=("o", "s", "^", "D")[index % 4],
                    fillstyle="none" if index % 2 else "full", label=label, alpha=.85)
            if annotate:
                for r in rows:
                    ax.annotate(str(r[order]), (r[xkey], r[metric]), fontsize=7, xytext=(3, 4),
                                textcoords="offset points")
        ax.set(xlabel=LABEL.get(xkey, xkey), ylabel=LABEL.get(metric, metric))
        if name.startswith("slo_") and metric == TTFT:
            ax.axhline(1000, linestyle=":", color="black", label=NAMES.get("1 s SLO", "1 s SLO"))
        if xkey in (B, S):
            ticks = sorted({r[xkey] for values in series.values() for r in values})
            ax.set_xscale("log", base=2)
            ax.set_xticks(ticks, [str(t) for t in ticks])
        if metric == "kv_cache_usage_perc_peak":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=.24)
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    fig.savefig(out / (name + ".png"), dpi=150)
    plt.close(fig)


def series_by_load(rows, names=NAMES):
    return {f"{names.get(w, w)} · {r:g} req/s": v for (w, r), v in groups(rows, ("workload", "rate")).items()}


def best_table(rows):
    result = []
    for (workload,), points in groups(rows, ("workload",)).items():
        params = groups(points, (B, S, "kv_cache_dtype"))
        baseline = [r for r in points if r["default"]]
        for limit in (1000, 2000):
            passed = [r for r in points if r[TTFT] <= limit]
            for metric in (REQS, OUT):
                base = max((r for r in baseline if r[TTFT] <= limit), key=lambda r: r[metric], default=None)
                best = max(passed, key=lambda r: r[metric], default=None)
                row = dict(workload=workload, ttft_limit_ms=limit, objective=metric, configs=len(params),
                           min_rates_per_config=min(len({r["rate"] for r in v}) for v in params.values()),
                           default_tested=bool(baseline), min_observed_ttft_p99_ms=min(r[TTFT] for r in points))
                for prefix, point in (("best", best), ("baseline", base)):
                    row[prefix + "_feasible"] = point is not None
                    for k in ("config_id", B, S, "rate", REQS, OUT, TTFT, ITL, "tpot_ms_p99"):
                        row[prefix + "_" + k] = point[k] if point else None
                row["change_pct"] = 100*(best[metric]/base[metric]-1) if base and best else None
                result.append(row)
            if passed and any(r[TTFT] <= limit for r in baseline):
                break
    return result


def render(rows, out):
    if not rows:
        raise ValueError("没有可分析的已校验运行")
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out / "measured.csv", rows)
    phases = groups(rows, ("phase",))
    cal = phases[("calibration",)]
    series = {NAMES.get(k[0], k[0]): v for k, v in groups(cal, ("workload",)).items()}
    panels(out, "calibration", series, "rate", [(None, k) for k in (TTFT, ITL, REQS, OUT)])
    repeats = [r for r in rows if r["phase"] in ("repeat1", "repeat2")]
    if repeats:
        comparisons = []
        for (rate,), pair in groups(repeats, ("rate",)).items():
            if len(pair) == 2:
                comparisons.extend(dict(rate=rate, metric=k, deviation_pct=100*v, passed=v <= .05)
                                   for k, v in repro(pair).items())
        csv_file(out / "reproducibility.csv", comparisons, ["rate", "metric", "deviation_pct", "passed"])
    grid = phases[("grid",)]
    budget = [r for r in grid if r[S] == 64]
    seqs = [r for r in grid if r[B] == 8192]
    panels(out, "budget_workloads", series_by_load(budget), B,
           [(None, k) for k in ("ttft_ms_p50", TTFT, "tbt_ms_p50", ITL, REQS, OUT)])
    mixed = [r for r in budget if r["workload"] == "mixed"]
    panels(out, "mixed_ttft_itl", series_by_load(mixed), None,
           [("ttft_ms_p50", "tbt_ms_p50"), (TTFT, ITL)], order=B, annotate=True)
    splits = []
    for r in mixed:
        for kind in ("short", "long"):
            keys = ("sent", "ttft_ms_p50", TTFT, "tbt_ms_p50", ITL)
            splits.append({B: r[B], S: r[S], "workload": kind, "rate": r["rate"],
                           **{k: r[kind + "_" + k] for k in keys}})
    if splits:
        csv_file(out / "mixed_subsets.csv", splits)
        labels = {"short": "短请求子集", "long": "长请求子集"} if NAMES else {"short": "Short subset", "long": "Long subset"}
        panels(out, "mixed_subsets", series_by_load(splits, labels), B,
               [(None, k) for k in ("ttft_ms_p50", TTFT, "tbt_ms_p50", ITL)])
    panels(out, "seqs_throughput_latency", series_by_load(seqs), None,
           [(m, k) for m in (REQS, OUT) for k in (TTFT, ITL)], order=S, annotate=True)
    panels(out, "seqs_workloads", series_by_load(seqs), S,
           [(None, k) for k in (TTFT, ITL, REQS, "num_requests_running_peak", "kv_cache_usage_perc_peak",
                                "num_preemptions_total_delta")])
    candidates = phases[("candidate",)]
    if candidates:
        table = best_table(candidates)
        csv_file(out / "slo_best.csv", table)
        for (w,), subset in groups(candidates, ("workload",)).items():
            series = {NAMES.get(r[0], r[0]): v for r, v in groups(subset, ("config_id",)).items()}
            panels(out, "slo_" + w, series, "rate", [(None, k) for k in (TTFT, ITL, REQS, OUT)])
    for (phase,), subset in phases.items():
        if subset:
            csv_file(out / (phase + ".csv"), subset)
    for row in phases[("fp8",)]:
        control = [r for r in rows if r["default"] and r["workload"] == row["workload"] and
                   all(r.get(k) == row.get(k) for k in ("rate", "count", "duration", "seed", "dataset_sha256"))]
        csv_file(out / "fp8_comparison.csv", control + [row])
    pilot = {f"{NAMES.get(w, w)} · seqs={s} · {r:g} req/s": v for (w, s, r), v in
             groups(phases[("pilot",)], ("workload", S, "rate")).items()}
    panels(out, "pilot", pilot, B, [(None, k) for k in (TTFT, ITL, REQS, OUT)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", default="qwen3-32b")
    parser.add_argument("--series", default="main")
    args = parser.parse_args()
    rows = [r for r in collect(args.root) if r["model"] == args.model and r["series"] == args.series]
    render(rows, args.root / "analysis" / args.model / args.series)

