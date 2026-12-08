"""绘制阶段 2B 三张跨层对照图；输入为 observer.analyze 的逐测点产物。"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from bench.benchmark import percentile
from .schema import objects
from .workloads import GROUPS

for font in ("PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "Arial Unicode MS"):
    if font in font_manager.get_font_names():
        plt.rcParams["font.sans-serif"] = [font, *plt.rcParams["font.sans-serif"]]
        break
plt.rcParams["axes.unicode_minus"] = False


def save(fig, out, name):
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def sarathi(small, large, out):
    fig, axes = plt.subplots(3, 2, figsize=(13, 7), sharex="col", sharey="row", layout="constrained")
    for col, (budget, folder) in enumerate(((512, small), (8192, large))):
        steps = list(objects(folder / "iterations.jsonl"))
        short = [r for r in objects(folder / "itl.jsonl") if not r["is_long"]]
        candidates = [r for r in short if r["step_id"] is not None]
        if not candidates:
            raise ValueError(f"预算 {budget} 无可对齐的短请求 ITL")
        target = percentile([r["itl_ms"] for r in short], 99)
        example = min(candidates, key=lambda r: abs(r["itl_ms"] - target))
        center = example["end_s"]
        bounds = json.loads((folder / "analysis.json").read_text())
        lo = max(bounds["start_epoch_s"], min(center - 9, bounds["end_epoch_s"] - 18))
        hi = min(lo + 18, bounds["end_epoch_s"])
        selected = [s for s in steps if lo <= s["ts_wall_s"] <= hi]
        visible = [r for r in short if lo <= r["end_s"] <= hi]
        x = [s["ts_wall_s"] - lo for s in selected]
        axes[0, col].vlines(x, 0, [s["num_prefill_tokens"] for s in selected], color="#22745e")
        axes[1, col].scatter(x, [s["step_duration_ms"] for s in selected], s=9, color="#5259a7")
        axes[2, col].scatter([r["end_s"] - lo for r in visible], [r["itl_ms"] for r in visible],
                             s=5, alpha=.4, color="#ad5128", rasterized=True)
        longs = {r["engine_request_id"]: r for r in objects(folder / "requests.jsonl") if r["is_long"]}
        arrivals = [r["arrival_s"] - lo for r in longs.values() if lo <= r["arrival_s"] <= hi]
        admissions = [s for s in selected if any(a["req_id"] in longs for a in s.get("admissions", []))]
        axes[0, col].scatter([s["ts_wall_s"] - lo for s in admissions], [s["num_prefill_tokens"] for s in admissions],
                             marker="v", s=17, color="#36443a", label="含新准入长请求")
        peak = max((g for g in visible if g["step_id"] is not None), key=lambda g: g["itl_ms"])
        point = (peak["end_s"] - lo, peak["itl_ms"])
        axes[2, col].plot(*point, marker="o", ms=5, mfc="none", mec="#111111")
        axes[2, col].annotate(f"步 {peak['step_id']}，{peak['itl_ms']:.0f} ms", xy=point,
                              xytext=(.02, .88), textcoords="axes fraction", fontsize=8,
                              arrowprops=dict(arrowstyle="-", lw=.6))
        axes[0, col].plot(arrivals, [.96] * len(arrivals), "|", color="black",
                          transform=axes[0, col].get_xaxis_transform(), label="长请求发送")
        axes[0, col].legend(loc="upper right")
        axes[0, col].set_title(f"预算 {budget} · 从测点第 {lo - bounds['start_epoch_s']:.1f} 秒起")
        axes[2, col].set(xlabel="窗口内时间（秒）", xlim=(0, hi - lo))
    for ax, label in zip(axes[:, 0], ("本轮 prefill token", "本轮完成间隔（ms）", "短请求实测 ITL（ms）")):
        ax.set_ylabel(label)
    save(fig, out, "sarathi_timeline.png")


def preemption(folders, out):
    fig, axes = plt.subplots(2, len(folders), figsize=(5 * len(folders) + 2, 5.5),
                             sharex="col", squeeze=False, layout="constrained")
    for col, folder in enumerate(folders):
        steps = list(objects(folder / "iterations.jsonl"))
        origin = steps[0].get("schedule_decision_s", steps[0]["ts_wall_s"])
        x = [s.get("schedule_decision_s", s["ts_wall_s"]) - origin for s in steps]
        top, bottom = axes[:, col]
        top.plot(x, [100 * s["kv_usage_perc"] for s in steps], lw=1)
        title = {"seq32": "并发上限 32", "seq64": "并发上限 64", "stress": "并发上限 256 · 长输出"}.get(folder.name, folder.name)
        top.set(title=title, ylabel="KV 块占用（%）", ylim=(0, 105))
        for key, label in (("num_running_reqs", "运行"), ("num_waiting_reqs", "等待")):
            bottom.step(x, [s[key] for s in steps], where="post", lw=1, label=label)
        at = [event.get("ts_wall_s", step["ts_wall_s"]) - origin
              for step in steps for event in step["preempted_reqs"]]
        for ax in (top, bottom):
            ax.vlines(at, 0, 1, transform=ax.get_xaxis_transform(), color="#b64031", alpha=.45,
                      lw=.8, label="发生抢占")
        if col == len(folders) - 1:
            bottom.legend(loc="upper right")
        bottom.set(xlabel="相对时间（秒）", ylabel="请求数")
    save(fig, out, "preemption_timeline.png")


def change(old, new):
    return (new / old - 1) * 100 if old and new is not None else None


def prefix(root, out):
    labels = [*map(str, GROUPS), "minecraft"]
    table = []
    for label in labels:
        off, on = [json.loads((root / f"{mode}-{label}" / "analysis.json").read_text()) for mode in ("off", "on")]
        def inputs(mode):
            return {r["id"]: (r["input_tokens"], r["output_tokens"])
                    for r in objects(root / f"{mode}-{label}" / "requests.jsonl")}
        if inputs("off") != inputs("on") or off["theory_fraction"] != on["theory_fraction"]:
            raise ValueError(f"缓存开关的 {label} 数据集不一致")
        changes = {key: change(off["client"][key], on["client"][key]) for key in
                   ("ttft_ms_p50", "ttft_ms_p99", "tbt_ms_p99", "requests_s", "output_tokens_s")}
        table.append(dict(group=label, theory=on["theory_fraction"],
                          counter_on=on["counter_hit_fraction"], counter_off=off["counter_hit_fraction"],
                          admitted_on=on["admitted_hit_fraction"], admitted_off=off["admitted_hit_fraction"],
                          cached_tokens_on=on["cached_tokens"], cached_tokens_off=off["cached_tokens"],
                          prefill_saved=off["prefill_tokens"] - on["prefill_tokens"], change_pct=changes))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    a, b, c, d = axes.flat
    x = range(len(labels))
    for key, label, marker, size in (("theory", "输入前缀理论率", "D", 11), ("counter_on", "计数器 · 开", "s", 7),
                                    ("admitted_on", "准入 · 开", ".", 6), ("counter_off", "计数器 · 关", "x", 6),
                                    ("admitted_off", "准入 · 关", "+", 8)):
        values = [100 * r[key] if r[key] is not None else None for r in table]
        if any(v is not None for v in values):
            a.plot(x, values, marker=marker, ms=size, mfc="none" if marker in ("D", "s") else None,
                   lw=.8, label=label)
    a.set_ylabel("占比（%）")
    a.legend(fontsize=8)
    b.bar(x, [r["prefill_saved"] for r in table], color="#22745e")
    b.set_ylabel("减少的 prefill token 总数")
    for ax, fields in ((c, (("ttft_ms_p50", "TTFT P50"), ("ttft_ms_p99", "TTFT P99"), ("tbt_ms_p99", "ITL P99"))),
                       (d, (("requests_s", "请求/秒"), ("output_tokens_s", "输出 token/秒")))):
        for key, label in fields:
            ax.plot(x, [r["change_pct"][key] for r in table], marker="s" if key == "requests_s" else "o",
                    ms=9 if key == "requests_s" else 5, mfc="none" if key == "requests_s" else None, label=label)
        ax.axhline(0, lw=.7, color="gray")
        ax.legend(fontsize=8)
    c.set_ylabel("开启后的延迟变化（%）")
    d.set_ylabel("开启后的吞吐变化（%）")
    for ax in axes.flat:
        ax.set_xticks(x, ["0%", "50%", "80%", "95%", "Minecraft"])
    save(fig, out, "prefix_cache_comparison.png")
    (out / "prefix_cache_comparison.json").write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="kind", required=True)
    st = sub.add_parser("sarathi")
    st.add_argument("small", type=Path)
    st.add_argument("large", type=Path)
    pt = sub.add_parser("preemption")
    pt.add_argument("folders", type=Path, nargs="+")
    pc = sub.add_parser("prefix")
    pc.add_argument("root", type=Path)
    for parser in (st, pt, pc):
        parser.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.kind == "sarathi":
        sarathi(args.small, args.large, args.out)
    elif args.kind == "preemption":
        preemption(args.folders, args.out)
    else:
        prefix(args.root, args.out)
