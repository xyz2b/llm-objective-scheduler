"""阶段 4 对照图。统一实测 / 模拟编码，数值取自相应 CSV。"""
import numpy as np
from observer.plot import plt, save

WORKLOADS = (("short", "全短"), ("long", "全长"), ("mixed", "混合"))
OBS, SIM = "#175881", "#c76526"
LABELS = (("real", "实测", OBS, "o-"), ("sim", "模拟", SIM, "s--"))


def calibration(out, grid, mechanisms, timeline, *, baseline=()):
    old = {(r["workload"], r["config_id"]): r for r in baseline}
    fig, axes = plt.subplots(3, 4, figsize=(16, 9.5), layout="constrained")
    for axrow, (kind, label) in zip(axes, WORKLOADS):
        group = [r for r in grid if r["workload"] == kind]
        for ax, param, held, metric, title in zip(axrow,
                ["max_num_batched_tokens"]*2 + ["max_num_seqs"]*2,
                ["max_num_seqs"]*2 + ["max_num_batched_tokens"]*2,
                ["ttft_ms_p99","tbt_ms_p99","requests_s","ttft_ms_p99"],
                ["P99 TTFT（秒）", "P99 ITL（毫秒）", "吞吐（请求/秒）", "P99 TTFT（秒）"]):
            budget = param == "max_num_batched_tokens"
            rows = sorted((r for r in group if int(r[held]) == (64 if budget else 8192)),
                          key=lambda r: int(r[param]))
            x = np.arange(len(rows))
            if old:
                divisor = 1000 if metric == "ttft_ms_p99" else 1
                ax.plot(x, [float(old[kind,r["config_id"]]["sim_"+metric])/divisor for r in rows],
                        ":", color="#666666", label="v1 模拟", lw=1.6)
            for key, name, color, style in LABELS:
                if old and key == "sim":
                    name = "v2 模拟"
                ax.plot(x, [r[key+"_"+metric]/(1000 if metric=="ttft_ms_p99" else 1) for r in rows],
                        style, color=color, label=name, ms=4)
            ax.set_xticks(x, [r[param] for r in rows], rotation=30, fontsize=8)
            ax.set(title=f"{label} · {title}", xlabel="token 预算（并发 64）" if budget else "并发上限（预算 8192）")
            ax.grid(axis="y", alpha=.2)
    axes[0,0].legend()
    fig.suptitle("阶段 1 主网格 · 预算与并发的权衡", fontsize=16)
    save(fig, out, "calibration_curves.png")

    fig, axes = plt.subplots(3, 1, figsize=(12, 8.7), sharex=True, layout="constrained")
    for ax, key, title in zip(axes, ("ttft_ms_p99","tbt_ms_p99","requests_s"),
                              ("P99 TTFT", "P99 ITL", "请求吞吐")):
        for (kind, label), color, marker in zip(WORKLOADS, (OBS, SIM, "#477d51"), ("o","s","^")):
            rows = [r for r in grid if r["workload"] == kind]
            if old:
                ax.plot(range(len(rows)), [float(old[kind,r["config_id"]]["error_pct_"+key]) for r in rows],
                        ":", color=color, lw=1.3, alpha=.75)
            ax.plot(range(len(rows)), [r["error_pct_"+key] for r in rows], marker=marker,
                    color=color, label=label, ms=5)
        for y in (-10,10):
            ax.axhline(y, ls="--", color="#be384a", lw=1)
        ax.axhline(0,color="#666",lw=.6)
        ax.set_ylabel(title+" 误差（%）")
    axes[0].legend(ncol=3)
    axes[-1].set_xticks(range(len(rows)), [r["config_id"].replace("b","").replace("-s"," / ") for r in rows],
                        rotation=25, ha="right")
    axes[-1].set_xlabel("token 预算 / 并发上限")
    title = "33 档相对误差 · 虚线为 ±10% 验收线"
    if old:
        title += " · 点线 v1，实线 v2"
    fig.suptitle(title, fontsize=16)
    save(fig, out, "calibration_errors.png")

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8), layout="constrained")
    for ax, (key, label, color, _) in zip(axes[0], LABELS):
        rows = [r for r in timeline if r["source"] == key]
        ax.plot([r["time_s"] for r in rows],[r["used"] for r in rows],color=color,lw=1.3)
        victims = [r for r in rows if r["preemptions"]]
        ax.scatter([r["time_s"] for r in victims],[r["used"] for r in victims],marker="v",s=28,
                   color="#be384a",label="发生抢占")
        ax.set(xlabel="自压测开始（秒）", ylabel="占用物理块数", title="高压抢占 · "+label, ylim=(0,1950))
        ax.legend()
    groups = ("0","50","80","95","minecraft")
    by_case = {r["case"]:r for r in mechanisms}
    for key, label, color, style in LABELS:
        axes[1,0].plot(groups,[100*by_case["prefix/on-"+g][key+"_hit_rate"] for g in groups],
                       style,color=color,label=label,ms=7 if key=="real" else 4)
        for metric, marker, name in (("ttft_ms_p99","o","TTFT"),("tbt_ms_p99","^","ITL")):
            gains = [100*(1-by_case["prefix/on-"+g][key+"_"+metric] /
                          by_case["prefix/off-"+g][key+"_"+metric]) for g in groups]
            axes[1,1].plot(groups,gains,marker+("-" if key=="real" else "--"),color=color,label=label+" "+name)
    axes[1,0].set(title="冷启动输入 · 前缀缓存命中",ylabel="命中 token / 查询 token（%）")
    axes[1,1].set(title="开启缓存相对关闭的延迟降幅",ylabel="P99 降幅（%）")
    for ax in axes[1]:
        ax.legend(fontsize=8)
        ax.set_xlabel("合成共享比例（%）及 Minecraft")
        ax.grid(axis="y",alpha=.2)
    save(fig, out, "mechanism_verification.png")


def policies(out, rows):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, metric, title, scale in zip(axes.flat,
            ("short_ttft_ms_p99","long_max_queue_ms","tbt_ms_p99","requests_s","ttft_slo_fraction","jain_inverse_mean_ttft"),
            ("短请求 P99 TTFT（秒）","长请求最大排队（秒）","总体 P99 ITL（毫秒）",
             "吞吐（请求/秒）","TTFT 达标率（%）","租户公平性（Jain 指数）"),
            (.001,.001,1,1,100,1)):
        for i, (load, label, color) in enumerate((("medium","中载",OBS),("overload","过载",SIM))):
            group = [r for r in rows if r["load"]==load]
            x = np.arange(len(group))
            ax.bar(x+(i-.5)*.36,[scale*r[metric] for r in group],.36,color=color,label=label)
        ax.set_xticks(x,[r["policy"].upper() for r in group])
        ax.set_title(title)
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend()
    fig.suptitle("五种 waiting 队列策略 · 同一 400 条请求的模拟结果",fontsize=16)
    save(fig, out, "policy_comparison.png")
