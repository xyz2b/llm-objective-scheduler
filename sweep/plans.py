"""从人工选定的工作点和候选组合生成参数外循环配置。"""
import argparse
import math
from pathlib import Path

from results import json_file

N = {"short": 300, "long": 150, "mixed": 250}
BUDGETS = (512, 1024, 2048, 4096, 8192, 16384)
SEQS = (8, 16, 32, 64, 128, 256)


def plan(stage, rates, candidates=()):
    if len(rates) != 3 or any(not math.isfinite(v) or v <= 0 for v in rates):
        raise ValueError("依次提供 short、long、mixed 三个正工作速率")
    rates = dict(zip(N, rates))
    def tasks(phase, factors=(1,)):
        return [dict(phase=phase, workload=w, rate=round(rates[w]*f, 8), count=N[w])
                for w in N for f in factors]
    def entry(b, s):
        return dict(id=f"b{b}-s{s}", params=dict(max_num_batched_tokens=b, max_num_seqs=s))
    default = dict(id="default", params={})
    if stage == "repeat":
        grid = [default]
        jobs = [dict(phase=phase, workload="mixed", rate=rates["mixed"], count=N["mixed"])
                for phase in ("repeat1", "repeat2")]
        jobs.append(dict(phase="calibration", workload="long", rate=rates["long"], count=N["long"]))
    elif stage == "grid":
        grid = [entry(b, 64) for b in BUDGETS] + [entry(8192, s) for s in SEQS if s != 64]
        jobs = tasks(stage)
    elif stage == "candidate":
        if len(set(candidates)) != 3:
            raise ValueError("提供 3 个不同的人工候选组合，另自动加入默认配置")
        grid = [default] + [entry(*map(int, pair.split(","))) for pair in candidates]
        jobs = tasks(stage, (.72, .86, 1, 1.18))
    elif stage == "fp8":
        grid = [dict(id="default-fp8", params=dict(kv_cache_dtype="fp8"))]
        jobs = [dict(phase=stage, workload="long", rate=rates["long"], count=N["long"])]
    else:
        raise ValueError(stage)
    return dict(model="qwen3-32b", output="results/2026-11-23_stage1", grid=grid, tasks=jobs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["repeat", "grid", "candidate", "fp8"])
    ap.add_argument("--rates", type=float, nargs=3, required=True, metavar=("SHORT", "LONG", "MIXED"))
    ap.add_argument("--candidate", action="append", default=[], metavar="BUDGET,SEQS")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    json_file(a.out, plan(a.stage, a.rates, a.candidate))

