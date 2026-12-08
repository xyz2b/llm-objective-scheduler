"""每个候选先测三档，再在同一引擎上用第四档逼近 TTFT SLO。"""
import argparse
import subprocess
import sys
from pathlib import Path

from results import collect, json_file
from run_sweep import HERE, load_plan


def fourth_rate(points, limit):
    rates = sorted(r for r, ttft in points)
    if len(set(rates)) != 3 or len(rates) != 3:
        raise ValueError("每个候选和负载需要三个不同的初始速率")
    passed = [r for r, ttft in points if ttft <= limit]
    if not passed:
        return round(min(rates) / 2, 6)
    lo = max(passed)
    hi = next((r for r in rates if r > lo), None)
    return round((lo + hi) / 2 if hi else lo * 1.2, 6)


def search(path):
    cfg = load_plan(path)
    root = cfg["output"]
    common = {k: cfg[k] for k in ("model", "series", "seed", "ttft_slo_ms", "tpot_slo_ms")}
    failures = []
    for i, entry in enumerate(cfg["grid"]):
        def execute(tasks, label, keep):
            target = root / f"candidate-{entry['id']}-{label}.json"
            json_file(target, common | {"output": ".", "grid": [entry | {"tasks": tasks}]})
            cmd = [sys.executable, str(HERE / "run_sweep.py"), str(target)]
            subprocess.run(cmd + (["--keep-server"] if keep else []), check=True)
        try:
            execute(entry["tasks"], "bracket", True)
            rows = [r for r in collect(root) if r["phase"] == "candidate" and
                    r["config_id"] == entry["id"] and all(r[k] == v for k, v in common.items())]
            extra = []
            for work in ("short", "long", "mixed"):
                jobs = [t for t in entry["tasks"] if t["workload"] == work]
                points = [(r["rate"], r["ttft_ms_p99"]) for r in rows if any(
                    all(r.get(k) == v for k, v in t.items()) for t in jobs)]
                extra.append(jobs[0] | {"rate": fourth_rate(points, cfg["ttft_slo_ms"])})
            execute(extra, "refined", i < len(cfg["grid"]) - 1)
        except subprocess.CalledProcessError:
            failures.append(entry["id"])
    if failures:
        raise RuntimeError("候选未完整运行 " + ", ".join(failures))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan", type=Path)
    search(ap.parse_args().plan)
