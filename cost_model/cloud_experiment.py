"""阶段 3 专用服务与实验组。服务、测点和回放均按顺序执行。"""
import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from observer.cloud import server
from observer.run_case import URL
from . import bench_skew, replay

DENSE = "qwen3-32b"
HYBRID = "qwen3.5-4b"


@contextmanager
def service(folder, model, budget, *, profiler=False, backend=None):
    folder.mkdir(parents=True)
    cmd = server.command(model, dict(max_num_batched_tokens=budget, max_num_seqs=64))
    cmd[cmd.index("--port")+1] = "18002"
    cmd.extend(["--scheduler-cls", "observer.plugin.ObserverScheduler", "--enable-prefix-caching"])
    if backend:
        cmd.extend(["--attention-backend", backend])
    if profiler:
        cmd.extend(["--profiler-config", '{"profiler":"cuda"}'])
    trace = folder/"iterations.jsonl"
    env = dict(server.env(), PYTHONPATH=str(Path.cwd()), PYTHONDONTWRITEBYTECODE="1",
               OBSERVER_ITERATIONS=str(trace), OBSERVER_CACHE_LAYOUT="1")
    (folder/"command.json").write_text(json.dumps(cmd, indent=2))
    server.gpu_idle()
    with (folder/"service.log").open("x") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    (folder/"pid").write_text(str(proc.pid))
    try:
        deadline = time.monotonic() + (180 if backend == "FLASHINFER" else 420)
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(URL+"/v1/models", timeout=1) as r:
                    if [m["id"] for m in json.load(r)["data"]] == [model]:
                        break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"{model} 未就绪或超出启动时限，见 {folder}/service.log")
        yield trace
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        server.gpu_idle()


def micro(case, model, trace, dest):
    print("开始", dest.name, case, flush=True)
    return asyncio.run(bench_skew.run(case, server.MODELS[model][0], model, URL, trace, dest))


def profile(root):
    with service(root/"profile-service", DENSE, 8192, profiler=True) as t:
        micro("B-b1", DENSE, t, root/"profile-warm")
        for case, delay, count in (("B-single-4096", 10, 12), ("B-16x2048", 14, 12), ("C-cold-4096", 1, 2)):
            body = json.dumps(dict(delay_iterations=delay, max_iterations=count)).encode()
            with urlopen(Request(URL+"/start_profile", body, {"Content-Type":"application/json"}),timeout=60):
                pass
            micro(case, DENSE, t, root/"profile-work")
            with urlopen(Request(URL+"/stop_profile", b""),timeout=60):
                pass


def dense_tail(root):
    t = root/"dense8192/iterations.jsonl"
    for case in [c for c in bench_skew.CASES if c.startswith("A")] + ["B-b17", "B-b24"]:
        micro(case, DENSE, t, root/"repeat")
    replay.run(Path("cost_model/datasets/unseen_trimodal.jsonl"), DENSE, t, root/"valid8192")
    dense2048(root)


def dense2048(root):
    from observer.cloud import stop
    stop(root/"dense8192")
    with service(root/"dense2048", DENSE, 2048) as t:
        micro("B-b1", DENSE, t, root/"warm2048")
        micro("C-chunks", DENSE, t, root/"matrix")
        replay.run(Path("cost_model/datasets/unseen_trimodal.jsonl"), DENSE, t, root/"valid2048")


def hybrid(root):
    with service(root/"hybrid32768", HYBRID, 32768) as t:
        micro("B-b1", HYBRID, t, root/"hybrid32768-warm")
        for case in ("B-b1","B-b8","B-b32","B-b64","B-16x256","B-16x2048","H-16x8192"):
            micro(case, HYBRID, t, root/"hybrid32768-matrix")
        for kind in ("mixed", "trimodal"):
            src = root/f"hybrid-{kind}.jsonl"
            replay.dataset(kind, server.MODELS[HYBRID][0], src)
            replay.run(src, HYBRID, t, root/f"hybrid-{kind}")


def flashinfer(root):
    with service(root/"flashinfer8192", DENSE, 8192, backend="FLASHINFER") as t:
        micro("B-b1", DENSE, t, root/"flashinfer-warm")
        for case in ("A2-uniform","A2-skew","A3-uniform","A3-skew"):
            micro(case, DENSE, t, root/"flashinfer-matrix")


def refine(root):
    with service(root/"refine8192", DENSE, 8192) as t:
        micro("B-b1", DENSE, t, root/"refine-warm")
        cases = [c for c in bench_skew.CASES if "peak" in c]
        cases += ["A1-uniform", "A1-skew", "A2-uniform", "A2-skew", "A3-uniform", "A3-skew"]
        for order in (cases, list(reversed(cases))):
            for case in order:
                micro(case, DENSE, t, root/"refine")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    actions = {"dense-tail":dense_tail,"dense2048":dense2048,"profile":profile,"hybrid":hybrid,
               "flashinfer":flashinfer,"refine":refine}
    p.add_argument("action", choices=actions)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    actions[args.action](args.root.resolve())
