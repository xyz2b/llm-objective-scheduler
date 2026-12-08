"""阶段 2B 专用服务进程的启动、就绪探测和关闭。"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from .run_case import URL
from .workloads import ROOT

sys.path.insert(0, str(ROOT / "sweep"))
import server


def start(folder, budget, seqs, cache, native=False):
    folder.mkdir(parents=True, exist_ok=False)
    cmd = server.command("qwen3-32b", dict(max_num_batched_tokens=budget, max_num_seqs=seqs))
    cmd[cmd.index("--port") + 1] = "18002"
    if not native:
        cmd += ["--scheduler-cls", "observer.plugin.ObserverScheduler"]
    cmd += ["--enable-prefix-caching" if cache == "on" else "--no-enable-prefix-caching"]
    env = dict(server.env(), PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
               OBSERVER_ITERATIONS=str(folder.resolve() / "iterations.jsonl"))
    server.gpu_idle()
    (folder / "command.json").write_text(json.dumps(cmd, indent=2))
    with (folder / "service.log").open("x") as f:
        proc = subprocess.Popen(cmd, start_new_session=True, stdout=f, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, env=env)
    (folder / "pid").write_text(str(proc.pid))
    deadline = time.monotonic() + 420
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            with urlopen(URL + "/v1/models", timeout=2) as r:
                if [m["id"] for m in json.load(r)["data"]] == ["qwen3-32b"]:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"服务未就绪，检查 {folder}/service.log")


def stop(folder):
    pid = int((folder / "pid").read_text())
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    if (os.getpgid(pid) != pid or "--port" not in argv or argv[argv.index("--port") + 1] != "18002"
            or str(ROOT / "models/Qwen3-32B") not in argv or "serve" not in argv):
        raise RuntimeError("服务进程身份不符")
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 75
    while server.start_tick(pid) is not None and time.monotonic() < deadline:
        time.sleep(1)
    server.gpu_idle()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    start_cli = sub.add_parser("start")
    start_cli.add_argument("folder", type=Path)
    start_cli.add_argument("budget", type=int)
    start_cli.add_argument("seqs", type=int)
    start_cli.add_argument("cache", choices=("on", "off"))
    start_cli.add_argument("--native", action="store_true")
    sub.add_parser("stop").add_argument("folder", type=Path)
    args = ap.parse_args()
    if args.action == "start":
        start(args.folder, args.budget, args.seqs, args.cache, args.native)
    else:
        stop(args.folder)
