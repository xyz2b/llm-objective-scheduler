"""8C 真机总控与本地干跑共用的网关启动、观测和验收入口。"""

import argparse
import asyncio
from contextlib import asynccontextmanager, contextmanager, ExitStack
from datetime import date, datetime
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

try:
    import aiohttp
except ImportError:
    aiohttp = None

from apply.deployer import warmup_cluster
from apply.epp_config import render_endpoints_yaml
from apply.thermal import cool, thermal_gate
from apply.validate import source_hashes
from bench.benchmark import percentile, request
from cost_model.profile import ROOT
from observer.schema import objects
from sweep.results import digest, json_file
from .applier import atomic_write
from .live_runner import FAULT_TTFT_SLO_MS, LiveControlRunner, REPLICAS, URL, plot_compare
from .stage8c_prepare import OUT, manifest, read, verify
from .topology import read_yaml

LAB = Path(os.environ.get("LLM_LAB_DIR", os.environ.get("VLLM_LAB", "/opt/vllm-lab")))

# 独立会话和关闭的 SSH 文件描述符让看门狗在上传失败或控制端断连后继续计时。
WATCHDOG_SCRIPT = """set -e
test -x /usr/bin/shutdown
command -v setsid >/dev/null
nohup setsid sh -c 'sleep {seconds} && /usr/bin/shutdown' </dev/null >/dev/null 2>&1 &
echo $! > watchdog.pid"""
ARM_WATCHDOG = WATCHDOG_SCRIPT.format(seconds=7200)


@contextmanager
def process(cmd, log, cwd, env=None):
    with log.open("x") as stream:
        p = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        try:
            yield p
        finally:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=20)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()


def stage_bundle(src, dest, replicas=None):
    dest.mkdir()
    for name in ("epp_config.yaml", "endpoints.yaml", "vllm_launch_plan.json"):
        shutil.copyfile(src / name, dest / name)
    if replicas is None and (src / "recommendation.json").is_file():
        shutil.copyfile(src / "recommendation.json", dest / "recommendation.json")
    if replicas is not None:
        plan = read(dest / "vllm_launch_plan.json")
        plan.update(num_replicas=replicas, gpu_count=replicas, replicas=plan["replicas"][:replicas])
        json_file(dest / "vllm_launch_plan.json", plan)
        atomic_write(dest / "endpoints.yaml", render_endpoints_yaml(replicas).encode())


@asynccontextmanager
async def gateway(prep, active, folder, epp, envoy):
    args = [
        epp,
        "--config-file=" + str((active / "epp_config.yaml").resolve()),
        "--watch-config-file",
        "--grpc-port=9002",
        "--grpc-health-port=9003",
        "--health-checking",
        "--metrics-port=0",
        "--secure-serving=false",
        "--enable-pprof=false",
        "--tracing=false",
        "--drain-timeout=1s",
        "--refresh-metrics-interval=100ms",
        "--zap-log-level=2",
    ]
    with ExitStack() as stack:
        ep = stack.enter_context(process(args, folder / "epp.log", active))
        deadline = time.monotonic() + 30
        while True:
            if ep.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"EPP gRPC 启动失败，见 {folder}")
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", 9002)
                writer.close()
                await writer.wait_closed()
                break
            except OSError:
                await asyncio.sleep(0.1)
        gw = stack.enter_context(
            process(
                [envoy, "--disable-hot-restart", "--concurrency", "1", "-c", (prep / "envoy.json").resolve()],
                folder / "envoy.log",
                folder,
            )
        )
        async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=2)) as client:
            deadline = time.monotonic() + 30
            while True:
                if ep.poll() is not None or gw.poll() is not None:
                    raise RuntimeError(f"网关提前退出，见 {folder}")
                try:
                    async with client.get("http://127.0.0.1:19000/ready") as res:
                        ready = res.status == 200
                    if ready:
                        item = dict(
                            id="ready", request=dict(messages=[dict(role="user", content="ready")], max_tokens=2)
                        )
                        probe = await request(
                            client,
                            "",
                            "qwen3-32b",
                            item,
                            time.monotonic,
                            0,
                            endpoint=URL,
                            headers={"x-request-class": "chat", "x-stage8c-id": "ready"},
                        )
                        if not probe["error"]:
                            break
                except (aiohttp.ClientError, TimeoutError):
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Envoy → EPP → SSE 探针失败，见 {folder}")
                await asyncio.sleep(0.2)
        yield
        if ep.poll() is not None or gw.poll() is not None:
            raise RuntimeError("发流期间网关退出")


async def warmup_bundle(active, folder, tokenizer=None):
    from sweep.workloads import chat_encoder

    plan = read(active / "vllm_launch_plan.json")
    reps = plan["replicas"]
    endpoints = read_yaml((active / "endpoints.yaml").read_text())["endpoints"]
    urls = [f"http://{r['address']}:{r['port']}/v1/chat/completions" for r in endpoints]
    decoders = [f"http://127.0.0.1:{r['port']}/metrics" for r in reps if r.get("role") == "decode"]
    return await warmup_cluster(URL, model=plan["model"], num_replicas=len(reps), out=folder,
                         prefill_replicas=len(reps) - len(decoders) if decoders else None,
                         decode_replicas=len(decoders) or None, decoder_metrics_urls=decoders, replica_urls=urls,
                         encode=chat_encoder(tokenizer)[1] if tokenizer else None)


async def live_scene(prep, out, scene, mode, epp, envoy, *, window_s=None, gpu=False, tokenizer=None, warmup=True):
    cfg = read(prep / "scenarios.json")[scene]
    folder = out / f"{scene}-{mode}"
    folder.mkdir()
    active = folder / "active"
    stage_bundle(prep / "bundles" / cfg["bundle"], active, cfg.get("initial_replicas"))
    await reset_caches()
    async with gateway(prep, active, folder, epp, envoy):
        if warmup:
            await warmup_bundle(active, folder)
        runner = LiveControlRunner(
            prep, active, folder, scene, mode=mode, window_s=window_s, gpu=gpu, tokenizer=tokenizer
        )
        await runner.run()
        expected = sum(r["event"] in ("switch", "rollback") for r in runner.timeline)
        if expected:
            deadline = time.monotonic() + 5
            target = digest(active / "epp_config.yaml")[:12]
            while True:
                reloads = [r for r in objects(folder / "epp.log") if r.get("body") == "config reload completed"]
                if len(reloads) == expected and reloads[-1]["contentHash"] == target:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("EPP 未确认全部热切或最终文件哈希不符")
                await asyncio.sleep(0.05)
    return folder


async def reset_caches():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as client:
        for url in REPLICAS:
            async with client.post(url + "/reset_prefix_cache") as res:
                res.raise_for_status()
                if (await res.json()).get("success") is not True:
                    raise RuntimeError(f"前缀缓存重置失败 {url}")


def smi(field):
    return (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + field, "--format=csv,noheader,nounits"], text=True, timeout=15
        )
        .strip()
        .splitlines()
    )


def idle():
    deadline = time.monotonic() + 90
    while True:
        memory = list(map(int, smi("memory.used")))
        if memory == [0] * 4:
            return memory
        if time.monotonic() >= deadline:
            raise RuntimeError(f"四卡显存未归零 {memory}")
        time.sleep(1)


async def wait_backends(running, ports):
    deadline = time.monotonic() + 540
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as client:
        pending = set(ports)
        while pending:
            if any(p.poll() is not None for p in running):
                raise RuntimeError("服务提前退出，请核对各进程日志")
            for port in tuple(pending):
                try:
                    async with client.get(f"http://127.0.0.1:{port}/health") as res:
                        if res.status == 200:
                            pending.remove(port)
                except (OSError, aiohttp.ClientError, TimeoutError):
                    pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"尚未就绪的后端 {pending}")
            await asyncio.sleep(0.3)


@asynccontextmanager
async def engines(bundle, prep, out):
    plan = read(bundle / "vllm_launch_plan.json")
    out.mkdir()
    idle()
    env = os.environ | dict(
        PATH=str(prep / "bin") + os.pathsep + os.environ["PATH"],
        PYTHONDONTWRITEBYTECODE="1",
        VLLM_SERVER_DEV_MODE="1",
        UCX_NET_DEVICES="all",
    )
    try:
        with ExitStack() as stack:
            running, ports = [], []
            for i, rep in enumerate(plan["replicas"]):
                running.append(
                    stack.enter_context(process(rep["cmd"], out / f"gpu{i}.log", out, env | rep["env"]))
                )
                ports.append(rep["port"])
                if "sidecar_cmd" in rep:
                    cmd = rep["sidecar_cmd"]
                    running.append(stack.enter_context(process(cmd, out / f"sidecar{i}.log", out, env)))
                    ports.append(int(next(arg.split("=")[1] for arg in cmd if arg.startswith("--port="))))
            await wait_backends(running, ports)
            yield
    finally:
        json_file(out / "stopped.json", dict(memory_used_mib=idle()))


def gates(folder):
    results = {}
    for i in range(4):
        path = folder / f"gpu-{i}.csv"
        if not path.stat().st_size:
            raise RuntimeError(f"{path} 无采样")
        results[str(i)] = thermal_gate(path, max_temp_c=85, min_sm_mhz=1250, nominal_sm_mhz=1410, allow_idle=True)
    json_file(folder / "thermal.json", results)
    if any(r["passed"] is False for r in results.values()) or all(r["passed"] is None for r in results.values()):
        raise RuntimeError(f"{folder} 温频异常或缺少全场繁忙期样本")


async def counters(folder, tag):
    import re

    text = subprocess.check_output(["nvidia-smi", "nvlink", "-gt", "d"], text=True, timeout=10)
    (folder / (tag + "-nvlink.txt")).write_text(text)
    hardware, native = {}, {}
    for line in text.splitlines():
        if match := re.match(r"GPU (\d+):", line):
            gpu = match[1]
        if match := re.search(r"Link (\d+): Data (Tx|Rx): (\d+) KiB", line):
            hardware[f"{gpu}/{match[1]}/{match[2]}"] = int(match[3]) * 1024
    if {k.split("/")[0] for k in hardware} != set("0123"):
        raise ValueError("缺少 NVLink 硬件字节计数")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
        for i, url in enumerate(REPLICAS):
            async with client.get(url + "/metrics") as res:
                res.raise_for_status()
                prom = await res.text()
            (folder / f"{tag}-{i}.prom").write_text(prom)
            for name in (
                "nixl_bytes_transferred_sum",
                "nixl_num_failed_transfers_total",
                "nixl_xfer_time_seconds_count",
            ):
                vals = [
                    float(line.split()[-1]) for line in prom.splitlines() if line.startswith("vllm:" + name + "{")
                ]
                if vals:
                    native[f"{i}/{name}"] = sum(vals)
    return hardware | native


async def replay(prep, parent, name, bundle, trace, epp, envoy, tokenizer, *, approved=None, warmup=True, exact_warmup=False):
    from bench.cluster_replay import replay as run

    folder = parent / name
    folder.mkdir()
    active = folder / "active"
    stage_bundle(bundle, active)
    if approved:
        for key, checksum in read(approved / "advisory.json")["receipt"]["files_sha256"].items():
            src = approved / "export" / key
            if digest(src) != checksum or key != "epp_config.yaml":
                raise ValueError("审批回执与路由导出物不符")
            atomic_write(active / key, src.read_bytes())
    await reset_caches()
    cool(60)
    async with gateway(prep, active, folder, epp, envoy):
        if warmup:
            await warmup_bundle(active, folder, tokenizer if exact_warmup else None)
        before = await counters(folder, "before")
        args = argparse.Namespace(
            trace=trace,
            model="qwen3-32b",
            url=URL,
            replicas=REPLICAS,
            tokenizer=tokenizer,
            standard_openai=False,
            no_gpu=False,
            extended_gpu_fields=True,
            interval=0.5,
            out=folder / "bench",
            spec=prep / "objective.json",
        )
        result = await run(args)
        await asyncio.sleep(2)
        after = await counters(folder, "after")
    deltas = {k: v - before.get(k, 0) for k, v in after.items()}
    json_file(folder / "transfer.json", deltas)
    if any(c["other_error"] or c["http_429_shed"] for c in result["classes"].values()):
        raise RuntimeError(f"{name} 有流错误或非预期抛弃")
    if any(k.endswith("/nixl_num_failed_transfers_total") and v for k, v in deltas.items()):
        raise RuntimeError("NIXL 传输失败")
    decoders = [i for i, r in enumerate(read(active / "vllm_launch_plan.json")["replicas"]) if "sidecar_cmd" in r]
    if decoders and any(f"{i}/nixl_num_failed_transfers_total" not in after for i in decoders):
        raise RuntimeError("缺少 Decoder NIXL 失败计数器")
    if decoders and (
        not any(deltas.get(f"{i}/nixl_bytes_transferred_sum", 0) > 0 for i in decoders)
        or not any(v > 0 for k, v in deltas.items() if k.endswith("/Tx"))
    ):
        raise RuntimeError("缺少实际 P/D 传输字节")
    log = (folder / "epp.log").read_text()
    if "Priority band not provisioned" in log or "config reload failed" in log:
        raise RuntimeError(f"{name} 出现 EPP 配置告警")
    if name == "7.9" and sum(c["ok"] for c in result["classes"].values()) != 144:
        raise RuntimeError("7.9 基准样本数不符")
    gates(args.out)
    return result


def daily(prep, out, source, reviewer, *, topology=False):
    from .cli import main

    dest = out / ("daily-topology" if topology else "daily")
    dest.mkdir()
    today = date.today().isoformat()
    data = source / "bench" if topology else source
    if (data / "gpu-0.csv").exists():
        import csv
        from .archive import _gpu_rows

        with (data / "gpu.csv").open("x") as stream:
            writer = csv.writer(stream)
            writer.writerow(("timestamp_s", "gpu_index", "temp_c", "sm_mhz", "util_pct", "throttle_mask"))
            for i in range(4):
                for sample in _gpu_rows(data / f"gpu-{i}.csv"):
                    writer.writerow((sample.timestamp_s, i, sample.temp_c, sample.sm_mhz, sample.util_pct, sample.throttle_mask))
    main(
        [
            "run-daily",
            "--bundle",
            str(source / "active"),
            "--scope",
            "full_topology" if topology else "epp_routing_only",
            "--objective",
            str(prep / ("itl-objective.json" if topology else "objective.json")),
            "--requests",
            str(source / ("bench/requests.jsonl" if topology else "requests.jsonl")),
            "--archive-root",
            str(dest / "days"),
            "--date",
            today,
            "--out",
            str(dest),
        ]
    )
    decision = read(dest / "advisory.json")
    if decision["action"] == "recommend_change":
        main(["approve", "--advisory", str(dest), "--reviewer", reviewer, "--target-dir", str(dest / "export")])
        return dest
    return None


async def batches(prep, out, reviewer, *, warmup=True):
    from bench.benchmark import summarize

    epp, envoy = prep / "bin/epp-objective", LAB / "bin/envoy"
    tokenizer = LAB / "models/Qwen3-32B"
    ranks = []
    approved_layout = None
    deployed = False
    status = {}

    @contextmanager
    def record(name):
        try:
            yield
        except Exception as exc:
            outcome = dict(passed=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        else:
            outcome = dict(passed=True)
        path = out / name / "acceptance.json"
        if not outcome["passed"] or (path.parent.is_dir() and not path.exists()):
            path.parent.mkdir(exist_ok=True)
            json_file(path, outcome)
        status[name] = outcome
        json_file(out / "batch_status.json", status)

    async def measure(name, bundle, trace, *, approved=None):
        return await replay(prep, out, name, bundle, prep / "loads" / trace, epp, envoy, tokenizer, approved=approved, warmup=warmup)

    bundle = prep / "bundles/online"
    async with engines(bundle, prep, out / "online-engines"):
        with record("7.9"):
            await measure("7.9", prep / "bundles/no_shed", "business.jsonl")
        for scene, mode in [
            ("A", "controlled"),
            ("A", "static"),
            ("B", "controlled"),
            ("C", "controlled"),
            ("D", "controlled"),
        ]:
            with record(f"{scene}-{mode}"):
                cool(60)
                path = await live_scene(prep, out, scene, mode, epp, envoy, gpu=True, tokenizer=tokenizer, warmup=warmup)
                gates(path)
                check_scene(path)
        with record("A-compare"):
            plot_compare([out / "A-controlled", out / "A-static"], out / "A-compare.png")
        with record("B-rollback"):
            plot_compare([out / "B-controlled"], out / "B-rollback.png")
        if status["A-static"]["passed"]:
            approved = None
            with record("daily"):
                approved = daily(prep, out, out / "A-static", reviewer)
            if approved:
                with record("approved-replay"):
                    await measure("approved-replay", bundle, "business.jsonl", approved=approved)
                    deployed = True

    for name in ("agg8192", "agg1024", "2P2D", "3P1D", "1P3D"):
        bundle = prep / "bundles" / name
        async with engines(bundle, prep, out / (name + "-engines")):
            with record(name):
                result = await measure(name, bundle, "block3_load.jsonl")
                data = list(objects(out / name / "bench/requests.jsonl"))
                if len(data) != 48:
                    raise RuntimeError("缺少四卡排序样本")
                metrics = summarize(data, result["elapsed_s"])
                ranks.append(
                    dict(
                        topology=name,
                        tbt_ms_p99=metrics["tbt_ms_p99"],
                        output_tokens_s=metrics["output_tokens_s"],
                        within_100ms=metrics["tbt_ms_p99"] <= 100,
                    )
                )
            if name == "agg8192" and status[name]["passed"]:
                with record("daily-topology"):
                    review = daily(prep, out, out / name, reviewer, topology=True)
                    if review:
                        approved_layout = approval_bundle(review, bundle)
            if name in ("agg8192", "2P2D"):
                with record(name + "-waves"):
                    await measure(name + "-waves", bundle, "waves.jsonl")

        if approved_layout and approved_layout[0].split("-")[0] == name:
            label, approved = approved_layout
            with record("approved-" + label):
                target = out / name / "active"
                proof = {
                    key: digest(approved / key)
                    for key in ("epp_config.yaml", "endpoints.yaml", "vllm_launch_plan.json")
                }
                if status[name]["passed"] and all(digest(target / key) == sha for key, sha in proof.items()):
                    measured = name
                else:
                    measured = "approved-" + label
                    async with engines(approved, prep, out / (measured + "-engines")):
                        await measure(measured, approved, "block3_load.jsonl")
                if any(digest(out / measured / "active" / key) != sha for key, sha in proof.items()):
                    raise RuntimeError("实际部署与审批回执不一致")
                json_file(
                    out / "approval-proof.json",
                    dict(layout=label, files_sha256=proof, measurement=measured + "/bench/summary.json"),
                )
                deployed = True
    json_file(out / "ranking.json", sorted(ranks, key=lambda r: (not r["within_100ms"], -r["output_tokens_s"])))
    with record("waves-compare"):
        plot_waves(out)
    with record("approval"):
        if not deployed:
            raise RuntimeError("当日建议没有产生已验真的审批下发")
    failed = [name for name, outcome in status.items() if not outcome["passed"]]
    if failed:
        raise RuntimeError(f"验收未通过 {', '.join(failed)}，详见 batch_status.json")


def plot_waves(out, names=("agg8192", "2P2D"), *, archived=None):
    from collections import defaultdict
    from bench.benchmark import percentile
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    curves = dict(archived or {})
    for name, curve in curves.items():
        ax.plot(curve["second"], curve["chat_tbt_p99_ms"], label=name, ls="--", color="grey")
    for name in names:
        buckets = defaultdict(list)
        for r in objects(out / (name + "-waves") / "bench/requests.jsonl"):
            if r["req_class"] == "chat":
                for a, b in zip(r["token_s"], r["token_s"][1:]):
                    buckets[int(b)].append(1000 * (b - a))
        seconds = sorted(buckets)
        itl = [percentile(buckets[t], 99) for t in seconds]
        ax.plot(seconds, itl, label=name)
        curves[name] = dict(second=seconds, chat_tbt_p99_ms=itl)
    for n, t in enumerate((30, 90, 150), 1):
        ax.axvline(t, ls="--", color="grey")
        ax.annotate(f"8K wave {n}", (t, 1), xycoords=("data", "axes fraction"))
    ax.set(xlabel="Elapsed seconds", ylabel="Chat P99 TBT (ms)")
    ax.legend()
    fig.savefig(out / "waves.png", dpi=160)
    plt.close(fig)
    json_file(out / "waves.json", curves)


def worker(prep, out, reviewer, *, warmup=True, batch_runner=None, watchdog=ARM_WATCHDOG, expected_sources=None):
    if sys.platform != "linux" or Path(sys.prefix).resolve() != (LAB / ".venv").resolve():
        raise RuntimeError("须在专用 Linux 实例的实验虚拟环境中运行")
    names = smi("name")
    if len(names) != 4 or not all("A800" in name for name in names):
        raise RuntimeError("设备与 4×A800 不符")
    out.mkdir(parents=True, exist_ok=False)
    if os.environ.get("STAGE8C_SHUTDOWN_ARMED") != "1":
        subprocess.run(["sh", "-c", watchdog], cwd=out, check=True)
    try:
        verify(prep)
        from importlib.metadata import version

        weights = LAB / "models/Qwen3-32B"
        if not (LAB / ".venv/bin/vllm").is_file():
            raise ValueError(f"缺少 vLLM 环境 {LAB / '.venv'}")
        if version("vllm") != "0.34.0" or not list(weights.glob("*.safetensors")):
            raise RuntimeError("预置 vLLM 版本或 Qwen3-32B 权重不符")
        json_file(
            out / "preflight.json",
            dict(
                gpus=names,
                vllm=version("vllm"),
                weights=str(weights),
                envoy=subprocess.check_output([LAB / "bin/envoy", "--version"], text=True).strip(),
                frozen_sha256=digest(prep / "sha256.json"),
                disk_free_bytes=shutil.disk_usage(out).free,
            ),
        )
        topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
        (out / "hardware_topo.txt").write_text(topo)
        if topo.count("NV8") < 12 or idle() != [0] * 4:
            raise RuntimeError("四卡拓扑或初始显存不符")
        before = source_hashes()
        json_file(out / "venv_before.json", before)
        if expected_sources is not None and len(before) != expected_sources:
            raise RuntimeError(f".venv Python 源文件数 {len(before)} 与预期 {expected_sources} 不符")
        asyncio.run((batch_runner or batches)(prep, out, reviewer, **({} if warmup else {"warmup": False})))
    finally:
        try:
            after = source_hashes()
            json_file(out / "venv_after.json", after)
            changed = (
                [k for k in sorted(before.keys() | after.keys()) if before.get(k) != after.get(k)]
                if "before" in locals()
                else None
            )
            json_file(out / "closeout.json", dict(memory_used_mib=idle(), venv_changed=changed))
            if changed is None or changed:
                raise RuntimeError("环境前后清单不一致或预检未完成")
        finally:
            json_file(out / "sha256.json", manifest(out))


def approval_bundle(review, source):
    dest = review / "approved-bundle"
    stage_bundle(source, dest)
    for key, checksum in read(review / "advisory.json")["receipt"]["files_sha256"].items():
        p = review / "export" / key
        if key not in ("epp_config.yaml", "endpoints.yaml", "vllm_launch_plan.json") or digest(p) != checksum:
            raise ValueError("审批文件与回执不符")
        atomic_write(dest / key, p.read_bytes())
    plan = read(dest / "vllm_launch_plan.json")
    pre = sum(r.get("role") == "prefill" for r in plan["replicas"])
    params = plan["params"]
    shape = (params["max_num_batched_tokens"], params["max_num_seqs"])
    if pre:
        name = f"{pre}P{4 - pre}D"
        if shape != (8192, 1024):
            name += f"-{shape[0]}-{shape[1]}"
    else:
        name = "agg1024" if shape == (1024, 16) else f"agg8192-{shape[0]}-{shape[1]}"
    return name, dest


def check_scene(folder):
    """根据双端逐请求证据验收，任何错误均保留文件并停止放行。"""
    from collections import Counter
    from .hot_reload import read_audit_log

    rows = read(folder / "windows.json")
    summary = read(folder / "summary.json")
    requests = list(objects(folder / "requests.jsonl"))
    routes = {r["id"]: r for r in objects(folder / "routes.jsonl") if r.get("id") != "ready" and not (r.get("id") or "").startswith("warmup-")}

    def require(condition, reason):
        if not condition:
            raise ValueError(f"{folder.name} {reason}")

    require(requests and len(requests) == len(routes) == summary["sent"], "客户端与 Envoy 请求数不符")
    for req in requests:
        route = routes[req["id"]]
        require(int(route["status"]) == req["http_status"] and req["http_status"] in (200, 429), "双端状态异常")
        if req["http_status"] == 200:
            require(not req["error"] and len(req["token_ids"]) == req["output_tokens"], "SSE 不完整")
    require(all(w["stats"]["request_count"] for w in rows), "出现空流量窗口")
    log = (folder / "epp.log").read_text()
    require(
        "config reload failed" not in log and "Priority band not provisioned" not in log, "EPP 配置或优先级告警"
    )
    audit = read_audit_log(folder / "audit.jsonl")
    reloads = [r for r in objects(folder / "epp.log") if r.get("body") == "config reload completed"]
    transitions = [e for e in audit if e.event_type in ("switch", "rollback")]
    expected_hashes = [
        read(folder / "active/.control_loop" / e.to_revision / "revision.json")["receipt"]["files_sha256"][
            "epp_config.yaml"
        ][:12]
        for e in transitions
    ]
    require([r["contentHash"] for r in reloads] == expected_hashes, "EPP 实际生效顺序与审计回执不符")
    evidence = {}
    changes = [w["next_plan"] for w in rows if w["event"] == "switch"]
    scene, mode = summary["scene"], summary["mode"]
    counts = []
    for w in rows:
        by_host = Counter(
            routes[r["id"]]["upstream"] for r in requests if r["window"] == w["index"] and r["http_status"] == 200
        )
        counts.append(dict(by_host))
    if scene == "A":
        require(
            changes == (["prefix", "prefix_kv", "queue"] * 2 if mode == "controlled" else []), "双周期切换序列不符"
        )
        require(all(w["next_plan"] in ("queue", None) for w in rows if w["phase"] == "spike"), "单窗尖峰误切")
        require(not any(e.event_type == "rollback" for e in audit), "健康剧本回滚")
    elif scene == "B":
        (rollback,) = [w for w in rows if w["event"] == "rollback"]
        (recovery,) = [w for w in rows if w["event"] == "switch" and w["next_plan"] == "prefix"]
        require(rollback["index"] == 1 and changes == ["bad_route", "prefix"], "首个观察窗未回滚")
        require(sum(e.event_type == "blocked_blacklist" for e in audit) >= 2, "缺少连续黑名单拦截")
        require(
            recovery["decision_elapsed_s"] - rollback["decision_elapsed_s"] >= 60 and not recovery["blacklist"],
            "TTL 未按真实时间到期",
        )
        require(any(w["event"] == "verified" and w["next_plan"] == "prefix" for w in rows), "恢复档未验收")
        require(counts[rollback["index"]].get("127.0.0.1:8003", 0) > 0, "缺少故障副本转发证据")
        # 区分同一窗内 watcher 生效前、后发出的请求。原始全窗分位数也保留。
        ack = datetime.fromisoformat(reloads[1]["timestamp"]).timestamp() - rows[0]["stats"]["window_start_s"]
        recovered = [r for r in requests if r["window"] == rollback["index"] + 1 and r["send_s"] >= ack]
        require(recovered and all(r["first_s"] is not None for r in recovered), "回滚生效后的下一窗无首 token")
        p99 = percentile([1000 * (r["first_s"] - r["send_s"]) for r in recovered], 99)
        require(p99 <= FAULT_TTFT_SLO_MS[(folder / "gpu-0.csv").exists()], "回滚生效后下一窗 TTFT 仍越线")
        evidence.update(
            rollback_ack_s=ack,
            next_window_after_ack_requests=len(recovered),
            next_window_after_ack_ttft_p99_ms=p99,
        )
    elif scene == "C":
        signals = list(objects(folder / "scale_signals.jsonl"))
        require([s["suggested_delta_gpus"] for s in signals] == [2], "现场未产生唯一 +2 扩容信号")
        (trigger,) = [w["index"] for w in rows if w["signal"]]
        require(
            trigger >= 1
            and all(w["batch_429"] > 0.4 * w["batch_completed"] for w in rows[trigger - 1 : trigger + 1]),
            "连续容量缺口不足",
        )
        require([r["gpu_count"] for r in objects(folder / "allocations.jsonl")] == [4, 2], "热扩缩容序列不符")
        high = [w for w in rows if w["replicas"] == 4 and w["load"] == "capacity"][1:]
        require(
            high
            and all(w["batch_429"] == 0 for w in high)
            and max(w["batch_goodput_rps"] for w in high) > rows[trigger]["batch_goodput_rps"],
            "开放档 Batch 未恢复",
        )
        active_hosts = set().union(*(counts[w["index"]].keys() for w in high))
        require(set(REPLICAS) == {"http://" + h for h in active_hosts}, "扩容后缺少四副本实际转发")
        require(all(h.endswith((":8000", ":8001")) for h in counts[-1]), "缩容后仍转发到已摘端点")
    elif scene == "D":
        require([r["gpu_count"] for r in objects(folder / "allocations.jsonl")] == [3, 4], "摘除与恢复缺失")
        require(any(True for _ in objects(folder / "interference.jsonl")), "缺少直打长请求")
        hot = counts[3]
        require(hot and hot.get("127.0.0.1:8003", 0) / sum(hot.values()) < 0.25, "热点期间 Chat 未绕行")
        require(counts[5] and "127.0.0.1:8003" not in counts[5], "摘除后仍有转发")
        require(sum(c.get("127.0.0.1:8003", 0) for c in counts[6:]) > 0, "恢复后未观察到真实转发")
    json_file(
        folder / "acceptance.json",
        dict(
            requests=len(requests),
            audit_events=len(audit),
            per_window_destinations=counts,
            switches=changes,
            epp_reload_hashes=expected_hashes,
            passed=True,
            **evidence,
        ),
    )


def controller(host, port, out, reviewer, prep=OUT, *, warmup=True,
               worker_module="control_loop.stage8c_cloud_run", watchdog_seconds=7200, audit_transfer=False):
    import re
    import shlex
    from uuid import uuid4

    if not re.fullmatch(r"(?:[\w.-]+@)?[\w][\w.-]*", host) or not 0 < port < 65536:
        raise ValueError("SSH 主机名或端口无效")
    verify(prep)
    out.mkdir(parents=True, exist_ok=False)
    stage = worker_module.rsplit(".", 1)[-1].split("_", 1)[0]
    remote = f"{LAB.parent}/{stage}-{uuid4().hex[:12]}"
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-p", str(port)]
    transport = ["rsync", "-az", "-e", shlex.join(ssh)]

    def remote_cmd(cmd, **kw):
        return subprocess.run([*ssh, host, cmd], **kw)

    files = [
        p
        for name in (
            "control_loop",
            "apply",
            "bench",
            "observer",
            "cost_model",
            "search",
            "sweep",
            "spec",
            "simulator",
        )
        for p in (ROOT / name).glob("*.py")
    ]

    files.extend((ROOT / "cost_model/profiles/a800_nv8").glob("env_qwen3_32b_a800_tp1*"))
    # 仅在确认专用实验环境后启动实例侧兜底，覆盖上传和工作进程启动失败。
    identity = (
        f"test -x {shlex.quote(str(LAB / '.venv/bin/python'))} && "
        "nvidia-smi --query-gpu=name --format=csv,noheader | "
        "awk '/A800/ {n++} END {exit !(NR == 4 && n == 4)}'"
    )
    arm = shlex.join(["sh", "-c", WATCHDOG_SCRIPT.format(seconds=int(watchdog_seconds))])
    remote_cmd(f"{identity} && mkdir -m 700 {remote} && cd {remote} && {arm}", check=True)
    try:
        subprocess.run(
            [*transport, "--files-from=-", str(ROOT) + "/", host + ":" + remote + "/"],
            input="\n".join(str(p.relative_to(ROOT)) for p in files) + "\n",
            text=True,
            check=True,
        )
        remote_prep = remote + "/" + str(OUT.relative_to(ROOT))
        remote_cmd("mkdir -p " + remote_prep, check=True)
        subprocess.run([*transport, str(prep) + "/", host + ":" + remote_prep + "/"], check=True)
    except (OSError, subprocess.SubprocessError, KeyboardInterrupt):
        remote_cmd("/usr/bin/shutdown", check=False)
        raise
    cmd = [
        str(LAB / ".venv/bin/python"),
        "-B",
        "-m",
        worker_module,
        "worker",
        "--out",
        remote + "/results",
    ]
    if reviewer is not None:
        cmd.extend(["--reviewer", reviewer])
    if not warmup:
        cmd.append("--no-warmup")
    # 云端命令在独立目录执行，环境、模型和工具沿用已预置的数据盘。
    env = {
        "STAGE8C_SHUTDOWN_ARMED": "1",
        "VLLM_LAB": str(LAB),
        "PATH": str(LAB / ".venv/bin")
        + ":"
        + str(LAB / "bin")
        + ":/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HOME": str(LAB / "cache/hf"),
        "VLLM_CACHE_ROOT": str(LAB / "cache/vllm"),
        "TRITON_CACHE_DIR": str(LAB / "cache/triton"),
        "MPLCONFIGDIR": str(LAB / "cache/matplotlib"),
        "XDG_CACHE_HOME": str(LAB / "cache"),
        "TORCH_HOME": str(LAB / "cache/torch"),
    }
    result = remote_cmd("cd " + remote + " && " + shlex.join(["env", *[f"{k}={v}" for k, v in env.items()], *cmd]))
    # 成功、失败都尽量回收原始日志，实例端另有兜底关机计时。
    for attempt in range(3):
        sync = subprocess.run([*transport, host + ":" + remote + "/results/", str(out) + "/"])
        if sync.returncode == 0:
            break
        time.sleep(2)
    sync.check_returncode()
    verify(out)
    audit = {}
    if audit_transfer:
        remote_sha = remote_cmd(f"sha256sum {remote}/results/sha256.json", capture_output=True,
                                text=True, check=True).stdout.split()[0]
        local_sha = digest(out / "sha256.json")
        if local_sha != remote_sha:
            raise ValueError("双端结果清单 SHA-256 不一致")
        audit.update(local_manifest_sha256=local_sha, remote_manifest_sha256=remote_sha,
                     watchdog_seconds=watchdog_seconds, shutdown_command="/usr/bin/shutdown", probes=[])
    # 同一次 SSH 内取消整个看门狗进程组并关机。若关机被拒绝，重新启用兜底计时。
    poweroff = remote_cmd(
        f"cd {remote} || exit 1\n"
        '/bin/kill -- "-$(cat watchdog.pid)" || :\n'
        "/usr/bin/shutdown && exit 0\n"
        f"{arm}\nexit 1"
    )
    if audit_transfer:
        audit["shutdown_ssh_status"] = poweroff.returncode
    if poweroff.returncode != 255:  # 实例关机可直接断开当前 SSH。
        poweroff.check_returncode()
    refusals = 0
    deadline = time.monotonic() + 150
    while refusals < 3 and time.monotonic() < deadline:
        time.sleep(3)
        probe = remote_cmd("true", capture_output=True, text=True)
        if audit_transfer:
            audit["probes"].append(dict(time=datetime.now().astimezone().isoformat(), status=probe.returncode,
                                        refused="Connection refused" in probe.stderr))
        refusals = refusals + 1 if probe.returncode and "Connection refused" in probe.stderr else 0
    if refusals != 3:
        raise RuntimeError("未取得连续三次 SSH Connection refused，需核对实例状态")
    json_file(
        out.with_name(out.name + "-receipt.json"),
        dict(
            remote=remote,
            files=len(read(out / "sha256.json")),
            connection_refused=refusals,
            worker_status=result.returncode,
            **audit,
        ),
    )
    result.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    cloud = cmds.add_parser("run", help="上传冻结包，执行五批次，校验回传并关机")
    cloud.add_argument("--host", required=True)
    cloud.add_argument("--prep", type=Path, default=OUT)
    cloud.add_argument("--port", type=int, default=22)
    cloud.add_argument("--out", type=Path, default=ROOT / "search/results/2026-12-08_stage8c_a800_finale")
    local = cmds.add_parser("worker", help="专用四卡机上的执行端")
    local.add_argument("--out", type=Path, required=True)
    for cmd in (cloud, local):
        cmd.add_argument("--no-warmup", action="store_true", help="跳过正式发压前的预热探针")
        cmd.add_argument("--reviewer", required=True, help="授权本次实验自动审批的审核人")
    args = parser.parse_args()
    if args.command == "run":
        controller(args.host, args.port, args.out, args.reviewer, args.prep, warmup=not args.no_warmup)
    else:
        worker(OUT, args.out.resolve(), args.reviewer, warmup=not args.no_warmup)
