"""将已评估的推荐配置翻译为原版服务参数，并审计实际启动快照。"""
import asyncio
import contextlib
import fcntl
import math
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from cost_model.calibration_logs import service_settings
from cost_model.parallel import interconnect_config, validate_parallel
from simulator import EPPConfig
from spec.parser import fields
from search.parallel_grid import parallel_hardware, topology, validate_profile_pair
from cost_model.profile import BASE_KEYS, ROOT, EnvironmentProfile, resolve_profile
from search.hardware import estimate, hardware_table
from spec import evaluate_metrics, parse
from sweep import server
from sweep.results import json_file
from .thermal import cool


async def warmup_cluster(url, *, model, prefill_replicas=None, decode_replicas=None, decoder_metrics_urls=(),
                         prompt_tokens=2048, timeout_s=30, num_replicas=1, out=None, replica_urls=(), encode=None):
    """预热指定端点或经网关探测。replica_urls 按 Prefill、Decode sidecar 顺序排列。"""
    import aiohttp
    from bench.benchmark import request
    pd = prefill_replicas is not None or decode_replicas is not None
    urls = tuple(decoder_metrics_urls)
    replica_urls = tuple(replica_urls)
    sizes = (prefill_replicas, decode_replicas) if pd else (num_replicas,)
    if (any(type(v) is not int or v < 1 for v in (*sizes, prompt_tokens))
            or not math.isfinite(timeout_s) or timeout_s <= 0
            or (replica_urls and (len(replica_urls) != sum(sizes) or len(set(replica_urls)) != len(replica_urls)))
            or len(set(urls)) != len(urls) or len(urls) != (decode_replicas if pd else 0)):
        raise ValueError("预热需要正数副本、长度、超时，以及每个 Decoder 的独立指标 URL")
    names = ("nixl_xfer_time_seconds_count", "nixl_num_failed_transfers_total")
    report = dict(passed=False, requests=[], decoder_deltas={})
    origin = time.monotonic()

    async def scrape(session, endpoint):
        async with session.get(endpoint) as response:
            response.raise_for_status()
            lines = (await response.text()).splitlines()
        counters = {}
        for name in names:
            pattern = rf"(?:vllm:)?{name}(?:\{{.*\}})?\s+(\S+)(?:\s+\d+)?"
            vals = [float(m[1]) for line in lines if (m := re.fullmatch(pattern, line))]
            if not vals or not all(math.isfinite(v) and v >= 0 for v in vals):
                raise ValueError(f"{endpoint} 缺少有效计数器 {name}")
            counters[name] = sum(vals)
        return counters

    async def probe(session, i):
        ident = f"warmup-{i}-{uuid4().hex}"
        content = ident + " hello" * (prompt_tokens - 1) if pd else "hi"
        messages = [dict(role="user", content=content)]
        if pd and encode:
            messages[0]["content"] = ident
            messages[0]["content"] += " hello" * (prompt_tokens - len(encode(messages)))
            if len(encode(messages)) != prompt_tokens:
                raise ValueError("预热输入长度与分词模板不符")
        item = dict(id=ident, request=dict(messages=messages, max_tokens=1))
        headers = {"x-stage8c-id": ident, "x-request-class": "chat"}
        endpoint = url
        if replica_urls:
            if pd:
                endpoint = replica_urls[prefill_replicas + i % decode_replicas]
                headers["x-llm-d-prefiller-host-port"] = urlsplit(replica_urls[i % prefill_replicas]).netloc
            else:
                endpoint = replica_urls[i]
        row = await request(session, "", model, item, time.monotonic, origin, endpoint=endpoint, headers=headers)
        row.update(endpoint=endpoint, prefiller=headers.get("x-llm-d-prefiller-host-port"))
        report["requests"].append(row)
        if pd and encode and row["input_tokens"] != prompt_tokens:
            raise RuntimeError(f"预热服务端输入长度 {row['input_tokens']} 与目标 {prompt_tokens} 不符")
        if row["error"] or row["output_tokens"] != 1:
            raise RuntimeError(f"预热请求 {ident} 失败 {row['error']}")

    try:
        async with asyncio.timeout(timeout_s), aiohttp.ClientSession() as session:
            before = await asyncio.gather(*(scrape(session, u) for u in urls))
            results = await asyncio.gather(*(probe(session, i) for i in range(max(sizes))), return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            while urls:
                after = await asyncio.gather(*(scrape(session, u) for u in urls))
                deltas = report["decoder_deltas"] = {
                    u: {k: a[k] - b[k] for k in names} for u, a, b in zip(urls, after, before)}
                if any(d[names[0]] < 0 or d[names[1]] != 0 for d in deltas.values()):
                    raise RuntimeError("预热中 NIXL 计数器重置或传输失败")
                if all(d[names[0]] > 0 for d in deltas.values()):
                    break
                await asyncio.sleep(.1)
            report["passed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["elapsed_s"] = time.monotonic() - origin
        if out is not None:
            json_file(Path(out) / "warmup.json", report)
    return report


def referenced_profile(model, reference, profile=None):
    if reference is not None and not isinstance(reference, dict):
        raise ValueError("推荐中的环境档案摘要无效")
    if reference is not None and "path" in reference and not isinstance(reference["path"], str):
        raise ValueError("推荐中的档案路径无效")
    if profile is None and reference is not None:
        if "path" in reference:
            profile = ROOT / reference["path"]
        else:
            profile = EnvironmentProfile.from_document(reference)
    env = resolve_profile(model, profile)
    summary = env.summary()
    if reference is not None and {k: v for k, v in reference.items() if k != "path"} != {
            k: v for k, v in summary.items() if k != "path"}:
        raise ValueError("推荐与环境档案或成本模型 SHA-256 不符")
    return env


def plan(result, *, baseline=False, profile=None):
    if not isinstance(result, dict):
        raise ValueError("推荐文件须为 JSON 对象")
    spec = parse(result.get("objective"))
    env = referenced_profile(spec.model, result.get("profile"), profile)
    if result.get("profile_sha256", env.cost_model["sha256"]) != env.cost_model["sha256"]:
        raise ValueError("推荐与环境档案或成本模型 SHA-256 不符")
    defaults = {k: env.baseline[k] for k in BASE_KEYS}
    row = result.get("baseline" if baseline else "recommended")
    if not isinstance(row, dict):
        raise ValueError("当前目标没有可下发的可行推荐")
    params = row.get("params")
    if not isinstance(params, dict) or set(params) != {*BASE_KEYS, "policy"}:
        raise ValueError("推荐参数缺失或含非白名单字段")
    if params["policy"] not in ("fcfs", "priority"):
        raise ValueError("自定义策略无法由原版下发，请使用 deployable_only=True 或等待阶段 7 插件")
    args = {k: params[k] for k in BASE_KEYS}
    b, s = args["max_num_batched_tokens"], args["max_num_seqs"]
    if type(b) is not int or type(s) is not int or not 1 <= s <= b <= env.model["max_model_len"]:
        raise ValueError("单实例预算与序列数须为整数，范围 1 ≤ seqs ≤ budget ≤ max_model_len")
    if args["kv_cache_dtype"] != defaults["kv_cache_dtype"]:
        raise ValueError("kv_cache_dtype 与标定档不匹配")
    if baseline and (args != defaults or params["policy"] != env.baseline["policy"]):
        raise ValueError("默认基线参数与环境档案不符")
    if not isinstance(row.get("metrics"), dict):
        raise ValueError("推荐缺少模拟指标")
    if not baseline and not evaluate_metrics(row["metrics"], spec, apply_margin=True)["feasible"]:
        raise ValueError("推荐未通过带安全余量的约束")
    h = row.get("hardware")
    multi = "gpu_count" in result
    tp, ep = topology(env)
    dp = 1
    gpu_count = env.gpu["count"]
    if multi:
        gpu_count = result["gpu_count"]
        layout = row.get("parallel")
        fields(layout, "parallel", ("tp", "dp", "ep"))
        tp, dp, ep = layout["tp"], layout["dp"], layout["ep"]
        if baseline and (tp, dp, ep) != (1, gpu_count, False):
            raise ValueError("整机基线拓扑不符")
        if topology(env) != (1, False):
            raise ValueError("并行推荐需要单卡主档案")
        link = result.get("interconnect")
        if link is not None:
            link = interconnect_config(link)
        profiles = {topology(env): env}
        for ref in result.get("extra_profiles", []):
            extra = referenced_profile(spec.model, ref)
            validate_profile_pair(env, extra, link)
            if topology(extra) in profiles:
                raise ValueError("重复的实测并行档")
            profiles[topology(extra)] = extra
        base = env
        env = profiles.get((tp, ep), base)
        check = validate_parallel(base.model | env.model, gpu_count, tp, dp, ep)
        expected = parallel_hardware(env, b, s, tp, ep, check["kv_head_replicas"])
        measured = (tp, ep) in profiles
        source = "measured" if measured and dp == 1 and expected["exact"] else "estimated"
        if (row.get("source") != source or row.get("kv_head_replicas") != check["kv_head_replicas"]
                or row.get("cost_source") != ("measured" if measured else "estimated")):
            raise ValueError("推荐来源或 KV 副本数与档案不符")
    else:
        if "parallel" in row:
            raise ValueError("并行推荐缺少 gpu_count")
        expected = estimate(hardware_table(env), b, s)
    if not isinstance(h, dict) or h != expected:
        raise ValueError("推荐硬件估算与标定档不匹配")
    cluster = "num_replicas" in result
    pd = False
    if cluster:
        cfg = EPPConfig.from_dict(row["epp"])
        requested = spec.cluster.get("mode", "aggregated")
        pd = cfg.mode == "disaggregated"
        dp = result["num_replicas"]
        if (multi or type(dp) is not int or dp != spec.cluster.get("replicas") or dp < 1
                or env.gpu["count"] != 1 or (not baseline and requested not in ("auto", cfg.mode))):
            raise ValueError("集群副本数、模式或单卡档案不符")
        cfg.validate_replicas(dp)
        expected_topology = dict(mode=cfg.mode, prefill_replicas=cfg.prefill_replicas, decode_replicas=cfg.decode_replicas)
        if row.get("topology", expected_topology) != expected_topology:
            raise ValueError("推荐拓扑与 EPP 配置不一致")
        if pd and requested == "disaggregated" and any(
                spec.cluster.get(k, getattr(cfg, k)) != getattr(cfg, k) for k in ("prefill_replicas", "decode_replicas")):
            raise ValueError("推荐的 P/D 配比与目标不符")
    if params["policy"] == "priority":
        args["scheduling_policy"] = "priority"
        defaults["scheduling_policy"] = "fcfs"
    if tp > 1:
        args["tensor_parallel_size"] = tp
    if ep:
        args["enable_expert_parallel"] = True
    defaults.update(tensor_parallel_size=env.baseline.get("tensor_parallel_size", 1),
                    enable_expert_parallel=env.baseline.get("enable_expert_parallel", False))
    deployment = dict(model=spec.model, selection="baseline" if baseline else "recommended", params=args,
                      profile=env.summary(), expected_hardware=h,
                      diff_from_default={k: [defaults[k], v] for k, v in args.items() if v != defaults[k]})
    if multi:
        deployment.update(parallel=row["parallel"], gpu_count=tp * dp, source=row["source"])
    if cluster:
        deployment.update(num_replicas=dp, gpu_count=dp)
    if dp == 1 and not cluster:
        deployment["cmd"] = server.command(spec.model, args, model_cfg=env.model)
    else:
        events = cluster and row["epp"]["prefix_source"] == "exact_kv"
        if 8000 + dp * (4 if pd else 2 if events else 1) - 1 > 65535:
            raise ValueError("副本数超出可用端口范围")
        deployment["replicas"] = []
        for i in range(dp):
            port = 8000 + i
            launch_args = args
            if events:
                launch_args = args | dict(kv_events_config=dict(enable_kv_cache_events=True,
                    endpoint=f"tcp://127.0.0.1:{port + dp}", topic=f"kv@{spec.model}"))
            rep = dict(port=port, env={"CUDA_VISIBLE_DEVICES": ",".join(map(str, range(i*tp, (i+1)*tp)))})
            if pd:
                producer = i < cfg.prefill_replicas
                rep["role"] = "prefill" if producer else "decode"
                rep["expected_kv_blocks"] = min(h["kv_blocks"], cfg.pd_kv_blocks or h["kv_blocks"])
                rep["env"]["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(port + 3 * dp)
                launch_args = launch_args | dict(kv_transfer_config=dict(kv_connector="NixlConnector",
                    kv_role="kv_producer" if producer else "kv_consumer", kv_load_failure_policy="fail"))
                if not producer:
                    rep["sidecar_cmd"] = ["pd-sidecar", f"--port={port + 2 * dp}", f"--model-server-port={port}",
                                          "--kv-connector=nixlv2", "--secure-serving=false"]
            rep["cmd"] = server.command(spec.model, launch_args, model_cfg=env.model, port=port)
            deployment["replicas"].append(rep)
    return deployment


def verify_log(log, deployment):
    env = deployment.get("profile") or resolve_profile(deployment["model"]).summary()
    params, h = deployment["params"], deployment["expected_hardware"]
    if params["kv_cache_dtype"] != env["baseline"]["kv_cache_dtype"]:
        raise ValueError("部署 KV 类型与环境档案不符")
    actual_key, actual = service_settings(log, env, verify_deployment=True)
    for key, value in zip(("max_num_batched_tokens", "max_num_seqs"), actual_key):
        if value != params[key]:
            raise ValueError(f"启动参数 {key} 未匹配")
    for key, default in (("tensor_parallel_size", 1), ("enable_expert_parallel", False)):
        if actual[key] != params.get(key, default):
            raise ValueError(f"启动参数 {key} 未匹配")
    for key in ("attention_backend", "block_size", "decode_capture_limit", "prefill_capture_limit"):
        if actual[key] != h[key]:
            raise ValueError(f"启动日志 {key} 与硬件标定不符")
    if actual["kv_blocks"] < h["kv_blocks"]:
        raise ValueError(f"实际 KV 块数低于搜索依据：{actual['kv_blocks']} < {h['kv_blocks']}")
    return actual | dict(params=params, kv_blocks_delta=actual["kv_blocks"] - h["kv_blocks"])


@contextlib.contextmanager
def service_lock():
    if Path(sys.prefix).resolve() != server.PY.parent.parent.resolve() or version("vllm") != "0.34.0":
        raise RuntimeError("真实部署须使用云端实验环境的 vLLM 0.34.0")
    server.STATE.parent.mkdir(parents=True, exist_ok=True)
    with (server.STATE.parent / ".service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def deploy(deployment, folder, *, gpu_ids=None):
    """调用方持有与 sweep 共用的服务锁；每次使用新目录保留日志。"""
    env = deployment.get("profile") or resolve_profile(deployment["model"]).summary()
    if "replicas" in deployment:
        raise ValueError("多副本下发支持 --dry-run，真实运行需要独立服务管理")
    gpu_count = deployment.get("gpu_count", env["gpu"]["count"])
    ids, selected = server.normalize_gpu_ids(gpu_ids, count=gpu_count)
    folder.mkdir(parents=True, exist_ok=False)
    audit = deployment | dict(status="starting")
    if ids:
        audit["gpu_ids"] = list(ids)
    json_file(folder / "deployment.json", audit)
    try:
        server.stop(gpu_count=gpu_count, gpu_ids=selected)
        audit["temperature_before_launch_c"] = cool(below_c=env["gpu"]["cool_below_c"], gpu_ids=selected)
        state = server.launch(deployment["model"], deployment["params"], folder, reuse=False,
                              model_cfg=env["model"], gpu_count=gpu_count, gpu_ids=selected)
        if state["cmd"] != deployment["cmd"]:
            raise ValueError("实际启动命令与计划不符")
        audit["actual"] = verify_log(Path(state["log"]), deployment)
        audit.update(status="ready", pid=state["pid"])
    except BaseException as exc:
        audit.update(status="failed", error=str(exc))
        json_file(folder / "deployment.json", audit)
        server.stop(gpu_count=gpu_count, gpu_ids=selected)
        raise
    json_file(folder / "deployment.json", audit)
    return audit
