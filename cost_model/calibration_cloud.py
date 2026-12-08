"""单实例四档采集计划。dry-run 不探测设备或创建目录。"""
import json
import math
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen

from apply.deployer import service_lock
from apply.validate import DATA, check_gpu
from observer.schema import objects
from sweep import server
from sweep.results import BENCH, json_file
from .profile import BASE_KEYS, ROOT


def rate_labels(rates):
    """benchmark.py 直接用传入的速率文本命名 JSONL。"""
    if isinstance(rates, str):
        rates = rates.split(",")
    labels = tuple(str(rate).strip() for rate in rates)
    try:
        values = tuple(map(float, labels))
    except ValueError as exc:
        raise ValueError("rates 须为逗号分隔的有限正数") from exc
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("rates 须为有限正数")
    if len(set(values)) != len(values):
        raise ValueError("rates 不能重复")
    return labels


def cloud_plan(meta, workdir, continuation, *, gpu_ids=None, rates=(12,), count=32, dataset=None, timeout_minutes=15):
    model, base = meta["model"], meta["baseline"]
    name = model["served_name"]
    if meta["gpu"]["count"] != base.get("tensor_parallel_size", 1):
        raise ValueError("单实例标定要求 gpu.count 与 tensor_parallel_size 一致")
    _, selected = server.normalize_gpu_ids(gpu_ids, count=meta["gpu"]["count"])
    labels = rate_labels(rates)
    if type(count) is not int or count <= 0:
        raise ValueError("count 须为正整数")
    if type(timeout_minutes) not in (int, float) or not math.isfinite(timeout_minutes) or timeout_minutes <= 0:
        raise ValueError("timeout_minutes 须为有限正数")
    anchors = [("default", base["max_num_batched_tokens"], base["max_num_seqs"]),
               ("b512-s64", 512, 64), ("b1024-s64", 1024, 64), ("b4096-s128", 4096, 128)]
    plan = []
    for label, budget, seqs in anchors:
        if budget > model["max_model_len"]:
            raise ValueError(f"{label} 的预算超过 max_model_len")
        dest = workdir.resolve() / label
        params = {k: base[k] for k in BASE_KEYS} | dict(max_num_batched_tokens=budget, max_num_seqs=seqs,
                          scheduler_cls="observer.plugin.ObserverScheduler", enable_prefix_caching=True)
        params.update({k: base[k] for k in ("tensor_parallel_size", "enable_expert_parallel") if k in base})
        env = dict(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
                   OBSERVER_ITERATIONS=str(dest / "iterations.jsonl"), OBSERVER_CACHE_LAYOUT="1")
        if selected is not None:
            env["CUDA_VISIBLE_DEVICES"] = selected
        bench = [str(server.PY), str(BENCH / "benchmark.py"), "--base-url", server.URL, "--model", name,
                 "--rates", ",".join(labels), "--count", str(count), "--warmup", "2", "--dataset-order",
                 "--dataset", str(DATA if dataset is None else dataset), "--seed", "206",
                 "--no-plot", "--out", str(dest / "bench")]
        if len(labels) > 1:
            # 同档复用服务时，各速率独立回放冻结输入，避免后续档命中前一档的 KV。
            bench.extend(["--cache-salt", "calibration"])
        entry = dict(anchor=label, folder=str(dest), params=params, env=env,
                     serve=server.command(name, params, model_cfg=model), benchmark=bench,
                     sampling=server.gpu_sample_command(gpu_ids=selected), service_log=str(dest / "service.log"),
                     gpu_csv=str(dest / "gpu.csv"),
                     continuation_tokens=2*budget+1 if continuation and label == "b1024-s64" else 0)
        if timeout_minutes != 15:
            entry["timeout_minutes"] = timeout_minutes
        plan.append(entry)
    return plan


def collect(meta, workdir, continuation, dry_run, *, gpu_ids=None, rates=(12,), count=32, dataset=None,
            timeout_minutes=15):
    labels = rate_labels(rates)
    plan = cloud_plan(meta, workdir, continuation, gpu_ids=gpu_ids, rates=labels, count=count,
                      dataset=dataset, timeout_minutes=timeout_minutes)
    if dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return []
    with service_lock():
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader",
                                       *server.gpu_selector(gpu_ids)], text=True)
        check_gpu(gpu, meta["gpu"])
        workdir.mkdir(parents=True, exist_ok=False)
        json_file(workdir / "plan.json", plan)
        deadline = time.monotonic() + 60 * timeout_minutes
        startup_limit = 600 if timeout_minutes > 15 else 420

        def remaining():
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError(f"标定采集达到 {timeout_minutes:g} 分钟时限")
            return seconds

        for entry in plan:
            folder = Path(entry["folder"])
            folder.mkdir()
            try:
                state = server.launch(meta["model"]["served_name"], entry["params"], folder, reuse=False,
                                      model_cfg=meta["model"], extra_env=entry["env"], gpu_count=meta["gpu"]["count"],
                                      gpu_ids=gpu_ids, startup_timeout=min(startup_limit, remaining()))
                if state["cmd"] != entry["serve"]:
                    raise ValueError("启动命令与标定计划不一致")
                with server.gpu_samples(folder / "gpu.csv", gpu_ids=gpu_ids), (folder / "bench.log").open("w") as log:
                    subprocess.run(entry["benchmark"], check=True, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=remaining())
                    for label in labels:
                        path = folder / "bench" / f"rate_{label}.jsonl"
                        rows = list(objects(path))
                        if len(rows) != count or any(r["error"] for r in rows):
                            raise ValueError(f"{path} 压测请求未全部成功，预期 {count} 条")
                    n = entry["continuation_tokens"]
                    if n:
                        # 直接发送 token ID，让续块长度独立于目标模型的聊天模板和分词规则。
                        body = dict(model=meta["model"]["served_name"], prompt=[1]*n, max_tokens=8,
                                    ignore_eos=True, cache_salt="stage5c-continuation", temperature=0)
                        req = Request(server.URL + "/v1/completions", json.dumps(body).encode(),
                                      {"Content-Type": "application/json"})
                        with urlopen(req, timeout=remaining()) as response:
                            reply = json.load(response)
                        if reply["usage"]["prompt_tokens"] != n:
                            raise ValueError("续块微基准实际输入长度不符")
                        json_file(folder / "continuation.json", reply)
            finally:
                server.stop(gpu_count=meta["gpu"]["count"], gpu_ids=gpu_ids)
            if not (folder / "iterations.jsonl").stat().st_size:
                raise ValueError(f"{folder} 未采集到 observer 步记录")
    return [Path(e["service_log"]) for e in plan]
