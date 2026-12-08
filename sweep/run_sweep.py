"""按引擎配置分组运行，逐档核对后写入断点。"""
import argparse
import fcntl
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import server
from results import (BENCH, check_run, collect, csv_file, digest, expected_count, json_file,
                     key_for, repro, verified)

HERE = Path(__file__).resolve().parent
PHASES = {"calibration", "repeat1", "repeat2", "grid", "candidate", "fp8", "pilot"}
PARAMS = {"max_num_batched_tokens", "max_num_seqs", "kv_cache_dtype"}


def positive(v):
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def load_plan(path):
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        cfg = yaml.safe_load(path.read_text())
    else:
        cfg = json.loads(path.read_text())
    allowed = {"model", "output", "grid", "tasks", "seed", "ttft_slo_ms", "tpot_slo_ms", "series"}
    if not isinstance(cfg, dict) or cfg.keys() - allowed or cfg.get("model") not in server.MODELS:
        raise ValueError("配置字段或模型名不合法")
    cfg["output"] = (path.resolve().parent / cfg["output"]).resolve()
    cfg.setdefault("seed", 206)
    cfg.setdefault("series", "main")
    if type(cfg["seed"]) is not int or not isinstance(cfg["series"], str) or not re.fullmatch(r"[\w-]+", cfg["series"]):
        raise ValueError("seed 或 series 非法")
    for k, value in (("ttft_slo_ms", 1000), ("tpot_slo_ms", 50)):
        if not positive(cfg.setdefault(k, value)):
            raise ValueError(k + " 必须为正数")
    if not isinstance(cfg["grid"], list) or not cfg["grid"]:
        raise ValueError("缺少引擎配置")
    ids, settings = set(), set()
    for entry in cfg["grid"]:
        params = entry.setdefault("params", {})
        ident = entry["id"]
        if (entry.keys() - {"id", "params", "tasks"} or not re.fullmatch(r"[\w-]+", ident)
                or ident in ids or params.keys() - PARAMS or key_for(params) in settings):
            raise ValueError("引擎配置重复或字段不合法")
        ids.add(ident)
        settings.add(key_for(params))
        for k, v in params.items():
            if k == "kv_cache_dtype":
                if v not in ("auto", "fp8"):
                    raise ValueError("kv_cache_dtype 非法")
            elif type(v) is not int or v <= 0:
                raise ValueError(k + " 必须为正整数")
        tasks = entry.setdefault("tasks", cfg.get("tasks"))
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("每个配置需要压测任务")
        seen = set()
        for t in tasks:
            if (t.keys() - {"phase", "workload", "rate", "count", "duration"}
                    or t["phase"] not in PHASES or t["workload"] not in ("short", "long", "mixed")
                    or not positive(t["rate"]) or ("count" in t) == ("duration" in t)
                    or not positive(t.get("count", t.get("duration")))
                    or ("count" in t and type(t["count"]) is not int)):
                raise ValueError("任务字段、速率、条数或时长不合法")
            if t["phase"].startswith("repeat") and (params or t["workload"] != "mixed"):
                raise ValueError("复跑必须使用默认参数与 mixed")
            if (params.get("kv_cache_dtype") == "fp8") != (t["phase"] == "fp8"):
                raise ValueError("FP8 探路需显式使用 fp8 阶段与参数")
            t["rate"] = float(t["rate"])
            if key_for(t) in seen:
                raise ValueError("任务重复")
            seen.add(key_for(t))
    return cfg


def datasets():
    stats = json.loads((HERE / "datasets/stats.json").read_text())["datasets"]
    data = {}
    for name in ("short", "long", "mixed"):
        path = HERE / "datasets" / (name + ".jsonl")
        if digest(path) != stats[name]["sha256"]:
            raise ValueError(f"{name} 数据集哈希不符")
        rows = list(map(json.loads, path.read_text().splitlines()))
        data[name] = (path, rows, stats[name]["sha256"])
    return data


def gate(rows, spec, mixed_rate):
    runs = [r for r in rows if r["phase"] in ("repeat1", "repeat2") and r["model"] == spec["model"]
            and r["series"] == spec["series"] and r["seed"] == spec["seed"] and r["rate"] == mixed_rate
            and r["dataset_sha256"] == spec["mixed_sha256"] and r["protocol_sha256"] == spec["protocol_sha256"]]
    deltas = repro(runs)
    if any(v > .05 for v in deltas.values()):
        raise ValueError("复现偏差超过 5%，先诊断：" + str(deltas))
    return deltas


def run_task(folder, spec, path, items, info, state):
    attempt = uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    work = folder / attempt
    work.mkdir()
    data = work / "data"
    phase = spec["phase"]
    cmd = [str(server.PY), str(BENCH / "benchmark.py"), "--base-url", server.URL, "--model", spec["model"],
           "--dataset", str(path), "--rates", str(spec["rate"]), "--seed", str(spec["seed"]),
           "--cache-salt", attempt, "--dataset-order", "--no-plot", "--warmup", "3",
           "--ttft-slo-ms", str(spec["ttft_slo_ms"]), "--tpot-slo-ms", str(spec["tpot_slo_ms"]),
           "--out", str(data)]
    cmd.extend(["--count", str(spec["count"])] if "count" in spec else ["--seconds", str(spec["duration"])])
    json_file(work / "invocation.json", dict(spec=spec, cmd=cmd))
    with (work / "benchmark.log").open("w") as log, server.gpu_samples(work / "gpu.csv"):
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    (work / "gpu.csv").rename(data / "gpu.csv")
    summary = check_run(data, spec, items)
    engine_log = Path(state["log"])
    engine_dir = engine_log.parent
    artifacts = [*data.iterdir(), work / "invocation.json", work / "benchmark.log",
                 engine_log, engine_dir / "command.json"]
    if phase == "fp8":
        for name in ("tool_probe.json", "long_probe.json"):
            shutil.copyfile(engine_dir / name, work / name)
            artifacts.append(work / name)
    files = {os.path.relpath(f, folder): digest(f) for f in artifacts}
    receipt = dict(spec=spec, attempt=attempt, files=files,
                   summary=summary | info | {"salt": attempt, "engine_id": engine_dir.name})
    json_file(folder / "complete.json", receipt | {"checksum": key_for(receipt)})


def specs(cfg, default, data):
    for entry in cfg["grid"]:
        group = []
        for task in entry["tasks"]:
            path, items, sha = data[task["workload"]]
            expected_count(task, cfg["seed"], len(items))
            spec = {k: cfg[k] for k in ("model", "seed", "series", "ttft_slo_ms", "tpot_slo_ms")}
            spec.update({k: default[k] for k in PARAMS})
            spec.update(entry["params"])
            spec.update(task, config_id=entry["id"], default=not entry["params"],
                        dataset_sha256=sha, mixed_sha256=data["mixed"][2],
                        protocol_sha256=digest(BENCH / "benchmark.py"))
            group.append((spec, path, items))
        yield entry, group


def run(cfg, keep):
    root, model = cfg["output"], cfg["model"]
    root.mkdir(parents=True, exist_ok=True)
    (root / "engines").mkdir(exist_ok=True)
    data = datasets()
    if model == "qwen3.5-4b":
        # 原样回放 32B 请求；个别首词在 4B 词表会分成不同数量的 token。
        from workloads import chat_encoder
        _, encode = chat_encoder(server.MODELS[model][0])
        for _, items, _ in data.values():
            for item in items:
                item["input_tokens"] = len(encode(item["request"]["messages"]))
    failures = []
    default_file = root / ("vllm_defaults.json" if model == "qwen3-32b" else "vllm_defaults_4b.json")
    if not default_file.exists():
        server.stop()
        subprocess.run([str(server.PY), str(HERE / "server.py"), model, str(default_file)],
                       env=server.env(), check=True)
    default = json.loads(default_file.read_text())
    if default["model"] != model or default["version"] != "0.34.0" or default["max_model_len"] != 32768:
        raise ValueError("默认参数记录的模型、版本或上下文不匹配")
    groups = list(specs(cfg, default, data))
    settings = [(g[0][0]["max_num_batched_tokens"], g[0][0]["max_num_seqs"], g[0][0]["kv_cache_dtype"])
                for _, g in groups]
    if len(set(settings)) != len(settings):
        raise ValueError("不同配置解析出的引擎参数完全相同，应合并任务或更换重复候选")
    mixed_rates = {s["rate"] for _, group in groups for s, _, _ in group
                   if s["phase"] == "grid" and s["workload"] == "mixed"}
    remaining = []
    for entry, group in groups:
        pending = []
        for spec, path, items in group:
            folder = root / "runs" / key_for(spec)
            if not verified(folder, spec):
                # 损坏的断点保留取证，不能混入汇总或阻碍其它档恢复。
                marker = folder / "complete.json"
                if marker.exists():
                    marker.rename(folder / ("invalid-" + uuid.uuid4().hex + ".json"))
                pending.append((spec, path, items, folder))
        if pending:
            remaining.append((entry, pending))
    for entry, pending in remaining:
        if model == "qwen3-32b" and any(s["phase"] in ("grid", "candidate", "fp8") for s, *_ in pending):
            rows = collect(root)
            rates = mixed_rates or {r["rate"] for r in rows if r["phase"] == "repeat2" and
                                    r["series"] == cfg["series"] and r["model"] == model}
            if len(rates) != 1:
                raise ValueError("正式扫描需要唯一的 mixed 工作速率")
            deltas = gate(rows, pending[0][0], next(iter(rates)))
            json_file(root / "reproducibility.json", {"relative_to_repeat1": deltas, "passed": True})
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        engine_dir = root / "engines" / (stamp + "-" + entry["id"])
        engine_dir.mkdir()
        try:
            state = server.launch(model, entry["params"], engine_dir)
            info = server.log_info(Path(state["log"]))
            if entry["params"].get("kv_cache_dtype") == "fp8":
                from fp8_probe import check
                check(model, Path(state["log"]).parent)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            json_file(engine_dir / "failure.json", dict(config=entry, error=str(exc)))
            failures.append(entry["id"])
            server.stop()
            continue
        for spec, path, items, folder in pending:
            print(f"{entry['id']} {spec['phase']} {spec['workload']} {spec['rate']} req/s", flush=True)
            try:
                run_task(folder, spec, path, items, info, state)
            except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
                failures.append(key_for(spec))
                json_file(folder / "failure.json", dict(spec=spec, error=str(exc), launch=engine_dir.name))
                if spec["phase"].startswith("repeat"):
                    break
    rows = collect(root)
    csv_file(root / "sweep_summary.csv", rows)
    for _, group in groups:
        for spec, _, _ in group:
            if spec["phase"] == "repeat2" and not failures:
                pair = [r for r in rows if r["phase"] in ("repeat1", "repeat2") and
                        all(r[k] == spec[k] for k in ("model", "series", "rate", "seed", "protocol_sha256"))]
                deltas = repro(pair)
                passed = all(v <= .05 for v in deltas.values())
                json_file(root / "reproducibility.json", {"relative_to_repeat1":
                          {k: v if math.isfinite(v) else None for k, v in deltas.items()}, "passed": passed})
                if not passed:
                    raise ValueError("复现偏差超过 5%，详见 reproducibility.json；暂停正式扫描")
    if failures:
        raise RuntimeError(f"{len(failures)} 项失败，检查 failure.json 后用原配置续跑")
    if not keep and (remaining or server.STATE.exists()):
        server.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--check", action="store_true", help="本地校验配置、数据和样本数")
    ap.add_argument("--keep-server", action="store_true", help="成功后保留末台服务供紧接的下一步复用")
    args = ap.parse_args()
    cfg = load_plan(args.plan)
    if args.check:
        data = datasets()
        for entry in cfg["grid"]:
            for t in entry["tasks"]:
                expected_count(t, cfg["seed"], len(data[t["workload"]][1]))
        print(f"{len(cfg['grid'])} 组配置，数据哈希与独立请求数检查通过")
        return
    if not server.PY.is_file() or Path(sys.prefix).resolve() != server.PY.parent.parent.resolve():
        ap.error("请使用 vLLM 0.34.0 环境（$LLM_LAB_DIR/.venv/bin/python）")
    with (HERE / ".service.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        try:
            run(cfg, args.keep_server)
        except BaseException:
            server.stop()
            raise


if __name__ == "__main__":
    main()

