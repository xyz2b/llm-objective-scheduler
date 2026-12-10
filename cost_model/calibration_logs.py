"""从同一服务的启动快照、引擎日志和默认参数恢复标定档位。"""
import ast
import json
import re

from simulator.archive import MODELS, STAGE1, read_csv
from sweep import server
from .profile import PROFILES
from .registry import architecture_for


def startup_args(text):
    found = re.findall(r"non-default args: (\{.*\})", text)
    if len(found) != 1:
        raise ValueError("每份服务日志须有一次完整启动")
    return ast.literal_eval(found[0])


def service_settings(log, meta, *, verify_deployment=False):
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="replace"))
    args = startup_args(text)
    m, b = meta["model"], meta["baseline"]
    if not all(flag in text for flag in ("Initializing a V1 LLM engine (v0.34.0)", "enable_prefix_caching=True",
                                          "enable_chunked_prefill=True")):
        raise ValueError(f"{log} 需要 vLLM 0.34.0、前缀缓存和 chunked prefill")
    if (m["served_name"] not in args.get("served_model_name", []) or args.get("model") != m["weights_path"]
            or f"max_seq_len={m['max_model_len']}," not in text or f"kv_cache_dtype={b['kv_cache_dtype']}," not in text):
        raise ValueError(f"{log} 的模型、上下文或 KV 类型与元信息不符")

    def setting(pattern):
        matches = re.findall(pattern, text)
        if not matches:
            raise ValueError(f"{log} 缺少启动字段 {pattern}")
        return int(matches[-1])

    budgets = re.findall(r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)", text)
    observed = re.findall(r"OBSERVER_CONFIG (\{.*\})", text)
    config = json.loads(observed[-1]) if observed else {}
    if verify_deployment and not config:
        if not budgets and "max_num_batched_tokens" not in args:
            raise ValueError(f"{log} 缺少实际启动参数 max_num_batched_tokens")
        if "max_num_seqs" not in args:
            raise ValueError(f"{log} 缺少实际启动参数 max_num_seqs")
    budget = args.get("max_num_batched_tokens", config.get("budget", b["max_num_batched_tokens"]))
    seqs = args.get("max_num_seqs", config.get("max_seqs", b["max_num_seqs"]))
    if budgets:
        actual = int(budgets[-1])
        if "max_num_batched_tokens" in args and budget != actual:
            raise ValueError(f"{log} 的声明和实际调度预算不符")
        budget = actual
    if config and (budget, seqs) != (config["budget"], config["max_seqs"]):
        raise ValueError(f"{log} 的声明和 observer 调度参数不符")
    capacity = server.log_info(log)
    blocks = capacity["kv_blocks"]
    if blocks < 2:
        raise ValueError("可用 KV 块不足")
    align = re.findall(r"Setting attention block size to (\d+) tokens", text)
    if "hybrid_align_tokens" in architecture_for(m["architecture"]).param_names:
        if not align:
            raise ValueError(f"{log} 缺少 hybrid 页大小")
        size = int(align[-1])
        if m.get("hybrid_align_tokens", size) != size:
            raise ValueError("hybrid 实测页大小与元信息不符")
    elif "to ensure that attention page size is >= mamba page size" in text:
        raise ValueError(f"{log} 非 hybrid 架构含 Mamba 页对齐")
    elif align:
        size = int(align[-1])
        if size < 1:
            raise ValueError(f"{log} 的 KV 页大小须为正")
        for layout in re.findall(r"OBSERVER_CACHE_LAYOUT (\{.*\})", text):
            groups = json.loads(layout).get("groups")
            if not isinstance(groups, list):
                raise ValueError(f"{log} 的 OBSERVER_CACHE_LAYOUT 缺少 groups")
            for group in groups:
                if not isinstance(group, dict):
                    raise ValueError(f"{log} 的 KV group 格式无效")
                if group and group.get("layers") != [] and group.get("block_size") != size:
                    raise ValueError(f"{log} 的 KV group 页大小与启动对齐不符")
    else:
        size, rem = divmod(capacity["kv_tokens"], blocks)
        if rem:
            raise ValueError(f"{log} 的 dense KV 页容量不符")
    parallel = {}
    for key, pattern, default in (("tensor_parallel_size", r"\d+", 1), ("enable_expert_parallel", r"True|False", False)):
        matches = re.findall(rf"\b{key}=({pattern})\b", text)
        actual = ast.literal_eval(matches[-1]) if matches else args.get(key, default)
        if type(actual) is not type(default) or key in args and args[key] != actual:
            raise ValueError(f"{log} 的声明和实际 {key} 不符")
        parallel[key] = actual
    return (budget, seqs), capacity | dict(block_size=size, **parallel,
            decode_capture_limit=setting(r"'max_decode_cudagraph_capture_requests': (\d+)"),
            prefill_capture_limit=setting(r"'max_prefill_cudagraph_capture_tokens': (\d+)"))


def measured(log, meta):
    (budget, seqs), actual = service_settings(log, meta)
    for key, default in (("tensor_parallel_size", 1), ("enable_expert_parallel", False)):
        if actual[key] != meta["baseline"].get(key, default):
            raise ValueError(f"{log} 的实测 {key} 与标定元信息不符")
    fields = ("kv_blocks", "block_size", "decode_capture_limit", "prefill_capture_limit", "attention_backend")
    return f"{budget}/{seqs}", {k: actual[k] for k in fields} | {"engine_id": log.parent.name}


def archived(model):
    """归档摘要只用于定位引擎及其默认并发，容量与捕获档逐份读日志。"""
    hybrid = model == "qwen3.5-4b"
    defaults = json.loads((STAGE1 / ("vllm_defaults_4b.json" if hybrid else "vllm_defaults.json")).read_text())
    if defaults["model"] != model or "RTX PRO 6000" not in (STAGE1 / "hardware.txt").read_text():
        raise ValueError("阶段 1 归档设备或模型不匹配")
    engines = dict.fromkeys(r["engine_id"] for r in read_csv(STAGE1 / "sweep_summary.csv")
                            if r["model"] == model and r["kv_cache_dtype"] == defaults["kv_cache_dtype"])
    logs = [STAGE1 / "engines" / name / "service.log" for name in engines]
    if hybrid:
        logs.extend(MODELS.parent / d / "service.log" for d in ("hybrid8192", "hybrid32768"))
    args = startup_args(logs[0].read_text())
    m = dict(served_name=model, weights_path=args["model"], architecture="hybrid" if hybrid else "dense",
             max_model_len=defaults["max_model_len"])
    m.update({k: args[k] for k in ("tool_call_parser", "reasoning_parser", "default_chat_template_kwargs") if k in args})
    meta = dict(version=1, profile_id=f"{model}@rtx-pro-6000", model=m,
                gpu=dict(name_match="RTX PRO 6000", min_sm_mhz=2100),
                baseline={k: defaults[k] for k in ("max_num_batched_tokens", "max_num_seqs", "kv_cache_dtype")})
    cost = MODELS / "qwen35_4b_v2.json" if hybrid else PROFILES / "qwen3_32b_rtx_pro_6000.json"
    return meta, logs, cost
