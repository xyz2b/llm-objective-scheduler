"""相同请求流与卡数下比较独立副本、张量并行及专家并行。"""
from dataclasses import asdict
from itertools import product
from time import perf_counter

from bench.benchmark import summarize
from cost_model.model import CostModel
from cost_model.parallel import ParallelCostModel, estimate_tp_kv_blocks, interconnect_config, validate_parallel
from cost_model.profile import resolve_profile
from cost_model.registry import integer, validate_loop_config
from simulator import EngineConfig, simulate
from simulator.policies import POLICY_REGISTRY
from simulator.types import CapacityError
from spec import evaluate_metrics
from spec.parser import METRICS
from .feasibility import diagnose
from .grid import rank
from .hardware import estimate, hardware_table


def topology(env):
    return env.baseline.get("tensor_parallel_size", 1), env.baseline.get("enable_expert_parallel", False)


def validate_profile_pair(base, env, link=None):
    if (base.gpu["name_match"] != env.gpu["name_match"] or base.baseline["kv_cache_dtype"] != env.baseline["kv_cache_dtype"]
            or validate_loop_config(base.model) != validate_loop_config(env.model)
            or any(base.model[k] != env.model[k] for k in base.model.keys() & env.model.keys())):
        raise ValueError("额外实测档案与主档案的模型、GPU 或 KV 类型不匹配")
    if topology(env) != (1, False):
        if base.cost_model["sha256"] == env.cost_model["sha256"]:
            raise ValueError("多卡实测档不能复用单卡成本文件")
        if link and "interconnect" in env.gpu:
            kind = interconnect_config(env.gpu["interconnect"]).get("kind")
            if kind and kind != link.get("kind", kind):
                raise ValueError("实测并行档与目标互联类型不符")


def replica_metrics(requests, cfg, predictor, dp):
    if dp == 1:
        return simulate(requests, cfg, predictor).summary
    records = []
    for i in range(min(dp, len(requests))):
        records.extend(simulate(requests[i::dp], cfg, predictor).records)
    elapsed = max(cfg.measurement_duration_s, max(r["end_s"] for r in records))
    metrics = summarize(records, elapsed)
    short = {r.req_id for r in requests if r.req_class == "short"}
    if short:
        metrics.update({"short_" + k: v for k, v in summarize([r for r in records if r["id"] in short], elapsed).items()})
    return metrics


def parallel_hardware(env, budget, seqs, tp, ep, replicas):
    h = estimate(hardware_table(env), budget, seqs)
    if topology(env) != (tp, ep):
        gpu = env.gpu
        h["kv_blocks"] = estimate_tp_kv_blocks(h["kv_blocks"], tp, kv_head_replicas=replicas,
                                               usable_vram_gib=gpu.get("usable_vram_gib"), weight_gib=gpu.get("weight_gib"))
        h["exact"] = False
    return h


def search(spec, requests, gpu_count, profiles, *, interconnect=None, topologies=None,
           deployable_only=None, top_k=3):
    start = perf_counter()
    integer(gpu_count, "gpu_count")
    integer(top_k, "top_k")
    if (1, False) not in profiles:
        raise ValueError("联合搜索需要 (1, False) 单卡主档案")
    profiles = {key: resolve_profile(spec.model, value) for key, value in profiles.items()}
    base = profiles[1, False]
    link = interconnect if interconnect is not None else base.gpu.get("interconnect")
    if link is not None:
        link = interconnect_config(link)
    model = base.model
    limit = model["max_model_len"]
    for key, env in profiles.items():
        validate_profile_pair(base, env, link)
        if key != topology(env):
            raise ValueError("实测档案的并行参数与映射键不一致")
    if not requests or len({r.req_id for r in requests}) != len(requests):
        raise ValueError("请求流不能为空，且请求 ID 必须唯一")
    if any(r.input_tokens + r.output_tokens > limit for r in requests):
        raise ValueError(f"请求超出 {limit} token 服务上下文")
    space = spec.search_space
    deployable = space.get("deployable_only", True) if deployable_only is None else deployable_only
    policies = space.get("policies", list(POLICY_REGISTRY))
    if type(deployable) is not bool or set(policies) - POLICY_REGISTRY.keys() or deployable and "fcfs" not in policies:
        raise ValueError("策略或 deployable_only 设置无效")
    if deployable:
        policies = ["fcfs"]

    if topologies is None:
        ep_modes = (False, True) if model["architecture"] == "moe" else (False,)
        topologies = [(tp, gpu_count // tp, ep) for tp in range(1, gpu_count + 1) if gpu_count % tp == 0
                      for ep in ep_modes]
    baseline_topology = (1, gpu_count, False)
    base_key = tuple(base.baseline[k] for k in ("max_num_batched_tokens", "max_num_seqs", "policy"))
    costs = {key: CostModel.load(env.cost_path) for key, env in profiles.items()}
    rows, excluded = [], []
    baseline = None
    requested = list(dict.fromkeys(topologies))
    for tp, dp, ep in dict.fromkeys([*requested, baseline_topology]):
        layout = dict(tp=tp, dp=dp, ep=ep)
        env = profiles.get((tp, ep), base)
        try:
            check = validate_parallel(model | env.model, gpu_count, **layout)
        except ValueError as exc:
            excluded.append(dict(parallel=layout, reason=str(exc)))
            continue
        measured = (tp, ep) in profiles
        replicas = check["kv_head_replicas"]
        notes = list(check["warnings"])
        if measured:
            predictor = costs[tp, ep]
        else:
            if tp > 1 and (link is None or "hidden_size" not in model or "num_hidden_layers" not in model):
                excluded.append(dict(parallel=layout, reason="估算需要 interconnect、hidden_size 和 num_hidden_layers"))
                continue
            predictor = ParallelCostModel(costs[1, False], model, tp, ep, interconnect=link)
            notes.append("单卡系数按 TP 分摊，叠加互联通信，沿用单卡图捕获档" if tp > 1 else
                         "单卡 EP 组内没有远端专家，沿用单卡步耗和容量")
            notes.append("KV 按净显存与权重外推" if {"weight_gib", "usable_vram_gib"} <= base.gpu.keys() else "KV 缺少显存账，按 TP 线性保守外推")
        if dp > 1:
            notes.append("独立副本按原始到达时间轮询回放，整机指标为模拟估算")
        table = hardware_table(env)
        budgets = [n for n in (512, 1024, 2048, 4096, 8192) if n <= max(b for b, _ in table)]
        seqs = [n for n in (16, 32, 64, 128, 256) if n <= max(s for _, s in table)]
        grid = dict.fromkeys(product(space.get("max_num_batched_tokens", budgets or [base_key[0]]),
                                     space.get("max_num_seqs", seqs or [base_key[1]]), policies))
        is_baseline = (tp, dp, ep) == baseline_topology
        keys = list(grid) if (tp, dp, ep) in requested else []
        for budget, n, policy in dict.fromkeys(keys + ([base_key] if is_baseline else [])):
            params = dict(max_num_batched_tokens=budget, max_num_seqs=n, policy=policy,
                          kv_cache_dtype=env.baseline["kv_cache_dtype"])
            if n > budget or not any(b >= budget and s >= n for b, s in table):
                excluded.append(dict(parallel=layout, params=params, reason="超出预算或硬件映射表覆盖范围"))
                continue
            h = parallel_hardware(env, budget, n, tp, ep, replicas)
            cfg = EngineConfig(budget, n, h["kv_blocks"], block_size=h["block_size"],
                               decode_capture_limit=h["decode_capture_limit"], prefill_capture_limit=h["prefill_capture_limit"],
                               architecture=model["architecture"], hybrid_align_tokens=model.get("hybrid_align_tokens", h["block_size"]),
                               policy=policy, async_scheduling=True, enable_prefix_caching=True)
            try:
                m = replica_metrics(requests, cfg, predictor, dp)
            except CapacityError as exc:
                excluded.append(dict(parallel=layout, params=params, reason=str(exc)))
                continue
            metrics = {k: m.get(k) for k in METRICS}
            row = dict(parallel=layout, source="measured" if measured and dp == 1 and h["exact"] else "estimated",
                       cost_source="measured" if measured else "estimated", kv_head_replicas=replicas,
                       estimation_notes=notes + (["调度档位借用覆盖它的实测档"] if measured and not h["exact"] else []),
                       params=params, hardware=h, metrics=metrics, raw=evaluate_metrics(metrics, spec),
                       strict=evaluate_metrics(metrics, spec, apply_margin=True))
            key = budget, n, policy
            if (tp, dp, ep) in requested and key in grid:
                rows.append(row)
            if is_baseline and key == base_key:
                baseline = row
    if not rows:
        raise ValueError(f"没有合法并行候选：{excluded}")
    ranked = rank([r for r in rows if r["strict"]["feasible"]])
    recommended = ranked[0] if ranked else None
    raw = baseline["raw"] if baseline else None
    gain = (100 * (recommended["raw"]["score"] - raw["score"]) / raw["primary_value"]
            if recommended and raw and raw["primary_value"] else None)
    # 旧诊断只展示 params；将拓扑并入诊断坐标才能区分同档位的不同副本数。
    diagnostic_rows = [r | {"params": r["params"] | {"parallel": r["parallel"]}} for r in rows] if not ranked else []
    return dict(profile=base.summary(), extra_profiles=[e.summary() for k, e in profiles.items() if k != (1, False)],
                gpu_count=gpu_count, interconnect=link, objective=asdict(spec) | {"constraints": [asdict(c) for c in spec.constraints]},
                deployable_only=deployable, candidates=rows, excluded=excluded, baseline=baseline, strict_count=len(ranked),
                raw_count=sum(r["raw"]["feasible"] for r in rows), recommended=recommended, top_k=ranked[:top_k],
                primary_improvement_pct=gain, diagnosis=diagnose(diagnostic_rows, spec) if not ranked else None,
                elapsed_seconds=perf_counter()-start)

