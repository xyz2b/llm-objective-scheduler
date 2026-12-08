"""单实例穷举。所有候选和默认基线都走同一个 simulate 入口。"""
from dataclasses import asdict
from itertools import product
from math import inf
from time import perf_counter

from cost_model.model import CostModel
from cost_model.profile import DEFAULT_PROFILE, load_profile, resolve_profile
from simulator import EngineConfig, simulate
from simulator.policies import POLICY_REGISTRY
from spec import evaluate_metrics
from spec.parser import METRICS
from .feasibility import diagnose, relative_slack
from .hardware import estimate, hardware_table


def __getattr__(name):
    # 原调用方用 PROFILE 校验阶段 5 成本文件，只在访问旧接口时加载。
    if name == "PROFILE":
        return load_profile(DEFAULT_PROFILE).cost_path
    if name == "BASELINE":
        baseline = load_profile(DEFAULT_PROFILE).baseline
        return tuple(baseline[k] for k in ("max_num_batched_tokens", "max_num_seqs", "policy"))
    raise AttributeError(name)


def rank(rows):
    """从剩余最佳值起算 1% 平局带，避免逐对近似比较不传递。"""
    remaining = sorted(rows, key=lambda r: -r["strict"]["score"])
    ranked = []
    while remaining:
        best = remaining[0]["strict"]["score"]
        end = next((i for i, r in enumerate(remaining)
                    if best - r["strict"]["score"] > .01 * abs(best)), len(remaining))
        def tie(r):
            p, m = r["params"], r["metrics"]
            slack = min(map(relative_slack, r["strict"]["constraints"]), default=inf)
            return (m["ttft_ms_p99"], -slack, m.get("tbt_ms_p99") or 0., -r["strict"]["score"],
                    p["policy"] != "fcfs", p["max_num_seqs"], p["max_num_batched_tokens"], p["policy"])
        ranked.extend(sorted(remaining[:end], key=tie))
        remaining = remaining[end:]
    return ranked


def search(spec, requests, predictor=None, hardware=None, *, profile=None, deployable_only=None, top_k=3):
    start = perf_counter()
    env = resolve_profile(spec.model, profile)
    model = env.model
    limit = model["max_model_len"]
    if not requests or type(top_k) is not int or top_k <= 0:
        raise ValueError("请求流不能为空，top_k 须为正整数")
    if any(r.input_tokens + r.output_tokens > limit for r in requests):
        raise ValueError(f"请求超出 {limit} token 服务上下文")
    space = spec.search_space
    deployable = space.get("deployable_only", True) if deployable_only is None else deployable_only
    if type(deployable) is not bool:
        raise ValueError("deployable_only 必须为布尔值")
    policies = space.get("policies", list(POLICY_REGISTRY))
    if set(policies) - POLICY_REGISTRY.keys():
        raise ValueError(f"未知策略 {policies}")
    if deployable:
        if "fcfs" not in policies:
            raise ValueError("可部署搜索需要在 policies 中包含 fcfs")
        policies = ["fcfs"]
    predictor = CostModel.load(env.cost_path) if predictor is None else predictor
    table = hardware_table(env) if hardware is None else hardware
    def run(budget, seqs, policy):
        h = estimate(table, budget, seqs)
        cfg = EngineConfig(budget, seqs, h["kv_blocks"], block_size=h["block_size"],
                           decode_capture_limit=h["decode_capture_limit"], prefill_capture_limit=h["prefill_capture_limit"],
                           architecture=model["architecture"],
                           hybrid_align_tokens=model.get("hybrid_align_tokens", h["block_size"]),
                           policy=policy, async_scheduling=True, enable_prefix_caching=True)
        m = simulate(requests, cfg, predictor).summary
        metrics = {k: m.get(k) for k in METRICS}
        params = dict(max_num_batched_tokens=budget, max_num_seqs=seqs, policy=policy,
                      kv_cache_dtype=env.baseline["kv_cache_dtype"])
        return dict(params=params,
                    hardware=h, metrics=metrics, raw=evaluate_metrics(metrics, spec),
                    strict=evaluate_metrics(metrics, spec, apply_margin=True))
    base = env.baseline
    budgets = [n for n in (512, 1024, 2048, 4096, 8192) if n <= min(limit, max(b for b, _ in table))]
    seq_limits = [n for n in (16, 32, 64, 128, 256) if n <= max(s for _, s in table)]
    grid = product(space.get("max_num_batched_tokens", budgets or [base["max_num_batched_tokens"]]),
                   space.get("max_num_seqs", seq_limits or [base["max_num_seqs"]]), policies)
    candidates, excluded = {}, []
    for key in grid:
        budget, seqs, policy = key
        if budget < seqs or budget > limit:
            excluded.append(dict(max_num_batched_tokens=budget, max_num_seqs=seqs, policy=policy,
                                 reason=f"要求 seqs ≤ budget ≤ {limit}"))
        elif not any(b >= budget and s >= seqs for b, s in table) and not (
                "max_num_batched_tokens" in space and "max_num_seqs" in space):
            excluded.append(dict(max_num_batched_tokens=budget, max_num_seqs=seqs, policy=policy,
                                 reason="超出硬件映射表覆盖范围"))
        else:
            candidates[key] = run(*key)
    if not candidates:
        raise ValueError("网格中缺少合法参数组合，token 预算须至少等于序列上限")
    base_key = tuple(env.baseline[k] for k in ("max_num_batched_tokens", "max_num_seqs", "policy"))
    baseline = candidates.get(base_key) or run(*base_key)
    rows = list(candidates.values())
    ranked = rank([r for r in rows if r["strict"]["feasible"]])
    recommended = ranked[0] if ranked else None
    base = baseline["raw"]
    gain = (100 * (recommended["raw"]["score"] - base["score"]) / base["primary_value"]
            if recommended and base["primary_value"] else None)
    objective = asdict(spec) | {"constraints": [asdict(c) for c in spec.constraints]}
    return dict(profile=env.summary(), objective=objective, deployable_only=deployable,
                candidates=rows, excluded=excluded, baseline=baseline,
                strict_count=len(ranked), raw_count=sum(r["raw"]["feasible"] for r in rows),
                recommended=recommended, top_k=ranked[:top_k], primary_improvement_pct=gain,
                diagnosis=None if ranked else diagnose(rows, spec), elapsed_seconds=perf_counter()-start)
