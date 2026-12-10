"""在同一请求流上比较引擎参数、EPP 打分与过载水位。"""
from dataclasses import asdict, replace
from itertools import product
from math import inf, isfinite
from time import perf_counter

from cost_model.model import CostModel
from cost_model.profile import resolve_profile
from cost_model.registry import kv_bytes_per_token
from simulator import EPPConfig, EngineConfig, ShedRule, simulate_cluster
from simulator.policies import POLICY_REGISTRY
from simulator.types import CapacityError
from spec import evaluate_metrics
from .feasibility import diagnose, relative_slack
from .hardware import estimate, hardware_table

SCORERS = {name: dict(zip(("w_prefix", "w_queue", "w_kv", "w_running", "match_length_weight"), values))
           for name, values in (
               ("llm_d_default", (3., 2., 2., 0., 0.)), ("prefix_dominant", (6., 1., 1., 0., 0.)),
               ("prefix_length_aware", (6., 1., 1., 0., .5)), ("load_balanced", (0., 3., 2., 1., 0.)),
               ("kv_protective", (2., 2., 5., 0., 0.)))}
SHEDDING = {
    "no_shed": dict(concurrency_factor=1., shed_enabled=False),
    "conservative_shed": dict(concurrency_factor=.85, shed_rules=[asdict(ShedRule("batch", -1, .85, 8, .90))]),
    "moderate_shed": dict(concurrency_factor=.70, shed_rules=[asdict(ShedRule("batch", -1, .70, 4, .75))]),
    "aggressive_shed": dict(concurrency_factor=.55, shed_rules=[
        asdict(ShedRule("batch", -1, .55, 2, .60)), asdict(ShedRule("agent", 0, .92, 16, .95))])}


def profiles(selection, defaults, allowed):
    if selection is None:
        return defaults
    if isinstance(selection, list):
        if any(not isinstance(k, str) or k not in defaults for k in selection):
            raise ValueError("未知 EPP 档位名称")
        return {k: defaults[k] for k in selection}
    for name, conf in selection.items():
        if not isinstance(name, str) or not name or not isinstance(conf, dict) or set(conf) - allowed:
            raise ValueError(f"EPP 档位配置无效 {name}")
    return selection


def rank(rows, spec):
    latency = next((c.metric for c in spec.constraints if c.metric.endswith("ttft_ms_p99")), "ttft_ms_p99")
    if spec.primary.metric.endswith("_ms_p99"):
        latency = spec.primary.metric
    def tie(row):
        p, m, cfg = row["params"], row["metrics"], row["epp"]
        return (m[latency] if m[latency] is not None else inf,
                -min(map(relative_slack, row["strict"]["constraints"]), default=inf),
                m["shed_rate"], cfg["shed_enabled"], p["policy"] != "fcfs",
                cfg["match_length_weight"] > 0, cfg["w_running"] > 0,
                p["max_num_seqs"], p["max_num_batched_tokens"])
    remaining = sorted(rows, key=lambda r: -r["strict"]["score"])
    ordered = []
    while remaining:
        best = remaining[0]["strict"]["score"]
        end = next((i for i, r in enumerate(remaining)
                    if best - r["strict"]["score"] > .01 * abs(best)), len(remaining))
        ordered.extend(sorted(remaining[:end], key=tie))
        remaining = remaining[end:]
    return ordered


def engine_config(env, params, h):
    return EngineConfig(params["max_num_batched_tokens"], params["max_num_seqs"], h["kv_blocks"],
                          block_size=h["block_size"], policy=params["policy"],
                          enable_prefix_caching=True, async_scheduling=True, architecture=env.model["architecture"],
                          hybrid_align_tokens=env.model.get("hybrid_align_tokens", h["block_size"]),
                          decode_capture_limit=h["decode_capture_limit"], prefill_capture_limit=h["prefill_capture_limit"])


def measure(requests, env, predictor, params, hardware, replicas, epp, class_slos):
    config = engine_config(env, params, hardware)
    metrics = simulate_cluster(requests, config, predictor, replicas, epp, class_slos=class_slos).summary
    del metrics["sim_wall_ms"]
    return metrics


def cluster_configs(cluster, n, model, pd_prompt_tokens_grid=None, *, kv_cache_dtype="auto"):
    if type(n) is not int or n < 1:
        raise ValueError("副本数须为正整数")
    options = dict(cluster)
    mode = options.pop("mode", "aggregated")
    options.pop("replicas", None)
    pre, dec = (options.pop(k, None) for k in ("prefill_replicas", "decode_replicas"))
    base = EPPConfig(**options)
    thresholds = [base.pd_prompt_tokens] if pd_prompt_tokens_grid is None else pd_prompt_tokens_grid
    if (not isinstance(thresholds, (tuple, list)) or not thresholds
            or any(type(x) is not int or x < 0 for x in thresholds) or len(set(thresholds)) != len(thresholds)):
        raise ValueError("pd_prompt_tokens_grid 需要互异的非负整数")
    if mode == "aggregated":
        return base, [base]
    if n < 2:
        raise ValueError("P/D 与 auto 模式至少需要两个副本")
    kv = base.kv_bytes_per_token
    dims = ("num_hidden_layers", "num_kv_heads", "hidden_size", "num_heads")
    if "kv_bytes_per_token" not in options and all(k in model for k in dims):
        kv = kv_bytes_per_token(model, kv_cache_dtype)
    configs = [base] if mode == "auto" else []
    for p in range(1, n):
        if mode != "auto" and (pre not in (None, p) or dec not in (None, n-p)):
            continue
        configs.extend(replace(base, mode="disaggregated", prefill_replicas=p, decode_replicas=n-p,
                               kv_bytes_per_token=kv, pd_prompt_tokens=t) for t in thresholds)
    if not configs:
        raise ValueError("P/D 副本数与固定卡数不一致")
    return base, configs


def search(spec, requests, predictor=None, *, profile=None, num_replicas=None, deployable_only=None, top_k=3,
           pd_prompt_tokens_grid=None, safety_margin_pct=0.0):
    start = perf_counter()
    env = resolve_profile(spec.model, profile)
    baseline = env.baseline
    table = hardware_table(env)
    predictor = predictor or CostModel.load(env.cost_path)
    n = spec.cluster.get("replicas", 1) if num_replicas is None else num_replicas
    space = dict(spec.search_space)
    deployable = space.get("deployable_only", True) if deployable_only is None else deployable_only
    if (not requests or type(top_k) is not int or top_k <= 0 or type(deployable) is not bool
            or any(r.input_tokens + r.output_tokens > env.model["max_model_len"] for r in requests)):
        raise ValueError("请求流、上下文长度或搜索选项无效")
    if env.gpu["count"] != 1:
        raise ValueError("独立副本搜索需要实测单卡档案")
    if pd_prompt_tokens_grid is None:
        pd_prompt_tokens_grid = space.get("pd_prompt_tokens_grid")
    safety_margin_pct = space.get("safety_margin_pct", safety_margin_pct)
    if type(safety_margin_pct) not in (int, float) or not isfinite(safety_margin_pct) or not 0 <= safety_margin_pct < 100:
        raise ValueError("延迟安全余量的百分数须在 [0,100) 内")
    if safety_margin_pct:
        spec = replace(spec, constraints=tuple(
            replace(c, safety_margin=max(c.safety_margin, safety_margin_pct / 100))
            if c.op.startswith("<") and "_ms_" in c.metric else c for c in spec.constraints))
    common, configs = cluster_configs(spec.cluster, n, env.model, pd_prompt_tokens_grid,
                                      kv_cache_dtype=baseline["kv_cache_dtype"])
    priorities = common.class_priorities | {k: v.get("priority", common.class_priorities.get(k, 0))
                                            for k, v in spec.classes.items()}
    common = replace(common, class_priorities=priorities)
    slos = {k: (v.get("ttft_slo_ms", 1000), v.get("tpot_slo_ms", 50)) for k, v in spec.classes.items()}
    epp = space.get("epp", {})
    scorers = profiles(epp.get("scorer_profiles"), SCORERS, set(SCORERS["llm_d_default"]))
    shed_profiles = profiles(epp.get("shed_profiles"), SHEDDING,
                            {"max_concurrency", "concurrency_factor", "shed_enabled", "shed_rules"})
    policies = space.get("policies", ["fcfs", "priority"])
    if set(policies) - POLICY_REGISTRY.keys():
        raise ValueError("未知引擎策略")
    policies = [p for p in policies if not deployable or p in ("fcfs", "priority")]
    def representative(values):
        values = sorted(set(values))
        return sorted({values[0], values[len(values) // 2]})
    grid = product(space.get("max_num_batched_tokens", representative(b for b, _ in table)),
                   space.get("max_num_seqs", representative(s for _, s in table)), policies)
    excluded, engines = [], []
    for b, s, policy in grid:
        if s <= b <= env.model["max_model_len"] and any(x >= b and y >= s for x, y in table):
            engines.append((b, s, policy))
        else:
            excluded.append(dict(budget=b, seqs=s, policy=policy, reason="超出服务或硬件表范围"))

    def run(engine, cfg, scorer, shed):
        b, s, policy = engine
        h = estimate(table, b, s)
        params = dict(max_num_batched_tokens=b, max_num_seqs=s, policy=policy, kv_cache_dtype=baseline["kv_cache_dtype"])
        metrics = measure(requests, env, predictor, params, h, n, cfg, slos)
        epp_fields = cfg.to_dict()
        if cfg.mode == "disaggregated" and pd_prompt_tokens_grid is not None:
            epp_fields["pd_prompt_tokens"] = cfg.pd_prompt_tokens
            metrics.setdefault("local_prefill_requests", 0)
        topology = {}
        if spec.cluster.get("mode", "aggregated") == "aggregated":
            for k in ("prefill_replicas", "decode_replicas", "gateway_overhead_ms", "kv_bytes_per_token",
                      "nixl_ctrl_ms", "nixl_bw_gb_s", "pd_kv_blocks", "flow_control"):
                if k not in spec.cluster:
                    del epp_fields[k]
        else:
            topology = dict(topology=dict(mode=cfg.mode, prefill_replicas=cfg.prefill_replicas,
                                          decode_replicas=cfg.decode_replicas))
        return dict(**topology, params=params, hardware=h, epp=epp_fields, scorer_profile=scorer, shed_profile=shed, metrics=metrics,
                    raw=evaluate_metrics(metrics, spec, allow_missing_samples=True),
                    strict=evaluate_metrics(metrics, spec, allow_missing_samples=True, apply_margin=True))

    base = (baseline["max_num_batched_tokens"], baseline["max_num_seqs"], "fcfs")
    base_cfg = replace(common, propagate_priority=False, max_concurrency=base[1])
    rr = run(base, replace(base_cfg, routing_mode="round_robin"), "round_robin", "no_shed")
    default = run(base, base_cfg, "llm_d_default", "no_shed")
    rows = []
    for engine, (scorer, weights), (shed, conf), topology in product(engines, scorers.items(), shed_profiles.items(), configs):
        enabled = conf.get("shed_enabled", bool(conf.get("shed_rules")))
        factor = conf.get("concurrency_factor", 1.)
        if type(factor) not in (float, int) or not 0 < factor <= 1:
            raise ValueError("concurrency_factor 须在 (0, 1] 内")
        capacity = conf.get("max_concurrency", max(8, int(engine[1] * factor)) if enabled else engine[1])
        try:
            rules = tuple(ShedRule(**r) for r in conf.get("shed_rules", ()))
        except TypeError as exc:
            raise ValueError(f"{shed} 抛弃规则字段无效") from exc
        cfg = replace(topology, class_priorities=priorities, **weights, propagate_priority=engine[2] == "priority", max_concurrency=capacity,
                      shed_enabled=enabled, shed_rules=rules)
        try:
            rows.append(run(engine, cfg, scorer, shed))
        except CapacityError as exc:
            excluded.append(dict(engine=engine, mode=cfg.mode, prefill_replicas=cfg.prefill_replicas, scorer_profile=scorer, shed_profile=shed, reason=str(exc)))
    if not rows:
        raise ValueError("网格中没有可评估的合法集群配置")
    ranked = rank([r for r in rows if r["strict"]["feasible"]], spec)
    best = ranked[0] if ranked else None
    initial = rr["raw"]["primary_value"]
    gain = 100 * (best["raw"]["score"] - rr["raw"]["score"]) / initial if best and initial else None
    objective = asdict(spec) | {"constraints": [asdict(c) for c in spec.constraints],
                                "cluster": spec.cluster | dict(replicas=n)}
    return dict(objective=objective, profile=env.summary(), num_replicas=n, deployable_only=deployable,
                candidates=rows, excluded=excluded, baseline_rr=rr, baseline_llm_d_default=default, baseline=rr,
                top_k=ranked[:top_k], recommended=best, raw_count=sum(r["raw"]["feasible"] for r in rows),
                strict_count=len(ranked), primary_improvement_pct=gain, diagnosis=None if best else diagnose(rows, spec),
                elapsed_seconds=perf_counter() - start)
