"""同一请求流上评估现状与授权候选，生成可供审批的变更单。"""
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import chain, product
import json
from pathlib import Path

from apply.deployer import plan as launch_plan
from apply.epp_config import render_endpoints_yaml, render_epp_config, yaml_lines
from cost_model.model import CostModel
from cost_model.profile import ROOT, resolve_profile
from search import cluster_grid, parallel_grid
from search.feasibility import diagnose
from search.hardware import estimate, hardware_table
from simulator import EPPConfig, ShedRule, simulate
from simulator.types import CapacityError
from spec import evaluate_metrics
from spec.parser import number
from sweep.results import json_file
from .applier import atomic_write, locked
from .archive import load_day_archive
from .interfaces import ApplyPlan, EngineParams, SCOPES
from .topology import BOUNDARIES, DeployedTopology, EPP_LAYOUT, SCORER_KEYS, read_yaml

TIERS = dict(zip(SCOPES, ("routing_hot_reload", "gateway_admission", "engine_restart", "topology_change")))


def _fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()[:24]


def _kv_bytes(top, env):
    if top.kv_bytes_per_token is not None:
        return top.kv_bytes_per_token
    model = env.model
    required = {"num_hidden_layers", "num_kv_heads", "hidden_size", "num_heads"}
    if not required <= model.keys() or model["architecture"] == "hybrid":
        raise CapacityError("kv_bytes_per_token 在缺少 KV 维度或混合架构时须显式提供")
    head = model.get("head_dim", model["hidden_size"] // model["num_heads"])
    width = 1 if top.current_engine.kv_cache_dtype.startswith("fp8") else 2
    return 2 * model["num_hidden_layers"] * model["num_kv_heads"] * head * width


def _epp(top, env):
    # 无显式网关配置时使用已有 EPP 的默认打分，并绑定引擎并发与优先级。
    config = dict(max_concurrency=top.current_engine.max_num_seqs,
                  propagate_priority=top.current_engine.policy == "priority")
    config.update(top.current_epp or {})
    config.update({k: getattr(top, k) for k in BOUNDARIES if getattr(top, k) is not None})
    config.update(mode=top.deployment_mode.removeprefix("cluster_"), prefill_replicas=top.prefill_replicas,
                  decode_replicas=top.decode_replicas)
    if config["mode"] == "disaggregated":
        config["kv_bytes_per_token"] = _kv_bytes(top, env)
    return EPPConfig.from_dict(config)


def _gateway(cfg):
    return {k: v for k, v in cfg.to_dict().items() if k not in EPP_LAYOUT}


def _engines(top, env, space):
    current = top.current_engine
    if top.mutable_scope in SCOPES[:2]:
        return [current]
    measured = hardware_table(env)
    budgets = space.get("max_num_batched_tokens", sorted({b for b, _ in measured}))
    seqs = space.get("max_num_seqs", sorted({s for _, s in measured}))
    allowed = ("fcfs", "priority") if top.deployment_mode.startswith("cluster") else ("fcfs",)
    policies = space.get("policies", allowed)
    engines = []
    for b, s, policy in product(budgets, seqs, policies):
        if policy in allowed and s <= b and any(x >= b and y >= s for x, y in measured):
            engines.append(EngineParams(b, s, policy, current.kv_cache_dtype))
    return engines


def _cluster_layouts(top):
    if top.mutable_scope != "full_topology":
        yield top
        return
    yield replace(top, deployment_mode="cluster_aggregated", prefill_replicas=None, decode_replicas=None)
    if top.pd_supported:
        for pre in range(1, top.replicas):
            yield replace(top, deployment_mode="cluster_disaggregated", prefill_replicas=pre,
                          decode_replicas=top.replicas - pre)


def _gateways(top, env, engine, space):
    base = _epp(top, env)
    scorers = cluster_grid.profiles(space.get("scorer_profiles"), cluster_grid.SCORERS,
                                    set(cluster_grid.SCORERS["llm_d_default"]))
    protections = [dict()]
    if top.mutable_scope != SCOPES[0]:
        tiers = cluster_grid.profiles(space.get("shed_profiles"), cluster_grid.SHEDDING,
                                     {"max_concurrency", "concurrency_factor", "shed_enabled", "shed_rules"})
        for tier in tiers.values():
            rules = tuple(ShedRule(**r) for r in tier.get("shed_rules", ()))
            factor = tier.get("concurrency_factor", 1.)
            if type(factor) not in (int, float) or not 0 < factor <= 1:
                raise ValueError("concurrency_factor 须在 (0, 1] 内")
            enabled = tier.get("shed_enabled", bool(rules))
            cap = max(8, int(engine.max_num_seqs * factor)) if enabled else engine.max_num_seqs
            protections.append(dict(shed_rules=rules, shed_enabled=enabled,
                                    max_concurrency=tier.get("max_concurrency", cap)))
    for weights, protection in product([{}, *scorers.values()], protections):
        cfg = replace(base, **weights, **protection)
        if engine.policy != top.current_engine.policy:
            cfg = replace(cfg, propagate_priority=engine.policy == "priority")
        yield _gateway(cfg)


def _candidates(top, env, spec):
    if top.deployment_mode == "parallel":
        yield from _parallel_layouts(top, env, spec)
        return
    engines = _engines(top, env, dict(spec.search_space))
    if top.deployment_mode == "single":
        for engine in engines:
            yield replace(top, current_engine=engine)
        return
    for layout in _cluster_layouts(top):
        for engine in engines:
            for cfg in _gateways(top, env, engine, spec.search_space.get("epp", {})):
                yield replace(layout, current_epp=cfg, current_engine=engine)


def _parallel_layouts(top, env, spec):
    layouts = [(top.tp, top.dp, top.ep)]
    if top.mutable_scope == "full_topology":
        ep_modes = (False, True) if env.model["architecture"] == "moe" else (False,)
        domain = min(top.max_tp_domain or top.gpu_count, top.gpu_count)
        layouts = [(tp, top.gpu_count // tp, ep) for tp in range(1, domain + 1)
                   if top.gpu_count % tp == 0 for ep in ep_modes]
    for tp, dp, ep in layouts:
        for engine in _engines(top, env, dict(spec.search_space)):
            yield replace(top, tp=tp, dp=dp, ep=ep, current_engine=engine)


class Replay:
    """同一天共享已加载档案，当前与推荐经过同一评估路径。"""
    def __init__(self, spec, top, requests):
        self.spec, self.requests = spec, requests
        self.env = resolve_profile(spec.model, ROOT / top.profile_path)
        self.cost = CostModel.load(self.env.cost_path)
        self.profiles = {parallel_grid.topology(self.env): self.env}
        for path in top.extra_profiles:
            extra = resolve_profile(spec.model, ROOT / path)
            key = parallel_grid.topology(extra)
            if key in self.profiles:
                raise ValueError(f"extra_profiles 重复并行档位 {key}")
            self.profiles[key] = extra
        if not requests:
            raise ValueError("replay_requests 为空，无法评估业务目标")
        if any(r.input_tokens + r.output_tokens > self.env.model["max_model_len"] for r in requests):
            raise ValueError("input_tokens + output_tokens 超过 profile.max_model_len")
        if top.current_engine.kv_cache_dtype != self.env.baseline["kv_cache_dtype"]:
            raise ValueError("current_engine.kv_cache_dtype 与档案标定精度不符")
        self.slos = {k: (v.get("ttft_slo_ms", 1000), v.get("tpot_slo_ms", 50)) for k, v in spec.classes.items()}

    def evaluate(self, top):
        engine = top.current_engine
        params = engine.to_dict()
        if top.deployment_mode == "parallel":
            grid = dict(max_num_batched_tokens=[engine.max_num_batched_tokens], max_num_seqs=[engine.max_num_seqs],
                        policies=[engine.policy])
            link = top.interconnect
            if link in ("tcp", "rdma"):
                if top.tp > 1:
                    raise CapacityError("interconnect 跨卡估算需要 alpha_us 和 bw_gb_s")
                link = None
            try:
                result = parallel_grid.search(replace(self.spec, search_space=grid), self.requests,
                                              top.gpu_count, self.profiles, interconnect=link,
                                              topologies=[(top.tp, top.dp, top.ep)], deployable_only=False)
            except ValueError as exc:
                if str(exc).startswith("没有合法并行候选"):
                    raise CapacityError(str(exc)) from exc
                raise
            return result["candidates"][0]
        h = estimate(self.env.hardware_table, engine.max_num_batched_tokens, engine.max_num_seqs)
        row = dict(params=params, hardware=h)
        if top.deployment_mode == "single":
            cfg = cluster_grid.engine_config(self.env, params, h)
            metrics = simulate(self.requests, cfg, self.cost).summary
            del metrics["sim_wall_ms"]
        else:
            cfg = _epp(top, self.env)
            row["epp"] = cfg.to_dict()
            metrics = cluster_grid.measure(self.requests, self.env, self.cost, params, h, top.replicas, cfg, self.slos)
        for key in (self.spec.primary.metric, *(c.metric for c in self.spec.constraints)):
            metrics.setdefault(key, None)
        row.update(metrics=metrics, raw=evaluate_metrics(metrics, self.spec, allow_missing_samples=True),
                   strict=evaluate_metrics(metrics, self.spec, apply_margin=True, allow_missing_samples=True))
        return row


def _diff(before, after, prefix=""):
    changes = {}
    for k in sorted(set(before) | set(after)):
        a, b = before.get(k), after.get(k)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            changes.update(_diff(a, b, prefix + k + "."))
        else:
            changes[prefix + k] = dict(before=a, after=b)
    return changes


def _risk(diff):
    if any(k in diff for k in ("deployment_mode", "prefill_replicas", "decode_replicas", "tp", "dp", "ep")):
        return TIERS["full_topology"]
    if any(k.startswith("current_engine.") for k in diff):
        return TIERS["engine_and_epp"]
    guards = {"max_concurrency", "shed_rules", "shed_enabled"}
    if any(k.removeprefix("current_epp.") in guards for k in diff):
        return TIERS["epp_full"]
    return TIERS["epp_routing_only"]


def _update_gateway(template, rendered, diff):
    """只替换获准修改的插件字段，保留现场的发现、抓取和独立插件设置。"""
    doc, desired = deepcopy(template), read_yaml(rendered)
    plugins = {p["type"]: p for p in doc["plugins"]}
    target = {p["type"]: p for p in desired["plugins"]}
    changed = {k.removeprefix("current_epp.") for k in diff}

    def parameters(kind):
        return plugins[kind].setdefault("parameters", {})

    if changed.intersection(SCORER_KEYS.values()):
        names = {p["name"]: p["type"] for p in doc["plugins"]}
        weights = {p["pluginRef"]: p["weight"] for p in desired["schedulingProfiles"][0]["plugins"] if "weight" in p}
        for kind in weights:
            if kind not in plugins:
                plugins[kind] = target[kind]
                doc["plugins"].append(plugins[kind])
        for profile in doc["schedulingProfiles"]:
            keep = [p for p in profile["plugins"] if names.get(p["pluginRef"]) not in SCORER_KEYS]
            index = next((i for i, p in enumerate(keep) if names.get(p["pluginRef"]) == "max-score-picker"), len(keep))
            keep[index:index] = [dict(pluginRef=plugins[k]["name"], weight=v) for k, v in weights.items()]
            profile["plugins"] = keep
    if "match_length_weight" in changed:
        params = parameters("prefix-cache-scorer")
        wanted = target["prefix-cache-scorer"].get("parameters", {})
        for key in ("matchLengthWeight", "matchLengthScaleTokens"):
            params.pop(key, None)
            if key in wanted:
                params[key] = wanted[key]
    if "max_concurrency" in changed:
        parameters("concurrency-detector")["maxConcurrency"] = target["concurrency-detector"]["parameters"]["maxConcurrency"]
    if changed.intersection({"shed_enabled", "shed_rules"}):
        kind = "objective-slo-admitter"
        doc["plugins"] = [p for p in doc["plugins"] if p["type"] != kind]
        if kind in target:
            plug = deepcopy(plugins.get(kind, target[kind]))
            plug["parameters"]["rules"] = target[kind]["parameters"]["rules"]
            plug["parameters"]["saturationDetectorRef"] = plugins["concurrency-detector"]["name"]
            doc["plugins"].append(plug)
    if "propagate_priority" in changed:
        doc.setdefault("requestHandler", {})["propagatePriority"] = desired["requestHandler"]["propagatePriority"]
    return "\n".join(yaml_lines(doc)) + "\n"


def _plan(spec, env, top, row, diff, date):
    objective = asdict(spec)
    objective["constraints"] = [asdict(c) for c in spec.constraints]
    doc = dict(objective=objective, profile=env.summary(), recommended=row)
    epp_yaml = endpoints = launch = target = None
    if "epp" in row:
        cfg = row["epp"]
        objective["cluster"] = dict(mode=cfg["mode"], replicas=top.replicas)
        doc["num_replicas"] = top.replicas
        bands = "priorityBands" in (top.epp_template or {}).get("flowControl", {})
        epp_yaml = render_epp_config(doc, endpoints_path=top.endpoints_path, include_priority_bands=bands)
        # 渲染器默认绑定引擎策略；低权限单只保留现役优先级传播开关。
        default = str(top.current_engine.policy == "priority").lower()
        actual = str(cfg["propagate_priority"]).lower()
        epp_yaml = epp_yaml.replace(f"  propagatePriority: {default}\n", f"  propagatePriority: {actual}\n", 1)
        if top.epp_template and "deployment_mode" not in diff:
            epp_yaml = _update_gateway(top.epp_template, epp_yaml, diff)
        if "deployment_mode" in diff or "prefill_replicas" in diff:
            endpoints = render_endpoints_yaml(top.replicas, kv_events=cfg["prefix_source"] == "exact_kv",
                                              prefill_replicas=top.prefill_replicas)
            if top.endpoint_template:
                document = read_yaml(endpoints)
                for old, new in zip(top.endpoint_template, document["endpoints"], strict=True):
                    labels = dict(old["labels"])
                    labels.pop("llm-d.ai/role", None)
                    new.update(name=old["name"], namespace=old["namespace"], address=old["address"],
                               labels=labels | new["labels"])
                endpoints = "\n".join(yaml_lines(document)) + "\n"
    if "parallel" in row:
        link = None if top.interconnect in ("tcp", "rdma") else top.interconnect
        doc.update(gpu_count=top.gpu_count, interconnect=link,
                   extra_profiles=[resolve_profile(spec.model, ROOT / p).summary() for p in top.extra_profiles])
    engine_changed = any(k.startswith("current_engine.") for k in diff)
    if engine_changed or endpoints or any(k in diff for k in ("tp", "dp", "ep")):
        target = top.current_engine
        launch = launch_plan(doc)
        if "epp" in row:
            launch["control_loop"] = {key: getattr(top, key) for key in BOUNDARIES}
            if top.deployment_mode == "cluster_disaggregated":
                launch["control_loop"]["kv_bytes_per_token"] = row["epp"]["kv_bytes_per_token"]
    payload = dict(target_engine=target, rendered_epp_yaml=epp_yaml, rendered_endpoints_yaml=endpoints,
                   launch_plan=launch, diff=diff)
    identity = _fingerprint([top.to_dict(), date, diff, objective, epp_yaml, launch])
    return ApplyPlan(identity, top.topology_id, top.mutable_scope, _risk(diff),
                     date + "T00:00:00+00:00", **payload)


def gain_pct(before, after):
    old = before["primary_value"]
    if old in (None, 0) or after["score"] is None:
        return None
    return 100 * (after["score"] - before["score"]) / abs(old)


def _summary(row, spec):
    keys = [spec.primary.metric, *(c.metric for c in spec.constraints)]
    return dict(metrics={k: row["metrics"].get(k) for k in keys}, raw=row["raw"], strict=row["strict"])


def advise(spec, topology: DeployedTopology, day_dir, *, min_gain_pct=3.0) -> dict:
    number(min_gain_pct, "min_gain_pct")
    data, requests = load_day_archive(day_dir, allow_dirty=True)
    top = topology.flat()
    result = dict(date=data["date"], topology_id=top.topology_id, mutable_scope=top.mutable_scope,
                  risk_tier="none", primary=asdict(spec.primary), status="closed",
                  survivorship_bias_warning=data["survivorship_bias_warning"], iterations_count=data["iterations_count"],
                  archive_sha256=data["files_sha256"]["replay_requests.jsonl"])
    if data["dirty"]:
        return result | dict(action="skip_dirty_data", summary="温频门禁未通过，保留归档，跳过建议。")
    if not top.profile_path or not (ROOT / top.profile_path).is_file():
        return result | dict(action="observing_only", summary=f"已积累 {data['iterations_count']} 个迭代样本；请标定并绑定 profile_path。")
    if not requests:
        return result | dict(action="observing_only", summary="当日没有可回放需求，请补齐请求 token 元数据。")
    replay = Replay(spec, top, requests)
    if top.deployment_mode.startswith("cluster"):
        top = replace(top, current_epp=_gateway(_epp(top, replay.env)))
    seen, rows, rejected = set(), [], []
    best_top = best = current = None
    for candidate in chain((top,), _candidates(top, replay.env, spec)):
        key = _fingerprint(candidate.to_dict())
        if key in seen:
            continue
        seen.add(key)
        try:
            row = replay.evaluate(candidate)
        except CapacityError as exc:
            rejected.append(dict(engine=candidate.current_engine.to_dict(), reason=str(exc)))
            continue
        if candidate == top:
            current = row
        rows.append(row)
        if row["strict"]["feasible"] and (best is None or row["strict"]["score"] > best["strict"]["score"]):
            best_top, best = candidate, row
    result.update(current_eval=_summary(current, spec) if current else None, candidates_count=len(rows),
                  excluded=rejected)
    if best is None:
        index = SCOPES.index(top.mutable_scope)
        escalate = (*SCOPES, "scale_out_hint")[index + 1]
        diagnosis = diagnose(rows, spec) if rows else dict(extrema=[], closest=[])
        return result | dict(action="infeasible_in_scope", diagnosis=diagnosis, next_scope=escalate,
                             summary=f"权限内 {len(rows)} 个可评估配置均未达标；建议复核 {escalate}。")
    gain = gain_pct(current["raw"], best["raw"]) if current else None
    result.update(recommended_eval=_summary(best, spec), gain_pct=gain)
    diff = _diff(top.to_dict(), best_top.to_dict())
    if not diff or (current and current["strict"]["feasible"] and gain is not None and gain < min_gain_pct):
        return result | dict(action="keep_current", summary="现役配置达标，继续沿用。")
    plan = _plan(spec, replay.env, best_top, best, diff, data["date"])
    reason = "推荐配置达到含余量的 SLO，等待运维审批。"
    if current and current["strict"]["feasible"] and gain is not None:
        reason = f"现役与推荐均达标，推荐的主目标预计改善 {gain:.2f}%，等待运维审批。"
    return result | dict(action="recommend_change", status="pending_approval", risk_tier=plan.risk_tier,
                         diff=diff, apply_plan=plan.to_dict(),
                         recommended_topology=best_top.to_dict(), summary=reason)


def write_advisory(result, out_dir):
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "advisory.json"
    lines = [f"# {result['date']} · {result['topology_id']}", "", result["summary"], "",
             f"动作 `{result['action']}`，状态 `{result['status']}`，风险 `{result['risk_tier']}`。"]
    if result["survivorship_bias_warning"]:
        lines.extend(["", "部分 429 请求缺少需求元数据，本次预测可能存在幸存者偏差。"])
    current, best = result.get("current_eval"), result.get("recommended_eval")
    if current or best:
        limits = {}
        for c in (current or best)["strict"]["constraints"]:
            limits.setdefault(c["metric"], []).append(f"{c['op']} {c['limit']:g}")
        lines.extend(["", "| 指标 | 当前预测 | 推荐预测 | 门槛（含余量） |", "| --- | ---: | ---: | --- |"])
        for metric in (current or best)["metrics"]:
            a = current["metrics"][metric] if current else None
            b = best["metrics"][metric] if best else None
            values = ["—" if v is None else f"{v:,.3f}" for v in (a, b)]
            bound = "，".join(limits.get(metric, ["—"]))
            lines.append(f"| {metric} | {values[0]} | {values[1]} | {bound} |")
    for field, change in result.get("diff", {}).items():
        lines.append(f"\n- `{field}` 从 `{change['before']}` 调为 `{change['after']}`。")
    for c in result.get("diagnosis", {}).get("extrema", []):
        lines.append(f"\n- `{c['metric']}` 权限内极值 {c['value']}，要求 {c['op']} {c['limit']}。")
    with locked(directory):
        if path.exists():
            previous = json.loads(path.read_text())
            if previous.get("status") in ("approved", "rejected"):
                raise ValueError("status 已有审批决定，请选择新的建议目录")
        json_file(path, result)
        atomic_write(directory / "advisory.md", ("\n".join(lines) + "\n").encode())
    return path
