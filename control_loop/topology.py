"""从静态声明、历史推荐或已渲染的部署包读取当前拓扑。"""
from collections import Counter, defaultdict
from dataclasses import dataclass, fields, replace
import json
from pathlib import Path

from apply.deployer import plan as render_launch, referenced_profile
from apply.epp_config import render_epp_config
from cost_model.parallel import interconnect_config
from cost_model.profile import portable
from simulator import EPPConfig
from .interfaces import EngineParams, SCOPES, ValueObject, choice, minimum

MODES = ("single", "parallel", "cluster_aggregated", "cluster_disaggregated")
BOUNDARIES = ("pd_kv_blocks", "kv_bytes_per_token", "nixl_ctrl_ms", "nixl_bw_gb_s",
              "gateway_overhead_ms", "metrics_scrape_interval_s", "flow_control")
EPP_LAYOUT = ("mode", "prefill_replicas", "decode_replicas", *BOUNDARIES)
GROUP_FIELDS = ("version", "topology_id", "mutable_scope", "groups", "links", "current_epp",
                "epp_template", "endpoint_template", "endpoints_path")


@dataclass(frozen=True)
class ReplicaGroup(ValueObject):
    """共享机型、互联和引擎参数的一组副本。"""
    group_id: str
    profile_path: str | None
    gpu_count: int
    interconnect: str | dict | None
    max_tp_domain: int | None
    role: str
    replicas: int
    tp: int
    dp: int
    ep: bool
    current_engine: EngineParams

    def __post_init__(self) -> None:
        super().__post_init__()
        choice("role", self.role, ("aggregated", "prefill", "decode"))
        for key in ("replicas", "tp", "dp"):
            minimum(key, getattr(self, key), 1)
        if self.gpu_count != self.replicas * self.tp * self.dp:
            raise ValueError("gpu_count 须等于 replicas × tp × dp")
        if self.max_tp_domain is not None:
            minimum("max_tp_domain", self.max_tp_domain, self.tp)
        if self.interconnect is not None and self.interconnect not in ("rdma", "tcp"):
            interconnect_config(self.interconnect)


@dataclass(frozen=True)
class GroupLink(ValueObject):
    """两个副本组之间实测或静态声明的传输边界。"""
    from_group: str
    to_group: str
    transport: str
    pd_supported: bool
    ctrl_ms: float
    bw_gb_s: float

    def __post_init__(self) -> None:
        super().__post_init__()
        choice("transport", self.transport, ("nvlink", "rdma", "tcp"))
        if self.from_group == self.to_group:
            raise ValueError("to_group 不能等于 from_group")
        minimum("ctrl_ms", self.ctrl_ms, 0)
        if self.bw_gb_s <= 0:
            raise ValueError("bw_gb_s 须为正数")


@dataclass(frozen=True)
class DeployedTopology(ValueObject):
    """一个部署的资源、网络、现状及授权；平铺和分组声明互斥。"""
    topology_id: str
    mutable_scope: str = "engine_and_epp"
    version: int = 1
    current_epp: dict | None = None
    profile_path: str | None = None
    extra_profiles: tuple[str, ...] = ()
    gpu_count: int | None = None
    interconnect: str | dict | None = None
    max_tp_domain: int | None = None
    pd_supported: bool = True
    deployment_mode: str | None = None
    replicas: int = 1
    tp: int = 1
    dp: int = 1
    ep: bool = False
    prefill_replicas: int | None = None
    decode_replicas: int | None = None
    current_engine: EngineParams | None = None
    pd_kv_blocks: int | None = None
    kv_bytes_per_token: int | None = None
    nixl_ctrl_ms: float = 63.51
    nixl_bw_gb_s: float = 20.59
    gateway_overhead_ms: float = 0.0
    metrics_scrape_interval_s: float = 0.0
    flow_control: bool = False
    groups: tuple[ReplicaGroup, ...] | None = None
    links: tuple[GroupLink, ...] | None = None
    endpoints_path: str = "/etc/epp/endpoints.yaml"

    epp_template: dict | None = None
    endpoint_template: tuple[dict, ...] = ()

    def to_dict(self) -> dict:
        data = super().to_dict()
        if self.groups is not None:
            return {k: data[k] for k in GROUP_FIELDS}
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "DeployedTopology":
        if isinstance(data, dict) and data.get("groups") is not None:
            conflicts = set(data) - set(GROUP_FIELDS)
            if conflicts:
                raise ValueError(f"groups 与平铺字段 {sorted(conflicts)} 互斥")
        return super().from_dict(data)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.version != 1:
            raise ValueError("version 仅支持 1")
        if self.current_epp is not None:
            self._normalize_epp()
            super().__post_init__()
            EPPConfig.from_dict(self.current_epp)
        if self.groups is not None:
            self._validate_groups()
            return
        if self.links is not None:
            raise ValueError("links 需要非空 groups")
        choice("deployment_mode", self.deployment_mode, MODES)
        if self.current_engine is None or self.gpu_count is None:
            raise ValueError("平铺拓扑须提供 current_engine 与 gpu_count")
        if self.mutable_scope in SCOPES[:2] and not self.deployment_mode.startswith("cluster_"):
            raise ValueError("mutable_scope 网关权限只适用于 cluster 模式")
        if self.deployment_mode in MODES[:2] and self.replicas != 1:
            raise ValueError("replicas 在 single/parallel 下须为 1，独立并行副本用 dp")
        if self.deployment_mode != "parallel" and (self.tp, self.dp, self.ep) != (1, 1, False):
            raise ValueError("tp/dp/ep 多卡布局需要 parallel 模式")
        if self.deployment_mode == "cluster_disaggregated":
            if not self.pd_supported:
                raise ValueError("pd_supported=False 与现役 P/D 冲突")
            for key in ("prefill_replicas", "decode_replicas"):
                if getattr(self, key) is None or getattr(self, key) < 1:
                    raise ValueError(f"{key} 须为正整数")
            if self.prefill_replicas + self.decode_replicas != self.replicas:
                raise ValueError("prefill_replicas + decode_replicas 须等于 replicas")
        elif self.prefill_replicas is not None or self.decode_replicas is not None:
            raise ValueError("prefill_replicas/decode_replicas 仅限 P/D 模式")
        if self.gpu_count != self.replicas * self.tp * self.dp:
            raise ValueError("gpu_count 须等于 replicas × tp × dp")
        self.effective_groups()  # 复用每组的并行与互联校验。
        for key in ("nixl_ctrl_ms", "gateway_overhead_ms", "metrics_scrape_interval_s"):
            minimum(key, getattr(self, key), 0)
        if self.nixl_bw_gb_s <= 0:
            raise ValueError("nixl_bw_gb_s 须为正数")
        if self.kv_bytes_per_token is not None:
            minimum("kv_bytes_per_token", self.kv_bytes_per_token, 1)
        if self.pd_kv_blocks is not None:
            minimum("pd_kv_blocks", self.pd_kv_blocks, 2)

    def _normalize_epp(self) -> None:
        # 兼容旧推荐中的完整 EPPConfig；重复声明的物理边界必须一致。
        cfg = dict(self.current_epp)
        defaults = {f.name: f.default for f in fields(self)}
        for key in EPP_LAYOUT:
            if key not in cfg:
                continue
            value = cfg.pop(key)
            if value is None:
                continue
            if self.groups is not None:
                raise ValueError(f"groups 与 current_epp.{key} 互斥")
            if key == "mode":
                if self.deployment_mode != "cluster_" + value:
                    raise ValueError("current_epp.mode 与 deployment_mode 不一致")
                continue
            current = getattr(self, key)
            if current != defaults[key] and value != current:
                raise ValueError(f"current_epp.{key} 与拓扑字段 {key} 不一致")
            object.__setattr__(self, key, value)
        object.__setattr__(self, "current_epp", cfg)

    def _validate_groups(self) -> None:
        if not self.groups:
            raise ValueError("groups 不能为空")
        for f in fields(self):
            if f.name not in GROUP_FIELDS and getattr(self, f.name) != f.default:
                raise ValueError(f"groups 与平铺字段 {f.name} 互斥")
        ids = {g.group_id for g in self.groups}
        if len(ids) != len(self.groups):
            raise ValueError("groups.group_id 重复")
        pairs = set()
        for link in self.links or ():
            pair = (link.from_group, link.to_group)
            if not set(pair) <= ids or pair in pairs:
                raise ValueError(f"links 的组引用不存在或重复：{pair}")
            pairs.add(pair)
        roles = {g.role for g in self.groups}
        if roles not in ({"aggregated"}, {"prefill", "decode"}):
            raise ValueError("groups.role 须全为 aggregated 或同时包含 prefill 与 decode")
        if self.mutable_scope in SCOPES[:2] and any((g.tp, g.dp) != (1, 1) for g in self.groups):
            raise ValueError("mutable_scope 网关权限只适用于独立集群副本")

    def effective_groups(self) -> tuple[ReplicaGroup, ...]:
        if self.groups is not None:
            return self.groups
        roles = [("aggregated", self.replicas)]
        if self.deployment_mode == "cluster_disaggregated":
            roles = [("prefill", self.prefill_replicas), ("decode", self.decode_replicas)]
        return tuple(ReplicaGroup(role, self.profile_path, n * self.tp * self.dp, self.interconnect,
                                  self.max_tp_domain, role, n, self.tp, self.dp, self.ep, self.current_engine)
                     for role, n in roles)

    @property
    def is_heterogeneous(self) -> bool:
        groups = self.effective_groups()
        keys = ("profile_path", "current_engine", "interconnect", "max_tp_domain", "tp", "dp", "ep")
        networks = {(l.transport, l.pd_supported, l.ctrl_ms, l.bw_gb_s) for l in self.links or ()}
        return len(networks) > 1 or any(getattr(g, k) != getattr(groups[0], k) for g in groups[1:] for k in keys)

    def flat(self) -> "DeployedTopology":
        if self.groups is None:
            return self
        if self.is_heterogeneous:
            raise ValueError("groups 含异构机型、引擎或互联；8A 暂不支持异构联合回放")
        first = self.groups[0]
        roles = Counter()
        for g in self.groups:
            roles[g.role] += g.replicas
        pd = "prefill" in roles
        links = self.links or ()
        network = {(l.pd_supported, l.ctrl_ms, l.bw_gb_s) for l in links}
        if len(network) > 1:
            raise ValueError("links 含异构传输参数；8A 暂不支持混合连接回放")
        if pd:
            paths = {(l.from_group, l.to_group) for l in links if l.pd_supported}
            for p in self.groups:
                for d in self.groups:
                    if p.role == "prefill" and d.role == "decode" and (p.group_id, d.group_id) not in paths:
                        raise ValueError(f"links 缺少可用 P/D 路径 {p.group_id} → {d.group_id}")
        mode = "cluster_disaggregated" if pd else "cluster_aggregated"
        if (first.tp, first.dp, first.ep) != (1, 1, False):
            mode = "parallel"
        supported, ctrl, bw = next(iter(network), (False, self.nixl_ctrl_ms, self.nixl_bw_gb_s))
        if not pd and len(self.groups) > 1:
            # 压平后会枚举所有 P/D 配比；只有任意两组都可互传时才能放开。
            connected = {(l.from_group, l.to_group) for l in links if l.pd_supported}
            supported = all((a.group_id, b.group_id) in connected
                            for a in self.groups for b in self.groups if a != b)
        return replace(self, groups=None, links=None, profile_path=first.profile_path, deployment_mode=mode,
                       gpu_count=sum(g.gpu_count for g in self.groups), replicas=sum(roles.values()),
                       tp=first.tp, dp=first.dp, ep=first.ep, current_engine=first.current_engine,
                       interconnect=first.interconnect, max_tp_domain=first.max_tp_domain,
                       prefill_replicas=roles.get("prefill"), decode_replicas=roles.get("decode"),
                       pd_supported=supported, nixl_ctrl_ms=ctrl, nixl_bw_gb_s=bw)


def _document(value):
    if isinstance(value, (str, Path)):
        return json.loads(Path(value).read_text())
    return value


def _gateway(config):
    return {k: v for k, v in config.items() if k not in EPP_LAYOUT}


def from_recommendation(recommendation_doc, *, mutable_scope="engine_and_epp", **overrides) -> DeployedTopology:
    doc = _document(recommendation_doc)
    row = doc.get("recommended")
    if not row:
        raise ValueError("recommended 为空，无法还原部署")
    env = referenced_profile(doc["objective"]["model"], doc.get("profile"))
    if doc.get("profile_sha256", env.cost_model["sha256"]) != env.cost_model["sha256"]:
        raise ValueError("profile_sha256 与推荐不符")
    values = dict(profile_path=portable(env.source), topology_id=env.profile_id, mutable_scope=mutable_scope,
                  gpu_count=doc.get("gpu_count", 1), deployment_mode="single",
                  current_engine=EngineParams.from_dict(row["params"]))
    if "num_replicas" in doc:
        cfg = row["epp"]
        values.update(deployment_mode="cluster_" + cfg.get("mode", "aggregated"), replicas=doc["num_replicas"],
                      gpu_count=doc["num_replicas"], current_epp=_gateway(cfg))
        values.update({k: cfg[k] for k in EPP_LAYOUT[1:] if k in cfg})
    elif "parallel" in row:
        values.update(deployment_mode="parallel", interconnect=doc.get("interconnect"), **row["parallel"])
        values["extra_profiles"] = tuple(ref["path"] for ref in doc.get("extra_profiles", ()))
    return DeployedTopology(**(values | overrides))


class StaticTopologyProvider:
    """加载声明式 JSON、拓扑对象或历史推荐。"""
    def __init__(self, source, **overrides):
        self.source, self.overrides = source, overrides

    @classmethod
    def from_recommendation(cls, recommendation_doc, **overrides) -> "StaticTopologyProvider":
        return cls(from_recommendation(recommendation_doc, **overrides))

    def snapshot(self) -> DeployedTopology:
        doc = _document(self.source)
        if isinstance(doc, DeployedTopology):
            return replace(doc, **self.overrides)
        if "recommended" in doc:
            return from_recommendation(doc, **self.overrides)
        return DeployedTopology.from_dict(doc | self.overrides)


SCORER_KEYS = {"prefix-cache-scorer": "w_prefix", "queue-scorer": "w_queue",
               "kv-cache-utilization-scorer": "w_kv", "running-requests-size-scorer": "w_running"}


def _read_epp(doc, replicas):
    if doc.get("kind") != "EndpointPickerConfig":
        raise ValueError("epp_config.yaml.kind 需要 EndpointPickerConfig")
    plugins = {p["type"]: p.get("parameters", {}) for p in doc["plugins"]}
    refs = {p["name"]: p["type"] for p in doc["plugins"]}
    weights = []
    for profile in doc["schedulingProfiles"]:
        mapping = dict.fromkeys(SCORER_KEYS.values(), 0.)
        for item in profile["plugins"]:
            name = refs[item["pluginRef"]]
            if name in SCORER_KEYS:
                mapping[SCORER_KEYS[name]] = item.get("weight", 1.)
            elif "weight" in item:
                raise ValueError(f"schedulingProfiles 含未建模的 scorer {name}")
        weights.append(mapping)
    if not weights or any(w != weights[0] for w in weights):
        raise ValueError("schedulingProfiles 缺失或各角色 scorer 权重不同")
    cfg = dict(weights[0], propagate_priority=doc.get("requestHandler", {}).get("propagatePriority", False))
    if "prefix-based-pd-decider" in plugins:
        decider = plugins["prefix-based-pd-decider"]
        cfg.update(pd_prompt_tokens=decider["promptTokens"], pd_non_cached_tokens=decider["nonCachedTokens"])
    if "prefix-based-pd-decider" in plugins:
        decider = plugins["prefix-based-pd-decider"]
        cfg.update(pd_prompt_tokens=decider["promptTokens"], pd_non_cached_tokens=decider["nonCachedTokens"])
    prefix = plugins.get("prefix-cache-scorer", {})
    cfg["match_length_weight"] = prefix.get("matchLengthWeight", 0.)
    if "matchLengthScaleTokens" in prefix:
        cfg["match_length_scale_tokens"] = prefix["matchLengthScaleTokens"]
    cfg["prefix_source"] = "exact_kv" if "precise-prefix-cache-producer" in plugins else "approx_lru"
    approx = plugins.get("approx-prefix-cache-producer", {})
    if "lruCapacityPerServer" in approx:
        cfg["lru_capacity_per_server"] = approx["lruCapacityPerServer"]
    cfg["max_concurrency"] = plugins["concurrency-detector"]["maxConcurrency"]
    classifier = plugins.get("objective-classifier", {})
    cfg["class_priorities"] = classifier.get("classPriorities", {})
    if classifier:
        thresholds = classifier["tokenThresholds"]
        cfg.update(default_class=classifier["defaultClass"], short_max_input_tokens=thresholds["shortMaxInputTokens"],
                   long_min_input_tokens=thresholds["longMinInputTokens"])
    admission = plugins.get("objective-slo-admitter", {})
    rules = admission.get("rules", []) if replicas <= admission.get("maxEndpoints", replicas) else []
    names = dict(kvUsageThreshold="kv_usage_threshold", waitingQueueThreshold="waiting_queue_threshold",
                 concurrencySaturationThreshold="concurrency_saturation_threshold")
    cfg["shed_rules"] = [dict(req_class=r["class"], max_priority=r["maxPriority"],
                              **{v: r[k] for k, v in names.items() if k in r}) for r in rules]
    cfg["shed_enabled"] = bool(rules)
    interval = plugins.get("metrics-data-source", {}).get("interval", "0s")
    factor = .001 if interval.endswith("ms") else 1.
    seconds = float(interval.removesuffix("ms").removesuffix("s")) * factor
    return cfg, seconds, plugins["file-discovery"]["path"]


def _replica_engine(cmd, params):
    def flag(name, default):
        arg = "--" + name.replace("_", "-")
        values = []
        for index, token in enumerate(cmd):
            if token.startswith(arg + "="):
                values.append(token.split("=", 1)[1])
            elif token == arg:
                if index + 1 == len(cmd):
                    raise ValueError(f"replicas.cmd.{name} 缺少参数值")
                values.append(cmd[index + 1])
        if len(values) > 1:
            raise ValueError(f"replicas.cmd.{name} 重复声明")
        return values[0] if values else default
    return EngineParams(int(flag("max_num_batched_tokens", params["max_num_batched_tokens"])),
                        int(flag("max_num_seqs", params["max_num_seqs"])),
                        flag("scheduling_policy", params.get("scheduling_policy", "fcfs")),
                        flag("kv_cache_dtype", params.get("kv_cache_dtype", "auto")))


def _companion_calibration(directory, launch, epp, endpoints_path):
    """历史包未在启动计划内保存传输标定，仅采信可重建现役配置的推荐。"""
    values = {}
    for path in sorted(directory.glob("*.json")):
        if path.name == "vllm_launch_plan.json":
            continue
        doc = _document(path)
        if not isinstance(doc, dict) or not doc.get("recommended") or doc.get("num_replicas") != launch["num_replicas"]:
            continue
        bands = "priorityBands" in epp.get("flowControl", {})
        if render_launch(doc) != launch or read_yaml(render_epp_config(
                doc, endpoints_path=endpoints_path, include_priority_bands=bands)) != epp:
            continue
        overhead = doc["recommended"]["epp"].get("pd_decode_overhead_ms")
        if overhead:
            values["pd_decode_overhead_ms"] = overhead
        overhead = doc["recommended"]["epp"].get("pd_decode_overhead_ms")
        if overhead:
            values["pd_decode_overhead_ms"] = overhead
        cluster = doc["objective"].get("cluster", {})
        for key in ("gateway_overhead_ms", "pd_kv_blocks", "kv_bytes_per_token", "nixl_ctrl_ms", "nixl_bw_gb_s"):
            if key in cluster:
                if key in values and values[key] != cluster[key]:
                    raise ValueError(f"{key} 在匹配部署的历史推荐中存在歧义")
                values[key] = cluster[key]
    return values


def discover_from_bundle(bundle_dir, *, mutable_scope="engine_and_epp", **overrides) -> DeployedTopology:
    directory = Path(bundle_dir)
    plan = _document(directory / "vllm_launch_plan.json")
    eps = read_yaml((directory / "endpoints.yaml").read_text())["endpoints"]
    epp = read_yaml((directory / "epp_config.yaml").read_text())
    cfg, seconds, path = _read_epp(epp, len(eps))
    replicas = plan["replicas"]
    if len(eps) != len(replicas) or len(eps) != plan["num_replicas"]:
        raise ValueError("endpoints 与 launch_plan.num_replicas 不一致")
    def endpoint_port(rep):
        for arg in rep.get("sidecar_cmd", []):
            if arg.startswith("--port="):
                return int(arg.split("=")[1])
        return rep["port"]
    ports = {endpoint_port(rep): rep for rep in replicas}
    roles = Counter()
    engines = defaultdict(set)
    blocks = set()
    ordered_eps = {}
    for ep in eps:
        rep = ports.pop(int(ep["port"]), None)
        if rep is None:
            raise ValueError("endpoints.port 重复或与启动计划不符")
        role = ep.get("labels", {}).get("llm-d.ai/role", "aggregated")
        if role != rep.get("role", "aggregated"):
            raise ValueError("endpoints.role 与 launch_plan.role 不符")
        ordered_eps[rep["port"]] = ep
        roles[role] += 1
        engines[role].add(_replica_engine(rep["cmd"], plan["params"]))
        if "expected_kv_blocks" in rep:
            blocks.add(rep["expected_kv_blocks"])
    for role, configs in engines.items():
        if len(configs) != 1:
            raise ValueError(f"current_engine 同角色 {role} 副本参数漂移")
    all_engines = set().union(*engines.values())
    if len(all_engines) != 1 or len(blocks) > 1:
        raise ValueError("current_engine 或 expected_kv_blocks 异构，需声明 groups")
    if set(roles) not in ({"aggregated"}, {"prefill", "decode"}):
        raise ValueError("endpoints.role 需要聚合或完整 P/D 两组")
    pd = "prefill" in roles
    ref = plan.get("profile") or {}
    if ref.get("path"):
        referenced_profile(plan["model"], ref)
    values = dict(topology_id=directory.name, mutable_scope=mutable_scope, profile_path=ref.get("path"),
                  gpu_count=plan["gpu_count"], replicas=len(eps), deployment_mode="cluster_aggregated",
                  interconnect=ref.get("gpu", {}).get("interconnect"), current_epp=cfg, endpoints_path=path,
                  current_engine=all_engines.pop(), metrics_scrape_interval_s=seconds,
                  epp_template=epp, endpoint_template=tuple(ordered_eps[r["port"]] for r in replicas),
                  flow_control="flowControl" in epp.get("featureGates", []))
    if pd:
        values.update(deployment_mode="cluster_disaggregated", prefill_replicas=roles["prefill"],
                      decode_replicas=roles["decode"], pd_kv_blocks=next(iter(blocks), None))
    calibrated = plan.get("control_loop")
    if calibrated is None:
        calibrated = _companion_calibration(directory, plan, epp, path)
    if "pd_decode_overhead_ms" in calibrated:
        cfg["pd_decode_overhead_ms"] = calibrated["pd_decode_overhead_ms"]
    if "pd_decode_overhead_ms" in calibrated:
        cfg["pd_decode_overhead_ms"] = calibrated["pd_decode_overhead_ms"]
    values.update({k: calibrated[k] for k in BOUNDARIES if k in calibrated})
    return DeployedTopology(**(values | overrides))


class FileBundleTopologyProvider:
    """按需读取文件发现 EPP 部署包并检查副本一致性。"""
    def __init__(self, bundle_dir, *, mutable_scope="engine_and_epp", **overrides):
        self.bundle_dir, self.options = bundle_dir, dict(mutable_scope=mutable_scope, **overrides)

    def snapshot(self) -> DeployedTopology:
        return discover_from_bundle(self.bundle_dir, **self.options)


def read_yaml(source: str) -> dict:
    """优先使用 sweep 已安装的 YAML 读取器；精简环境也能读取本项目渲染的子集。"""
    if source.lstrip().startswith("{"):
        return json.loads(source)
    try:
        from yaml import safe_load
    except ImportError:
        return _rendered_yaml(source)
    return safe_load(source)


def _rendered_yaml(source: str) -> dict:
    """解析 apply.epp_config.yaml_lines 的映射、列表及 JSON 标量。"""
    def scalar(value):
        try:
            return json.loads(value)
        except ValueError:
            if not value or value[0] in "&*![{'|\"#>":
                raise ValueError(f"YAML 标量 {value!r} 超出部署包格式")
            return value

    lines = []
    for line in source.splitlines():
        content = line.lstrip(" ")
        if not content or content.startswith("#"):
            continue
        indent = len(line) - len(content)
        if content.startswith("- "):
            lines.append((indent, "-"))
            lines.append((indent + 2, content[2:]))
        else:
            lines.append((indent, content))
    pos = 0

    def block(indent):
        nonlocal pos
        seq = lines[pos][1] == "-"
        result = [] if seq else {}
        while pos < len(lines) and lines[pos][0] == indent:
            text = lines[pos][1]
            pos += 1
            if seq:
                if text != "-" or pos >= len(lines) or lines[pos][0] != indent + 2:
                    raise ValueError("YAML 列表项缩进无效")
                if ": " in lines[pos][1] or lines[pos][1].endswith(":"):
                    result.append(block(indent + 2))
                else:
                    result.append(scalar(lines[pos][1]))
                    pos += 1
            else:
                key, sep, value = text.partition(":")
                key = scalar(key)
                if not sep or not isinstance(key, str) or key in result:
                    raise ValueError(f"YAML 字段 {key!r} 无效或重复")
                if value.strip():
                    result[key] = scalar(value.strip())
                elif pos < len(lines) and lines[pos][0] == indent + 2:
                    result[key] = block(indent + 2)
                else:
                    raise ValueError(f"YAML 字段 {key!r} 缺少值")
        return result

    if not lines or lines[0][0] != 0:
        raise ValueError("YAML 顶层缺少映射")
    doc = block(0)
    if pos != len(lines) or not isinstance(doc, dict):
        raise ValueError("YAML 缩进或顶层格式无效")
    return doc
