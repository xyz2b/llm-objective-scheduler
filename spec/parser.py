"""目标声明。具体设备、网格默认值与策略实现由搜索器提供。"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

METRICS = ("requests_s", "output_tokens_s", "goodput_rps", "ttft_ms_p50", "ttft_ms_p99",
           "tbt_ms_p50", "tbt_ms_p99", "tpot_ms_p99", "e2e_ms_p99", "short_ttft_ms_p99",
           "short_tbt_ms_p99")


@dataclass(frozen=True)
class Primary:
    metric: str
    direction: str


@dataclass(frozen=True)
class Constraint:
    metric: str
    op: str
    threshold: float
    safety_margin: float


@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    description: str
    model: str
    workload: dict
    primary: Primary
    constraints: tuple[Constraint, ...]
    search_space: dict
    classes: dict = field(default_factory=dict)
    cluster: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _LegacyObjectiveSpec(ObjectiveSpec):
    # asdict 跳过 ClassVar，旧目标仍只导出七个历史字段。
    classes: ClassVar[dict]
    cluster: ClassVar[dict]

    def __post_init__(self):
        object.__setattr__(self, "classes", {})
        object.__setattr__(self, "cluster", {})


class SingleEngineSpace(dict):
    """旧网格从 get 读取默认候选，序列化只包含用户显式声明的字段。"""
    def get(self, key, default=None):
        if key == "policies" and default is not None:
            default = ["fcfs", "sjf", "aging", "slack", "vtc"]
        return super().get(key, default)


def fields(obj, label, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError(f"{label} 必须是对象")
    missing = set(required) - obj.keys()
    extra = obj.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"{label} 缺少字段 {sorted(missing)}，未知字段 {sorted(extra)}")


def number(value, label):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} 必须为有限非负数")
    return value


def margin(value):
    if number(value, "安全余量") >= 1:
        raise ValueError("安全余量须小于 1")
    return value


def string(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} 必须是非空字符串")
    return value


RATES = ("admit_rate", "shed_rate", "prefix_cache_hit_rate")
CLASS_METRICS = (*METRICS[:9], *RATES)


def is_valid_metric(name, classes=()):
    return isinstance(name, str) and (name in METRICS or name in RATES or any(
        name == f"{cls}_{suffix}" for cls in (*classes, "chat", "agent", "batch", "short", "long")
        for suffix in CLASS_METRICS))


def metric(name, classes=()):
    if not is_valid_metric(name, classes):
        raise ValueError(f"未知指标 {name}")
    return name


def parse(data):
    fields(data, "目标", ("name", "description", "workload", "primary"),
           ("model", "constraints", "default_safety_margin", "search_space", "classes", "cluster"))
    name = string(data["name"], "name")
    description = string(data["description"], "description")
    model = string(data.get("model", "qwen3-32b"), "model")
    work = data["workload"]
    if isinstance(work, dict) and "trace" in work:
        fields(work, "workload", ("trace",))
        string(work["trace"], "trace")
    else:
        fields(work, "workload", ("name", "rate"), ("count",))
        string(work["name"], "负载名")
        if not number(work["rate"], "rate") or type(work.get("count", 1)) is not int or work.get("count", 1) < 1:
            raise ValueError("rate 须大于零，count 须为正整数")
    classes = data.get("classes", {})
    if not isinstance(classes, dict):
        raise ValueError("classes 须为对象")
    for cls, conf in classes.items():
        string(cls, "类名")
        fields(conf, cls, (), ("priority", "ttft_slo_ms", "tpot_slo_ms", "sacrifice_order"))
        if type(conf.get("priority", 0)) is not int:
            raise ValueError("priority 须为整数")
        order = conf.get("sacrifice_order", 1)
        if type(order) is not int or order < 1:
            raise ValueError("sacrifice_order 须为正整数")
        for key in ("ttft_slo_ms", "tpot_slo_ms"):
            if not number(conf.get(key, 1), key):
                raise ValueError(f"{key} 须为正数")
    cluster = data.get("cluster", {})
    fields(cluster, "cluster", (), ("replicas", "mode", "prefix_source", "metrics_scrape_interval_s",
           "prefill_replicas", "decode_replicas", "gateway_overhead_ms", "nixl_ctrl_ms",
           "nixl_bw_gb_s", "kv_bytes_per_token", "pd_kv_blocks", "flow_control",
           "pd_prompt_tokens", "pd_non_cached_tokens", "pd_decode_overhead_ms"))
    if type(cluster.get("replicas", 1)) is not int or cluster.get("replicas", 1) < 1:
        raise ValueError("replicas 须为正整数")
    if cluster.get("mode", "aggregated") not in ("aggregated", "disaggregated", "auto"):
        raise ValueError("未知集群模式")
    if cluster.get("prefix_source", "approx_lru") not in ("approx_lru", "exact_kv"):
        raise ValueError("未知 prefix_source")
    number(cluster.get("metrics_scrape_interval_s", 0), "metrics_scrape_interval_s")
    for key in ("prefill_replicas", "decode_replicas", "kv_bytes_per_token"):
        if key in cluster and (type(cluster[key]) is not int or cluster[key] < 1):
            raise ValueError(f"{key} 须为正整数")
    for key in ("pd_prompt_tokens", "pd_non_cached_tokens"):
        if type(cluster.get(key, 0)) is not int or cluster.get(key, 0) < 0:
            raise ValueError(f"{key} 须为非负整数")
    for key in ("gateway_overhead_ms", "nixl_ctrl_ms", "pd_decode_overhead_ms"):
        number(cluster.get(key, 0), key)
    if not number(cluster.get("nixl_bw_gb_s", 1), "nixl_bw_gb_s"):
        raise ValueError("nixl_bw_gb_s 须为正数")
    if cluster.get("mode") == "disaggregated" and "replicas" in cluster:
        n = cluster["replicas"]
        pre, dec = (cluster.get(k) for k in ("prefill_replicas", "decode_replicas"))
        if (n < 2 or any(v >= n for v in (pre, dec) if v is not None)
                or (pre is not None and dec is not None and pre + dec != n)):
            raise ValueError("P/D 配比须覆盖全部副本且两侧均有副本")
    if cluster.get("mode") == "auto" and cluster.get("replicas") == 1:
        raise ValueError("auto 模式至少需要两个副本")
    if "pd_kv_blocks" in cluster and (type(cluster["pd_kv_blocks"]) is not int or cluster["pd_kv_blocks"] < 2):
        raise ValueError("pd_kv_blocks 至少需要两个块")
    if type(cluster.get("flow_control", False)) is not bool:
        raise ValueError("flow_control 须为布尔值")
    p = data["primary"]
    fields(p, "主目标", ("metric", "direction"))
    if p["direction"] not in ("maximize", "minimize"):
        raise ValueError("主目标方向应为 maximize 或 minimize")
    primary = Primary(metric(p["metric"], classes), p["direction"])
    default = margin(data.get("default_safety_margin", 0.0))
    constraints = []
    if not isinstance(data.get("constraints", []), list):
        raise ValueError("constraints 必须是列表")
    for c in data.get("constraints", []):
        fields(c, "约束", ("metric", "op", "threshold"), ("safety_margin",))
        if c["op"] not in ("<=", "<", ">=", ">"):
            raise ValueError(f"非法约束运算符 {c['op']}")
        constraints.append(Constraint(metric(c["metric"], classes), c["op"], number(c["threshold"], "阈值"),
                                      margin(c.get("safety_margin", default))))
    space = data.get("search_space", {})
    fields(space, "search_space", (), ("max_num_seqs", "max_num_batched_tokens", "policies", "deployable_only", "epp",
                                      "pd_prompt_tokens_grid", "safety_margin_pct"))
    if type(space.get("deployable_only", True)) is not bool:
        raise ValueError("deployable_only 必须为布尔值")
    for key, values in space.items():
        if key == "epp":
            fields(values, "epp", (), ("scorer_profiles", "shed_profiles"))
            for group in values.values():
                if not isinstance(group, (list, dict)) or not group:
                    raise ValueError("EPP 档位须为非空名称列表或配置映射")
            continue
        if key == "safety_margin_pct":
            if number(values, key) >= 100:
                raise ValueError("safety_margin_pct 须小于 100")
            continue
        if key == "deployable_only":
            continue
        if not isinstance(values, list) or not values:
            raise ValueError(f"{key} 需要非空候选列表")
        for v in values:
            if key == "policies":
                string(v, key)
            elif type(v) is not int or v < (0 if key == "pd_prompt_tokens_grid" else 1):
                raise ValueError(f"{key} 需要正整数")
        if len(set(values)) != len(values):
            raise ValueError(f"{key} 含重复候选")
    args = (name, description, model, dict(work), primary, tuple(constraints))
    if "cluster" in data or "classes" in data:
        return ObjectiveSpec(*args, dict(space), classes, cluster)
    return _LegacyObjectiveSpec(*args, SingleEngineSpace(space))


def load(path):
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"目标文件需要合法 JSON，第 {exc.lineno} 行第 {exc.colno} 列") from exc
    return parse(data)
