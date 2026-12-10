"""单副本内 TP/EP 的冷启动估算。时延用 ms，带宽用十进制 GB/s，容量用 GiB。"""
from math import floor

from spec.parser import fields, number
from .registry import architecture_for, effective_exec_layers, integer, validate_loop_config

LINK_PRESETS = {"nvlink": dict(alpha_us=8, bw_gb_s=400), "pcie": dict(alpha_us=30, bw_gb_s=30)}


def interconnect_config(value):
    if isinstance(value, str):
        if value not in LINK_PRESETS:
            raise ValueError(f"未知互联 {value}")
        value = {"kind": value, **LINK_PRESETS[value]}
    fields(value, "interconnect", ("alpha_us", "bw_gb_s"), ("kind", "c_fixed_ms", "imbalance_factor"))
    if "kind" in value and value["kind"] not in LINK_PRESETS:
        raise ValueError("未知互联类型")
    number(value["alpha_us"], "alpha_us")
    number(value.get("c_fixed_ms", 0), "c_fixed_ms")
    if not number(value["bw_gb_s"], "bw_gb_s") or number(value.get("imbalance_factor", 1), "imbalance_factor") < 1:
        raise ValueError("带宽须为正，imbalance_factor 须 ≥ 1")
    return dict(value)


def validate_parallel(model_cfg, gpu_count, tp, dp=1, ep=False):
    validate_loop_config(model_cfg)
    integer(gpu_count, "gpu_count")
    integer(tp, "tp")
    integer(dp, "dp")
    if tp * dp > gpu_count or type(ep) is not bool:
        raise ValueError("tp × dp 超出卡数或 ep 不是布尔值")
    arch = architecture_for(model_cfg["architecture"])
    arch.params(model_cfg)
    heads, kv = model_cfg.get("num_heads"), model_cfg.get("num_kv_heads")
    if heads is not None and integer(heads, "num_heads") % tp:
        raise ValueError("num_heads 必须能被 tp 整除")
    replicas = 1
    if kv is not None:
        integer(kv, "num_kv_heads")
        if max(kv, tp) % min(kv, tp):
            raise ValueError("KV 头无法在 tp 各卡间均匀切分或复制")
        replicas = max(1, tp // kv)
    if ep and (model_cfg["architecture"] != "moe" or model_cfg["num_experts"] % tp):
        raise ValueError("EP 需要 MoE 且专家数须能被副本内的 tp 整除")
    return dict(kv_head_replicas=replicas, warnings=[f"每个 KV 头复制 {replicas} 份"] if replicas > 1 else [])


def validate_cost_topology(model, parallel):
    fields(parallel, "成本模型并行档", (), ("tensor_parallel_size", "enable_expert_parallel"))
    tp = parallel.get("tensor_parallel_size", 1)
    validate_parallel(model, tp, tp, ep=parallel.get("enable_expert_parallel", False))


def estimate_tp_kv_blocks(single_blocks, tp, *, kv_head_replicas=1, usable_vram_gib=None, weight_gib=None):
    integer(single_blocks, "single_blocks", 2)
    integer(tp, "tp")
    integer(kv_head_replicas, "kv_head_replicas")
    if tp % kv_head_replicas:
        raise ValueError("KV 副本数须整除 tp")
    if usable_vram_gib is not None:
        number(usable_vram_gib, "usable_vram_gib")
    if weight_gib is not None:
        number(weight_gib, "weight_gib")
    if usable_vram_gib is None or weight_gib is None:
        # 缺少权重账时只给线性容量，不计每副本少存权重释放的空间。
        return single_blocks * tp // kv_head_replicas
    avail, weight = usable_vram_gib, weight_gib
    if avail <= weight:
        raise ValueError("单卡可用显存须大于权重")
    if tp == 1:
        return single_blocks
    return floor(single_blocks * (tp * avail - weight) / ((avail - weight) * kv_head_replicas))


class ParallelCostModel:
    source = "estimated"

    def __init__(self, base, model_cfg, tp, ep=False, *, interconnect=None):
        parallel = base.parallel or {}
        if (base.architecture != model_cfg["architecture"]
                or any(model_cfg.get(k) != v for k, v in base.arch_params.items())
                or parallel.get("tensor_parallel_size", 1) != 1 or parallel.get("enable_expert_parallel", False)):
            raise ValueError("并行估算需要相同架构的单卡成本模型")
        self.kv_head_replicas = validate_parallel(model_cfg, tp, tp, ep=ep)["kv_head_replicas"]
        self.base = base
        self.alpha_step_ms = self.beta_step_ms_per_tok = 0.
        self.alpha_ep_ms = self.beta_ep_ms_per_tok = 0.
        if tp > 1:
            link = interconnect_config(interconnect)
            layers = effective_exec_layers(model_cfg)
            hidden = integer(model_cfg.get("hidden_size"), "hidden_size")
            ar_rounds = layers if ep else 2 * layers
            remote = (tp - 1) / tp
            payload = 2 * hidden / (link["bw_gb_s"] * 1e6)  # BF16 bytes / (bytes/ms)
            self.alpha_step_ms = ar_rounds * link["alpha_us"] / 1000 + link.get("c_fixed_ms", 0)
            self.beta_step_ms_per_tok = ar_rounds * 2 * remote * payload
            if ep:
                ep_rounds = 2 * layers  # Dispatch + Combine
                self.alpha_ep_ms = ep_rounds * link["alpha_us"] / 1000
                self.beta_ep_ms_per_tok = ep_rounds * remote * model_cfg["top_k"] * payload * link.get("imbalance_factor", 1)
        self.coefficients = {path: {k: c * (self.kv_head_replicas if k in ("kv_tokens_sum", "kv_tokens_max") else 1) / tp
                                    for k, c in coefs.items()} for path, coefs in base.coefficients.items()}

    def predict_step(self, batch_spec):
        f = self.base.features(batch_spec)
        tokens = f["num_scheduled_tokens"]
        if not tokens:
            return 0.
        compute = sum(c * f[k] for k, c in self.coefficients[f["path"]].items())
        return compute + self.alpha_step_ms + self.alpha_ep_ms + tokens * (self.beta_step_ms_per_tok + self.beta_ep_ms_per_tok)

    def predict_trace(self, iterations):
        return [self.predict_step(row) for row in iterations]

