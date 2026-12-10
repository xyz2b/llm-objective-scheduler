"""架构定义供成本拟合、环境校验和预测共用。"""
from dataclasses import dataclass, field
from typing import Callable

MIXED = ("base", "num_decode_tokens", "num_prefill_tokens", "prefill_attn_area", "kv_tokens_sum", "piecewise")
LOOP_DIMENSIONS = ("num_loop_steps", "num_recurrent_layers", "kv_loop_multiplier")
EXPLANATIONS = {
    "base": ("ms/步", "权重流读及固定执行开销"),
    "num_decode_tokens": ("ms/decode token", "额外 decode token 的投影与采样增量"),
    "padded_tokens": ("ms/档位 token", "图按补齐行数执行的增量"),
    "kv_tokens_sum": ("ms/KV token", "总上下文的边际访存耗时"),
    "kv_tokens_max": ("ms/最长序列 token", "控制总 KV 后的长序列拖尾增量"),
    "num_prefill_tokens": ("ms/prefill token", "投影与 MLP 的线性计算量"),
    "prefill_attn_area": ("ms/因果 query-key 对", "完整注意力层 QK 与 AV 的计算量"),
    "prefill_above_ridge": ("ms/token", "越过 Roofline 拐点后的附加边际耗时"),
    "piecewise": ("ms/步", "分段图相对 Eager 的附加成本"),
    "eager": ("ms/步", "Eager 路径相对分段图（PIECEWISE）的附加固定开销"),
}


def integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} 须为 ≥ {minimum} 的整数")
    return value


def validate_loop_config(model: dict) -> tuple[int, int | None, int]:
    steps = integer(model.get("num_loop_steps", 1), "num_loop_steps")
    kv_mult = integer(model.get("kv_loop_multiplier", steps), "kv_loop_multiplier")
    if kv_mult > steps:
        raise ValueError("kv_loop_multiplier 不能超过 num_loop_steps")
    if "num_recurrent_layers" in model:
        core = integer(model["num_recurrent_layers"], "num_recurrent_layers")
        if "num_hidden_layers" not in model:
            raise ValueError("指定 num_recurrent_layers 时须同时提供 num_hidden_layers")
        if core > integer(model["num_hidden_layers"], "num_hidden_layers"):
            raise ValueError("num_recurrent_layers 不能超过 num_hidden_layers")
    else:
        core = integer(model["num_hidden_layers"], "num_hidden_layers") if "num_hidden_layers" in model else None
    return steps, core, kv_mult


def effective_exec_layers(model: dict) -> int:
    layers = integer(model.get("num_hidden_layers"), "num_hidden_layers")
    steps, core, _ = validate_loop_config(model)
    return layers + (steps - 1) * core


def effective_kv_layers(model: dict) -> int:
    layers = integer(model.get("num_hidden_layers"), "num_hidden_layers")
    _, core, kv_mult = validate_loop_config(model)
    return layers + (kv_mult - 1) * core


def kv_bytes_per_token(model, dtype):
    head = model.get("head_dim", model["hidden_size"] // model["num_heads"])
    width = 1 if dtype.startswith("fp8") else 2
    return 2 * effective_kv_layers(model) * model["num_kv_heads"] * head * width


def decode_terms(token_term, include_max):
    if token_term not in ("num_decode_tokens", "padded_tokens"):
        raise ValueError("未知的 decode token 项")
    return ("base", token_term, "kv_tokens_sum") + (("kv_tokens_max",) if include_max else ())


def validate_moe(params):
    experts = integer(params.get("num_experts"), "num_experts", 2)
    if integer(params.get("top_k"), "top_k") > experts:
        raise ValueError("top_k 不能超过 num_experts")


def moe_features(row, params):
    # 训练与预测都按本步实际调度的 token 数计 B；空步的激活比例为零。
    b = row["num_scheduled_tokens"]
    return {"moe_active_frac": 1.0 - (1.0 - params["top_k"] / params["num_experts"]) ** b}


@dataclass(frozen=True)
class Architecture:
    pure_decode: tuple
    prefill_or_mixed: tuple
    prefill_ridge: int | None
    param_names: tuple = ()
    validate: Callable = lambda params: None
    extra_features: Callable | None = None
    explanations: dict = field(default_factory=lambda: EXPLANATIONS.copy())
    legacy_decode_options: bool = False

    def params(self, model):
        params = {k: model[k] for k in self.param_names if k in model}
        self.validate(params)
        return params


ARCH_REGISTRY = {
    "dense": Architecture(decode_terms("padded_tokens", False), MIXED, 512, legacy_decode_options=True),
    "hybrid": Architecture(("base", "num_active_seqs", "kv_tokens_sum"),
                           ("base", "num_active_seqs", *MIXED[2:]), None, ("hybrid_align_tokens",),
                           lambda p: integer(p.get("hybrid_align_tokens", 1), "hybrid_align_tokens"),
                           explanations=EXPLANATIONS | {"num_active_seqs": ("ms/活动序列", "固定状态及随并发增长的执行开销")}),
    "moe": Architecture(("base", "moe_active_frac", "padded_tokens", "kv_tokens_sum"),
                        (*MIXED, "moe_active_frac"), 512, ("num_experts", "top_k"), validate_moe, moe_features,
                        EXPLANATIONS | {"moe_active_frac": ("ms/激活比例", "本步访问全部路由专家权重时的增量")}),
}


def architecture_for(name):
    if not isinstance(name, str) or name not in ARCH_REGISTRY:
        raise ValueError(f"未知模型架构 {name}")
    return ARCH_REGISTRY[name]

