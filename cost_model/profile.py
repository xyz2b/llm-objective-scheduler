"""模型、设备和实测容量的可移植档案。相对路径以项目根目录为准。"""
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from spec.parser import fields, number, string
from sweep.results import digest
from .features import CAPTURE_SIZES
from .model import CostModel
from .registry import LOOP_DIMENSIONS, architecture_for, integer, validate_loop_config
from .parallel import interconnect_config, validate_parallel

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "cost_model/profiles"
REGISTERED = {"qwen3-32b": PROFILES / "env_qwen3_32b_rtx_pro_6000.json",
              "qwen3.5-4b": PROFILES / "env_qwen35_4b_rtx_pro_6000.json"}
DEFAULT_PROFILE = REGISTERED["qwen3-32b"]
BASE_KEYS = ("max_num_batched_tokens", "max_num_seqs", "kv_cache_dtype")
GATE_DEFAULTS = dict(max_temp_c=85, min_sm_mhz=2100, max_low_clock_samples=3)
THERMAL_DEFAULTS = dict(cool_below_c=60, **GATE_DEFAULTS)


def portable(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def metadata(data, *, require_clock=True):
    fields(data, "档案元信息", ("version", "profile_id", "model", "gpu", "baseline"))
    if integer(data["version"], "version") != 1:
        raise ValueError("不支持的环境档案版本")
    string(data["profile_id"], "profile_id")
    m, g, b = (data[k] for k in ("model", "gpu", "baseline"))
    arch = architecture_for(m.get("architecture") if isinstance(m, dict) else None)
    dimensions = ("num_heads", "num_kv_heads", "hidden_size", "num_hidden_layers", "head_dim", *LOOP_DIMENSIONS)
    fields(m, "model", ("served_name", "weights_path", "architecture", "max_model_len"),
           ("tool_call_parser", "reasoning_parser", "default_chat_template_kwargs", "extra_serve_args", *dimensions, *arch.param_names))
    for k in ("served_name", "weights_path", "tool_call_parser", "reasoning_parser"):
        if k in m:
            string(m[k], k)
    integer(m["max_model_len"], "max_model_len")
    arch.params(m)
    for k in dimensions:
        if k in m:
            integer(m[k], k)
    validate_loop_config(m)
    if not isinstance(m.get("default_chat_template_kwargs", {}), dict):
        raise ValueError("default_chat_template_kwargs 须为对象")
    extra = m.get("extra_serve_args", {})
    reserved = {*BASE_KEYS, "tensor_parallel_size", "enable_expert_parallel", "no_enable_expert_parallel", "data_parallel_size",
                "pipeline_parallel_size", "host", "port", "model", "served_model_name", "max_model_len", "scheduler_cls",
                "scheduling_policy", "scheduler_config", "policy", "tool_call_parser", "reasoning_parser", "default_chat_template_kwargs",
                "enable_auto_tool_choice", "enable_prefix_caching", "enable_chunked_prefill", "async_scheduling",
                "no_enable_prefix_caching", "no_enable_chunked_prefill", "no_async_scheduling", "config"}
    if not isinstance(extra, dict) or any(not re.fullmatch(r"[a-z][a-z0-9_]*", k) or k in reserved
            or v is None or isinstance(v, str) and v.startswith("-") for k, v in extra.items()):
        raise ValueError("extra_serve_args 含无效参数或覆盖受控参数")
    json.dumps(m, allow_nan=False)
    fields(g, "gpu", ("name_match",), ("count", "cool_below_c", *GATE_DEFAULTS, "nominal_sm_mhz", "max_power_cap_low_ratio", "interconnect", "usable_vram_gib", "weight_gib"))
    g = {"count": 1, **{k: v for k, v in THERMAL_DEFAULTS.items() if k != "min_sm_mhz"}} | g
    string(g["name_match"], "name_match")
    integer(g["count"], "gpu.count")
    if require_clock or "min_sm_mhz" in g:
        if not number(g.get("min_sm_mhz"), "min_sm_mhz"):
            raise ValueError("min_sm_mhz 必须大于零")
    if "nominal_sm_mhz" in g and not number(g["nominal_sm_mhz"], "nominal_sm_mhz"):
        raise ValueError("nominal_sm_mhz 必须大于零")
    if "max_power_cap_low_ratio" in g and number(g["max_power_cap_low_ratio"], "max_power_cap_low_ratio") > 1:
        raise ValueError("低频占比须在 [0,1] 内")
    integer(g["max_low_clock_samples"], "max_low_clock_samples", 0)
    if not 0 < number(g["cool_below_c"], "cool_below_c") < number(g["max_temp_c"], "max_temp_c"):
        raise ValueError("须满足 0 < cool_below_c < max_temp_c")
    if "interconnect" in g:
        interconnect_config(g["interconnect"])
    for k in ("usable_vram_gib", "weight_gib"):
        if k in g and not number(g[k], k):
            raise ValueError(f"{k} 必须大于零")
    if "usable_vram_gib" in g and g.get("weight_gib", 0) >= g["usable_vram_gib"]:
        raise ValueError("单卡 KV 显存必须大于零")
    fields(b, "baseline", BASE_KEYS, ("policy", "tensor_parallel_size", "enable_expert_parallel"))
    validate_parallel(m, g["count"], b.get("tensor_parallel_size", 1), ep=b.get("enable_expert_parallel", False))
    budget = integer(b["max_num_batched_tokens"], "baseline budget")
    if not integer(b["max_num_seqs"], "baseline seqs") <= budget <= m["max_model_len"]:
        raise ValueError("基线须满足 seqs ≤ budget ≤ max_model_len")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", string(b["kv_cache_dtype"], "kv_cache_dtype")):
        raise ValueError("无效的基线 KV 类型")
    b = {"policy": "fcfs"} | b
    if b["policy"] != "fcfs":
        raise ValueError("原版服务基线需要 fcfs")
    return data | dict(gpu=g, baseline=b)


@dataclass
class EnvironmentProfile:
    version: int
    profile_id: str
    model: dict
    gpu: dict
    baseline: dict
    cost_model: dict
    hardware_table: dict
    source: Path | None = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self):
        meta = metadata({k: getattr(self, k) for k in ("version", "profile_id", "model", "gpu", "baseline")})
        self.gpu, self.baseline = meta["gpu"], meta["baseline"]
        fields(self.cost_model, "cost_model", ("path",), ("sha256",))
        string(self.cost_model["path"], "cost_model.path")
        sha = digest(self.cost_path)
        if self.cost_model.get("sha256", sha) != sha:
            raise ValueError("成本模型 SHA-256 不符")
        try:
            cost = CostModel.load(self.cost_path)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("成本模型 JSON 格式无效") from exc
        if (cost.architecture != self.model["architecture"]
                or any(self.model.get(k) != v for k, v in cost.arch_params.items())):
            raise ValueError("成本模型架构与环境不符")
        if cost.parallel is not None and any(cost.parallel.get(k, default) != self.baseline.get(k, default)
                                             for k, default in (("tensor_parallel_size", 1), ("enable_expert_parallel", False))):
            raise ValueError("成本模型并行档与环境不符")
        self.cost_model = dict(path=portable(self.cost_path), sha256=sha)
        if not isinstance(self.hardware_table, dict) or not self.hardware_table:
            raise ValueError("硬件表不能为空")
        for key, h in self.hardware_table.items():
            if not re.fullmatch(r"[1-9]\d*/[1-9]\d*", key):
                raise ValueError(f"无效硬件档位 {key}")
            budget, seqs = map(int, key.split("/"))
            if seqs > budget or budget > self.model["max_model_len"]:
                raise ValueError(f"无效硬件档位 {key}")
            fields(h, key, ("kv_blocks", "block_size", "decode_capture_limit", "prefill_capture_limit", "attention_backend"),
                   ("engine_id",))
            integer(h["kv_blocks"], "kv_blocks", 2)
            integer(h["block_size"], "block_size")
            for k in ("decode_capture_limit", "prefill_capture_limit"):
                if integer(h[k], k, 0) not in (0, *CAPTURE_SIZES):
                    raise ValueError(f"{key} 的 {k} 捕获档无效")
            string(h["attention_backend"], "attention_backend")
            if "engine_id" in h:
                string(h["engine_id"], "engine_id")
        b = self.baseline
        if f"{b['max_num_batched_tokens']}/{b['max_num_seqs']}" not in self.hardware_table:
            raise ValueError("硬件表缺少实测 baseline 档")

    @classmethod
    def from_document(cls, data):
        fields(data, "环境档案", ("version", "profile_id", "model", "gpu", "baseline", "cost_model", "hardware_table"))
        return cls(**data)

    @property
    def cost_path(self):
        return ROOT / self.cost_model["path"]

    def document(self):
        data = asdict(self)
        del data["source"]
        return data

    def summary(self):
        data = self.document()
        if self.source is not None:
            table = json.dumps(data.pop("hardware_table"), sort_keys=True, separators=(",", ":"))
            data.update(path=portable(self.source), hardware_sha256=hashlib.sha256(table.encode()).hexdigest())
        return data


def load_profile(path):
    path = Path(path).resolve()
    profile = EnvironmentProfile.from_document(json.loads(path.read_text()))
    profile.source = path
    return profile


def save_profile(profile, path):
    path = Path(path)
    data = profile.document()
    EnvironmentProfile(**data)
    if path.resolve() == profile.cost_path.resolve():
        raise ValueError("环境档案与成本文件路径不能相同")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "profile.json"
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        staged.replace(path)
    profile.source = path.resolve()


def resolve_profile(model, profile=None):
    if profile is None:
        if model not in REGISTERED:
            raise ValueError(f"{model} 缺少已注册的硬件标定，请指定 --profile")
        profile = REGISTERED[model]
    if not isinstance(profile, EnvironmentProfile):
        profile = load_profile(profile)
    if profile.model["served_name"] != model:
        raise ValueError(f"环境档案的 served_name 与目标 {model} 不符")
    return profile
