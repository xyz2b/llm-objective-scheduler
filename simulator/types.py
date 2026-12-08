"""离线回放接口。秒为虚拟时钟单位，成本预测和 SLO 使用毫秒。"""
from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol

from cost_model.registry import ARCH_REGISTRY
from cost_model.features import BatchSpec, CAPTURE_SIZES


class CapacityError(ValueError):
    """当前引擎档位无法容纳或推进一条合法请求。"""


class StepPredictor(Protocol):
    def predict_step(self, batch_spec: BatchSpec) -> float: ...


@dataclass(frozen=True, slots=True)
class RequestSpec:
    req_id: str
    arrival_s: float
    input_tokens: int
    output_tokens: int
    block_hashes: tuple = ()  # 含父块和盐的链式哈希，后续未提供的块按请求隔离。
    prefix_tokens: int = 0  # 简单合成输入共用同一前缀
    tenant_id: str = "default"
    slo_ttft_ms: float | None = None
    slo_e2e_ms: float | None = None
    req_class: str = ""
    priority: int = 0

    def __post_init__(self):
        if type(self.priority) is not int:
            raise ValueError("priority 必须为整数")
        if (not self.req_id or not isfinite(self.arrival_s) or self.arrival_s < 0
                or any(type(n) is not int or n < 1 for n in (self.input_tokens, self.output_tokens))
                or type(self.prefix_tokens) is not int or not 0 <= self.prefix_tokens <= self.input_tokens):
            raise ValueError("请求 ID、到达时间或 token 长度无效")
        for slo in (self.slo_ttft_ms, self.slo_e2e_ms):
            if slo is not None and (not isfinite(slo) or slo <= 0):
                raise ValueError("SLO 必须是有限正数")


@dataclass(frozen=True, slots=True)
class EngineConfig:
    max_num_batched_tokens: int
    max_num_seqs: int
    kv_blocks: int
    block_size: int = 64
    enable_prefix_caching: bool = False
    decode_capture_limit: int = 512
    prefill_capture_limit: int = 512
    policy: str = "fcfs"
    policy_params: dict = field(default_factory=dict)
    architecture: str = "dense"
    hybrid_align_tokens: int = 576
    measurement_duration_s: float = 0.0
    async_scheduling: bool = False

    def __post_init__(self):
        if (any(type(n) is not int or n < 1 for n in (self.max_num_batched_tokens,
                self.max_num_seqs, self.block_size, self.hybrid_align_tokens, self.kv_blocks))
                or self.kv_blocks < 2 or self.architecture not in ARCH_REGISTRY
                or not isfinite(self.measurement_duration_s) or self.measurement_duration_s < 0
                or any(n not in (0, *CAPTURE_SIZES) for n in (
                    self.decode_capture_limit, self.prefill_capture_limit))):
            raise ValueError("引擎容量、计时窗口、架构或捕获上限无效")


@dataclass(slots=True, eq=False)
class Request:
    spec: RequestSpec
    computed: int = 0
    output_in_flight: bool = False
    lost_until: int = 0
    token_s: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    state_pages: dict = field(default_factory=dict)
    in_flight_tokens: int = 0
    first_admit_s: float | None = None

    preloaded_tokens: int = 0  # Decoder 远端可恢复的 prompt KV，不计入本地 APC 命中。

    @property
    def target(self):
        return self.spec.input_tokens + len(self.token_s) + self.output_in_flight


@dataclass(frozen=True, slots=True)
class StepRecord:
    step_id: int
    start_s: float
    duration_ms: float
    end_s: float
    num_decode_reqs: int
    num_prefill_reqs: int
    num_decode_tokens: int
    num_prefill_tokens: int
    kv_tokens_sum: int
    kv_tokens_max: int
    kv_blocks_used: int
    kv_usage_perc: float
    preempted_reqs: tuple
    recomputed_tokens: int
    prefix_cached_tokens_admitted: int
    graph_mode: str


@dataclass
class SimulationResult:
    records: list
    steps: list[StepRecord]
    summary: dict
    first_admit_s: dict
