"""按事件时间统计滑动窗口，在进入与退出阈值之间保持当前负载态。"""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from math import isfinite

from bench.benchmark import percentile
from .interfaces import RawRequestRecord, ValueObject


@dataclass(frozen=True)
class WindowStats(ValueObject):
    """到达画像与窗口内已可见的延迟、失败及抛弃观测。"""
    window_start_s: float
    window_end_s: float
    request_count: int
    arrival_rps: float
    input_tokens_p50: float | None
    input_tokens_p95: float | None
    output_tokens_p50: float | None
    long_ratio: float
    prefix_reuse_rate: float | None
    class_shares: dict[str, float]
    observed_ttft_p99_ms: float | None
    observed_tbt_p99_ms: float | None
    error_rate: float
    shed_rate: float
    peak_inflight: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.window_end_s <= self.window_start_s or min(self.request_count, self.arrival_rps) < 0:
            raise ValueError("窗口或到达量无效")
        if self.peak_inflight is not None and self.peak_inflight < 0:
            raise ValueError("在途数不能为负数")
        ratios = [self.long_ratio, self.error_rate, self.shed_rate, *self.class_shares.values()]
        if self.prefix_reuse_rate is not None:
            ratios.append(self.prefix_reuse_rate)
        if any(not 0 <= rate <= 1 for rate in ratios):
            raise ValueError("占比须在 [0,1] 内")
        for value in (self.input_tokens_p50, self.input_tokens_p95, self.output_tokens_p50,
                      self.observed_ttft_p99_ms, self.observed_tbt_p99_ms):
            if value is not None and value < 0:
                raise ValueError("长度或延迟不能为负数")


@dataclass(frozen=True)
class RegimeThresholds(ValueObject):
    """进入用高水位，持有要求仍高于低水位。"""
    enter_overload_rps: float = 8.
    exit_overload_rps: float = 6.
    enter_concurrency: int = 32
    exit_concurrency: int = 24
    enter_shed_rate: float = .15
    exit_shed_rate: float = .05
    batch_share: float = .2
    enter_prefix_reuse: float = .40
    exit_prefix_reuse: float = .25
    agent_share: float = .5
    prefix_min_input: int = 512
    prefix_max_output: int = 128
    enter_long_ratio: float = .6
    exit_long_ratio: float = .4
    enter_long_rps: float = 2.
    exit_long_rps: float = 1.

    def __post_init__(self):
        super().__post_init__()
        for name in ("overload_rps", "concurrency", "shed_rate", "prefix_reuse", "long_ratio", "long_rps"):
            low, high = getattr(self, "exit_" + name), getattr(self, "enter_" + name)
            if not 0 <= low < high or (name in ("shed_rate", "prefix_reuse", "long_ratio") and high > 1):
                raise ValueError(f"{name} 的进入/退出阈值无效")
        if not (0 < self.batch_share <= 1 and 0 < self.agent_share <= 1
                and min(self.prefix_min_input, self.prefix_max_output) > 0):
            raise ValueError("类别或长度阈值无效")


def extract_windows(records: list[RawRequestRecord], *, window_s: float, step_s: float,
                    long_threshold_tokens: int = 2048) -> list[WindowStats]:
    """从首条到达起按 [start,end) 切窗。TBT 使用各请求平均 token 间隔的 P99。"""
    if not all(isfinite(x) and x > 0 for x in (window_s, step_s)) or long_threshold_tokens < 1:
        raise ValueError("窗口、步长和长输入阈值须为正数")
    if not records:
        return []
    arrivals = sorted(records, key=lambda r: r.arrival_s)
    times = [r.arrival_s for r in arrivals]
    firsts, outcomes = [], []
    for row in arrivals:
        shed = row.http_status == 429
        failed = bool(row.error) or (row.http_status is not None and row.http_status >= 400)
        if row.first_token_s is not None and not failed:
            firsts.append((row.first_token_s, 1000 * (row.first_token_s - row.arrival_s)))
        if row.end_s is None and row.http_status is None and not row.error:
            continue
        end = row.end_s if row.end_s is not None else row.arrival_s
        tbt = None
        if not failed and row.end_s is not None and row.first_token_s is not None and (row.output_tokens or 0) > 1:
            tbt = 1000 * (row.end_s - row.first_token_s) / (row.output_tokens - 1)
        outcomes.append((end, failed and not shed, shed, tbt))
    firsts.sort(key=lambda item: item[0])
    outcomes.sort(key=lambda item: item[0])
    first_times = [item[0] for item in firsts]
    end_times = [item[0] for item in outcomes]
    last = max(times[-1], max(first_times, default=0), max(end_times, default=0))
    # 完整生命周期在起点 +1、终点 -1；同刻先完成再进入。
    changes = Counter()
    for row in arrivals:
        if row.end_s is not None and row.end_s > row.arrival_s:
            changes[row.arrival_s] += 1
            changes[row.end_s] -= 1
    change_times = sorted(changes)
    pressure = [0]
    for stamp in change_times:
        pressure.append(pressure[-1] + changes[stamp])
    windows = []
    while (start := times[0] + len(windows) * step_s) <= last:
        end = start + window_s
        rows = arrivals[bisect_left(times, start):bisect_left(times, end)]
        responses = outcomes[bisect_left(end_times, start):bisect_left(end_times, end)]
        ttfts = firsts[bisect_left(first_times, start):bisect_left(first_times, end)]
        inputs = [r.input_tokens for r in rows if r.input_tokens is not None]
        outputs = [r.output_tokens for r in rows if r.output_tokens is not None]
        hashes = [h for r in rows for h in r.block_hashes]
        counts = Counter(r.req_class or "unknown" for r in rows)
        peak = None
        if change_times:
            left = bisect_left(change_times, start)
            right = bisect_left(change_times, end)
            # 恰在左边界完成的请求已退出窗口。
            if left < right and change_times[left] == start:
                left += 1
            peak = max(pressure[left:right + 1])
        windows.append(WindowStats(
            start, end, len(rows), len(rows) / window_s, percentile(inputs, 50),
            percentile(inputs, 95), percentile(outputs, 50),
            sum(n >= long_threshold_tokens for n in inputs) / max(1, len(inputs)),
            1 - len(set(hashes)) / len(hashes) if hashes else None,
            {key: n / len(rows) for key, n in counts.items()},
            percentile([v for _, v in ttfts], 99),
            percentile([v for _, _, _, v in responses if v is not None], 99),
            sum(r[1] for r in responses) / max(1, len(responses)),
            sum(r[2] for r in responses) / max(1, len(responses)), peak))
    return windows


class RegimeDetector:
    """过载优先于可复用前缀，其次是长输入和轻载。"""
    def __init__(self, thresholds: RegimeThresholds = RegimeThresholds()):
        self.thresholds = thresholds

    def classify(self, stats: WindowStats, current_regime: str = "light") -> tuple[str, str]:
        t = self.thresholds

        def above(regime, value, enter, leave):
            return value > leave if regime == current_regime else value >= enter

        mixed = stats.class_shares.get("batch", 0) >= t.batch_share or sum(
            share >= t.batch_share for share in stats.class_shares.values()) >= 2
        if above("mixed_overload", stats.shed_rate, t.enter_shed_rate, t.exit_shed_rate):
            return "mixed_overload", f"429 占比 {stats.shed_rate:.1%}"
        if mixed and stats.peak_inflight is not None and above(
                "mixed_overload", stats.peak_inflight, t.enter_concurrency, t.exit_concurrency):
            return "mixed_overload", f"混合负载峰值在途请求 {stats.peak_inflight}"
        if mixed and above("mixed_overload", stats.arrival_rps, t.enter_overload_rps, t.exit_overload_rps):
            return "mixed_overload", f"混合负载到达率 {stats.arrival_rps:.2f} req/s"
        shape = ((stats.input_tokens_p50 or 0) >= t.prefix_min_input and stats.output_tokens_p50 is not None
                 and stats.output_tokens_p50 <= t.prefix_max_output)
        if (shape or stats.class_shares.get("agent", 0) >= t.agent_share) and above(
                "agent_prefix", stats.prefix_reuse_rate or 0, t.enter_prefix_reuse, t.exit_prefix_reuse):
            return "agent_prefix", f"前缀块复用 {stats.prefix_reuse_rate:.1%}"
        if (above("long_prefill", stats.long_ratio, t.enter_long_ratio, t.exit_long_ratio)
                and above("long_prefill", stats.arrival_rps, t.enter_long_rps, t.exit_long_rps)):
            return "long_prefill", f"长输入 {stats.long_ratio:.1%}，到达率 {stats.arrival_rps:.2f} req/s"
        return "light", "负载低于压力与复用阈值"
