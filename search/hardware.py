"""从环境档案读取实测容量与图捕获档。"""
from math import log2

from cost_model.features import CAPTURE_SIZES
from cost_model.profile import DEFAULT_PROFILE, load_profile


def hardware_table(profile=None):
    if profile is None:
        profile = load_profile(DEFAULT_PROFILE)
    return {tuple(map(int, k.split("/"))): h for k, h in profile.hardware_table.items()}


def estimate(table, budget, seqs):
    if table and isinstance(next(iter(table)), str):
        table = {tuple(map(int, k.split("/"))): h for k, h in table.items()}
    if budget < seqs:
        raise ValueError("vLLM 要求 token 预算至少等于序列上限")
    # 未实测的交叉档，借用两个轴均不小于它的最近实测档的容量。
    covering = [(b, s) for b, s in table if b >= budget and s >= seqs]
    if not covering:
        raise ValueError(f"{budget}/{seqs} 超出硬件映射表覆盖范围")
    source = min(covering, key=lambda p: (log2(p[0]/budget) + log2(p[1]/seqs),
                                          table[p]["kv_blocks"], p))
    h = table[source]
    def capture(limit):
        return max((n for n in CAPTURE_SIZES if n <= limit), default=0)
    return h | dict(decode_capture_limit=capture(min(h["decode_capture_limit"], seqs)),
                    prefill_capture_limit=capture(min(h["prefill_capture_limit"], 2*seqs, budget)),
                    exact=source == (budget, seqs), source_config=list(source))
