"""从 observer 行和模拟器 BatchSpec 提取同一套特征。KV 长度含本步新增 token。"""
from bisect import bisect_left
from dataclasses import dataclass, fields
from typing import Sequence

import numpy as np

from observer.schema import natural
from .registry import architecture_for

CAPTURE_SIZES = (1, 2, 4, *range(8, 256, 8), *range(256, 513, 16))


@dataclass
class BatchSpec:
    num_decode_reqs: int
    num_decode_tokens: int
    num_prefill_reqs: int
    num_prefill_tokens: int
    kv_tokens_sum: int
    kv_tokens_max: int
    prefill_chunks: Sequence[dict] | None = None
    kv_lengths: Sequence[int] | None = None
    decode_capture_limit: int = 512
    prefill_capture_limit: int = 512


def features(batch, *, prefill_ridge=None, architecture="dense", arch_params=None):
    row = {f.name: getattr(batch, f.name) for f in fields(batch)} if isinstance(batch, BatchSpec) else batch
    d, p, dt, pt, total, longest = (row[k] for k in (
        "num_decode_reqs", "num_prefill_reqs", "num_decode_tokens", "num_prefill_tokens",
        "kv_tokens_sum", "kv_tokens_max"))
    if not all(map(natural, (d, p, dt, pt, total, longest))):
        raise ValueError("请求数、token 数和 KV 长度必须为非负整数")
    n, tokens = d + p, dt + pt
    if (n != row.get("num_scheduled_reqs", n) or tokens != row.get("num_scheduled_tokens", tokens)
            or d > dt or p > pt or bool(p) != bool(pt) or bool(n) != bool(tokens)
            or not tokens <= total <= n * longest or longest > total):
        raise ValueError("batch 的请求数、token 数或 KV 长度不守恒")

    lengths = row.get("kv_lengths")
    p95 = None
    if lengths is not None:
        if (len(lengths) != n or not all(map(natural, lengths)) or sum(lengths) != total
                or max(lengths, default=0) != longest):
            raise ValueError("逐请求 KV 长度与汇总值不符")
        p95 = float(np.percentile(lengths, 95)) if n else None

    chunks = row.get("prefill_chunks")
    area = 0
    if chunks is not None:
        if (len(chunks) != p or any(not natural(c["start"]) or not natural(c["tokens"])
                or not 0 < c["tokens"] <= longest - c["start"] for c in chunks)
                or sum(c["tokens"] for c in chunks) != pt):
            raise ValueError("prefill_chunks 与 batch 不符")
        area = sum(c["tokens"] * c["start"] + c["tokens"] * (c["tokens"] + 1) // 2 for c in chunks)
    elif p:
        # shortcut: 旧 trace 只知聚合量，按均分 chunk 和平均步前历史估算，有明细时走精确式。
        size = pt / p
        area = pt * ((total - tokens) / n + (size + 1) / 2)

    decode_limit = row.get("decode_capture_limit", 512)
    prefill_limit = row.get("prefill_capture_limit", 512)
    if any(v not in (0, *CAPTURE_SIZES) for v in (decode_limit, prefill_limit)):
        raise ValueError("捕获上限须为默认档位之一，关闭取 0")
    full = bool(tokens) and not pt and tokens <= decode_limit
    piecewise = not full and 0 < tokens <= prefill_limit
    padded = CAPTURE_SIZES[bisect_left(CAPTURE_SIZES, tokens)] if full or piecewise else tokens
    hinge = {}
    if prefill_ridge is not None:
        if not natural(prefill_ridge) or not prefill_ridge:
            raise ValueError("Prefill 拐点须为正整数")
        hinge["prefill_above_ridge"] = max(0, pt - prefill_ridge)
    result = dict(**hinge, num_decode_reqs=d, num_decode_tokens=dt, num_prefill_reqs=p, num_prefill_tokens=pt,
                num_scheduled_tokens=tokens, num_scheduled_reqs=n, num_active_seqs=n,
                kv_tokens_sum=total, kv_tokens_max=longest, kv_tokens_p95=p95,
                kv_skew_ratio=longest / max(1, total / n) if n else 0,
                prefill_attn_area=area, area_estimated=bool(pt and chunks is None),
                path="pure_decode" if full else "prefill_or_mixed", padded_tokens=padded,
                graph_mode="FULL" if full else "PIECEWISE" if piecewise else "Eager",
                piecewise=int(piecewise), eager=int(not full and not piecewise and tokens > 0), base=1)
    arch = architecture_for(architecture)
    if arch.extra_features is not None:
        result.update(arch.extra_features(result, arch.params(arch_params or {})))
    return result
