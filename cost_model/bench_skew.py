"""向已预热且挂载 observer 的单引擎运行一个 3.7 测点；从同一服务的 trace 验证稳态。"""
import argparse
import asyncio
import json
import random
from itertools import groupby
from pathlib import Path
from uuid import uuid4

import aiohttp
import numpy as np

from observer.schema import objects, validate_step, write_row
from sweep.workloads import chat_encoder


CASES = {
    "A1-uniform": [1024]*16, "A1-mid": [4096]*2 + [585]*14, "A1-skew": [12544] + [256]*15,
    "A2-uniform": [4096]*8, "A2-mid": [12288]*2 + [1365]*6, "A2-skew": [24576] + [1170]*7,
    "A3-uniform": [4096]*4, "A3-skew": [15616] + [256]*3,
    **{f"B-b{b}": [256]*b for b in (1, 4, 8, 16, 17, 24, 32, 48, 64)},
    **{f"B-single-{n}": [n] for n in (256, 2048, 4096, 8192, 16384, 24576)},
    **{f"B-16x{n}": [n]*16 for n in (256, 1024, 2048, 4096)},
    **{f"C-cold-{n}": [n] for n in (128, 256, 512, 1024, 2048, 4096, 8192)},
    "C-chunks": [8192],
    "H-16x8192": [8192]*16,
}

# 对单个异常长请求做细扫，其余请求平分剩余 token，保证各档总 KV 完全相同。
for series, count, total, peaks in (("A1", 16, 16384, (4096, 6144, 8192, 10240)),
                                     ("A2", 8, 32768, (8192, 12288, 16384, 20480))):
    for peak in peaks:
        size, extra = divmod(total - peak, count - 1)
        CASES[f"{series}-peak{peak}"] = [peak] + [size+1]*extra + [size]*(count-1-extra)


def requests_for(case, run_id, model, encode):
    """固定 seed 决定正文，run_id 仅隔离请求 ID 和缓存。模板 token 计入目标长度。"""
    rng = random.Random(206)
    overhead = len(encode([dict(role="user", content="0")])) - 1
    requests = []
    for i, length in enumerate(CASES[case]):
        digits = "".join(rng.choices("0123456789", k=length-overhead))
        messages = [dict(role="user", content=digits)]
        if len(encode(messages)) != length:
            raise ValueError(f"{case} 第 {i} 条经完整模板分词后长度不符")
        name = f"{case}-{run_id}-r{i}"
        requests.append(dict(model=model, messages=messages, temperature=0, ignore_eos=True,
                             max_completion_tokens=32, request_id=name, cache_salt=name,
                             chat_template_kwargs={"enable_thinking": False}))
    return requests


async def send_batch(url, requests):
    gate = asyncio.Event()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        async def send(request):
            await gate.wait()
            async with session.post(url.rstrip("/") + "/v1/chat/completions", json=request) as reply:
                reply.raise_for_status()
                return await reply.json()

        tasks = [asyncio.create_task(send(r)) for r in requests]
        await asyncio.sleep(0)  # 让所有协程就位，分词与请求构造已在计时窗外完成。
        gate.set()
        return await asyncio.gather(*tasks)


def summarize(case, lengths, rows):
    """lengths 为 request_id → 目标输入长度；全部 B 条请求须属于同一次测量。"""
    ids = set(lengths)
    if sorted(lengths.values()) != sorted(CASES[case]):
        raise ValueError("请求配比与测点不符")
    observed = {name: [] for name in ids}
    selected = []
    for row in rows:
        chunks = row["prefill_chunks"]
        decode = set(row["decode_req_ids"])
        scheduled = decode | {c["req_id"] for c in chunks}
        if not scheduled & ids:
            continue
        if scheduled - ids or row["preempted_reqs"] or row["prefix_cached_tokens_admitted"]:
            raise ValueError("测点掺入其他请求、抢占或前缀命中")
        for c in chunks:
            observed[c["req_id"]].append((c["start"], c["tokens"]))
        selected.append(row)
    for name, chunks in observed.items():
        end = 0
        for start, count in chunks:
            if start != end or count <= 0:
                raise ValueError("prefill 不连续或复用缓存")
            end += count
        if end != lengths[name]:
            raise ValueError(f"{name} 实际 prefill 长度不符")
    prefill = [r for r in selected if r["num_prefill_tokens"]]
    if case.startswith("C-"):
        chunks, = observed.values()
        expected = ([(s, 2048) for s in range(0, 8192, 2048)] if case == "C-chunks"
                    else [(0, CASES[case][0])])
        if chunks != expected:
            raise ValueError(f"{case} 的 prefill 切块与预算不符")
    clean = [r for r in selected if r["num_prefill_tokens"] == 0 and r["num_decode_reqs"] == len(ids)
             and r["num_decode_tokens"] == len(ids) and set(r["decode_req_ids"]) == ids
             and r["finished_reqs_count"] == 0]
    windows = (list(g) for _, g in groupby(enumerate(clean), key=lambda pair: pair[1]["step_id"] - pair[0]))
    window = [r for _, r in max(windows, key=len, default=[])]
    if len(window) < 20:
        raise ValueError(f"连续稳态仅 {len(window)} 步，需要至少 20 步")
    ms = [r["step_duration_ms"] for r in window]
    if not all(np.isfinite(t) and t > 0 for t in ms):
        raise ValueError("稳态步耗时无效")
    return dict(requests=len(ids), steady_steps=len(ms), first_step=window[0]["step_id"],
                last_step=window[-1]["step_id"], median_ms=float(np.median(ms)), p25_ms=float(np.percentile(ms, 25)),
                p75_ms=float(np.percentile(ms, 75)), std_ms=float(np.std(ms)),
                kv_sum_median=float(np.median([r["kv_tokens_sum"] for r in window])),
                kv_max_median=float(np.median([r["kv_tokens_max"] for r in window])),
                prefill_steps=[{k: r[k] for k in ("step_id", "prefill_chunks", "num_decode_reqs", "step_duration_ms")}
                               for r in prefill])


async def run(case, tokenizer, model, url, trace, out):
    _, encode = chat_encoder(tokenizer)
    run_id = uuid4().hex
    requests = requests_for(case, run_id, model, encode)
    lengths = {r["request_id"]: n for r, n in zip(requests, CASES[case], strict=True)}
    folder = out / f"{case}-{run_id}"
    folder.mkdir(parents=True)
    with (folder / "requests.jsonl").open("x") as stream:
        for r in requests:
            write_row(stream, r)
    offset = trace.stat().st_size
    replies = await send_batch(url, requests)
    (folder / "responses.json").write_text(json.dumps(replies, ensure_ascii=False) + "\n")
    # observer 排空时刷新；只取本轮新增的完整 JSON 行，排除之前场次的稳态步。
    with trace.open("rb") as source:
        source.seek(offset)
        data = source.read()
    (folder / "iterations.jsonl").write_bytes(data[:data.rfind(b"\n")+1])
    for r, reply in zip(requests, replies, strict=True):
        usage = reply["usage"]
        if (reply["choices"][0]["finish_reason"] != "length" or usage["completion_tokens"] != 32
                or usage["prompt_tokens"] != lengths[r["request_id"]]):
            raise ValueError("服务端 usage 或结束原因与计划不符")
    rows = (validate_step(r) for r in objects(folder / "iterations.jsonl"))
    result = summarize(case, lengths, rows)
    (folder / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--model", default="qwen3-32b")
    p.add_argument("--url", default="http://127.0.0.1:18002")
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(asyncio.run(run(a.case, a.tokenizer, a.model, a.url, a.trace, a.out)))
