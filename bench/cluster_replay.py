"""按 JSONL 中的 arrival_s 回放集群负载。用 python -m bench.cluster_replay --help 查看参数。"""
import argparse
import asyncio
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import random
import sys
import time

try:
    import aiohttp
except ImportError:
    aiohttp = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.benchmark import request, sample_metrics, summarize
from observer.schema import objects, write_row
from sweep.server import gpu_samples
from sweep.workloads import chat_encoder

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("chat", "agent", "batch")
WORDS = "red blue green gold white black sun sea tree rain pine wind lake star hill snow".split()


def synthetic_prompt(row, template_tokens=0):
    """重建 7B 的 64-token 共享块，为聊天模板留出输入预算。"""
    length = row["input_tokens"]
    if type(length) is not int or length <= 0:
        raise ValueError("input_tokens 应为正整数")
    blocks = row.get("block_hashes", [])
    if not isinstance(blocks, list) or len(blocks) * 64 > length:
        raise ValueError("block_hashes 与输入长度不符")
    words = []
    for block in blocks:
        words.extend(random.Random(block).choices(WORDS, k=64))
    words.extend(random.Random(row["req_id"]).choices(WORDS, k=length - len(words)))
    if template_tokens >= length:
        raise ValueError(f"{row['req_id']} 的输入预算不足以容纳聊天模板")
    return " ".join(words[template_tokens:])


def load_trace(path, standard_openai=False, tokenizer=None):
    items = []
    seen = set()
    encode = chat_encoder(tokenizer)[1] if tokenizer else None
    overhead = len(encode([dict(role="user", content="red")])) - 1 if encode else 0
    for row in objects(path):
        ident, at, cls = row["req_id"], row["arrival_s"], row["req_class"]
        if (not isinstance(ident, str) or not ident or ident in seen or cls not in CLASSES
                or type(at) not in (int, float) or not math.isfinite(at) or at < 0):
            raise ValueError(f"请求 ID、类别或到达时间无效 {ident!r}")
        seen.add(ident)
        limit = row["output_tokens"]
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"{ident} 的 output_tokens 应为正整数")
        messages = row.get("messages")
        if messages is None:
            prompt = row["prompt"] if "prompt" in row else synthetic_prompt(row, overhead)
            if not isinstance(prompt, str) or not prompt:
                raise ValueError(f"{ident} 的 prompt 应为非空文本")
            messages = [dict(role="user", content=prompt)]
            if encode and "prompt" not in row and len(encode(messages)) != row["input_tokens"]:
                raise ValueError(f"{ident} 经模型模板编码后的 token 数与 trace 不符")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{ident} 的 messages 应为非空数组")
        body = dict(messages=messages, temperature=0, max_tokens=limit)
        if not standard_openai:
            body["ignore_eos"] = True
        items.append(dict(id=ident, req_class=cls, arrival_s=at, request=body))
    if not items:
        raise ValueError("trace 为空")
    return sorted(items, key=lambda item: item["arrival_s"])


async def replay(args):
    tokenizer = args.tokenizer
    if tokenizer is None and args.model == "qwen3-32b":
        local = Path(os.environ.get("LLM_LAB_DIR", os.environ.get("VLLM_LAB", "/opt/vllm-lab"))) / "models/Qwen3-32B"
        if (local / "tokenizer_config.json").is_file():
            tokenizer = local
    items = load_trace(args.trace, args.standard_openai, tokenizer)
    if not math.isfinite(args.interval) or args.interval <= 0:
        raise ValueError("--interval 应为正数")
    slos = json.loads(args.spec.read_text())["classes"]
    args.out.mkdir(parents=True, exist_ok=False)
    origin = time.perf_counter()
    def now():
        return time.perf_counter() - origin

    stop = asyncio.Event()
    records = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=600)) as session:
        with ExitStack() as files:
            if not args.no_gpu:
                for gpu in range(4):
                    files.enter_context(gpu_samples(args.out / f"gpu-{gpu}.csv", gpu_ids=[gpu],
                                                    extended=getattr(args, "extended_gpu_fields", False)))
            raw = files.enter_context((args.out / "requests.jsonl").open("w"))
            monitors, ready = [], []
            for i, url in enumerate(args.replicas):
                stream = files.enter_context((args.out / f"replica-{i}.jsonl").open("w"))
                event = asyncio.Event()
                ready.append(event)
                monitors.append(asyncio.create_task(sample_metrics(
                    session, url.rstrip("/"), now, stream, stop, args.interval, ready=event)))

            async def send(item):
                planned = start + item["arrival_s"]
                await asyncio.sleep(max(0, planned - now()))
                row = await request(session, "", args.model, item, now, planned,
                                    headers={"x-request-class": item["req_class"]},
                                    endpoint=args.url, token_ids=not args.standard_openai)
                row.update(req_class=item["req_class"], arrival_s=item["arrival_s"])
                records.append(row)
                write_row(raw, row)

            try:
                await asyncio.gather(*(event.wait() for event in ready))
                start = now()
                await asyncio.gather(*(send(item) for item in items))
                elapsed = now() - start
            finally:
                stop.set()
                metrics = await asyncio.gather(*monitors)
    classes = {}
    for cls in CLASSES:
        rows = [r for r in records if r["req_class"] == cls]
        slo = slos.get(cls, {})
        summary = summarize(rows, elapsed, slo.get("ttft_slo_ms", 1000), slo.get("tpot_slo_ms", 50))
        shed = sum(r.get("http_status") == 429 for r in rows)
        classes[cls] = dict(summary, http_429_shed=shed, other_error=len(rows) - summary["ok"] - shed)
    result = dict(model=args.model, url=args.url, trace=str(args.trace), spec=str(args.spec),
                  token_ids=not args.standard_openai, tokenizer=str(tokenizer) if tokenizer else None,
                  elapsed_s=elapsed, classes=classes,
                  replicas=dict(zip(args.replicas, metrics)), gpu_sampling=not args.no_gpu)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path, help="JSONL 含 req_id、req_class、arrival_s、output_tokens 以及 prompt、messages 或 7B 长度字段")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    p.add_argument("--model", default="qwen3-32b")
    p.add_argument("--tokenizer", type=Path, help="用目标分词器复核合成输入长度。默认探测数据盘 Qwen3-32B")
    p.add_argument("--replicas", nargs="+", default=[f"http://127.0.0.1:{p}" for p in range(8000, 8004)],
                   help="各副本的 HTTP 根地址")
    p.add_argument("--out", type=Path, required=True, help="新的结果目录")
    p.add_argument("--spec", type=Path, default=ROOT / "spec/examples/cluster_mixed_slo.json", help="含每类 SLO 的目标文件")
    p.add_argument("--interval", type=float, default=0.5, help="指标采样间隔（秒）")
    p.add_argument("--no-gpu", action="store_true", help="无卡 Mock 烟测时关闭温频采样")
    p.add_argument("--standard-openai", action="store_true", help="只使用标准流式接口；精确 TBT 留空，TPOT 使用 usage.completion_tokens")
    result = asyncio.run(replay(p.parse_args()))
    print(json.dumps(result["classes"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
