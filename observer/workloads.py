"""构造阶段 2B 输入。原始阶段 0 / 1 数据集以只读方式使用。"""
import argparse
import bisect
import json
import random
from itertools import islice
from pathlib import Path

from .schema import objects, write_row

ROOT = Path(__file__).resolve().parents[1]
GROUPS = (0, 50, 80, 95)
LOCAL_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"


def reusable_tokens(ids, prior, block_size):
    pos = bisect.bisect_left(prior, ids)
    shared = 0
    for other in prior[max(0, pos - 1):pos + 1]:
        limit = min(len(ids) - 1, len(other))
        shared = max(shared, next((i for i in range(limit) if ids[i] != other[i]), limit))
    prior.insert(pos, ids)
    return shared // block_size * block_size


def check_tokenizer(tokenizer_dir):
    from sweep.workloads import TOKENIZER_SHA, sha256
    if any(sha256(tokenizer_dir / name) != digest for name, digest in TOKENIZER_SHA.items()):
        raise ValueError("Qwen3-32B 分词器与阶段 1 快照不一致")


def prefix_dataset(tokenizer_dir, path):
    from sweep.workloads import chat_encoder
    check_tokenizer(tokenizer_dir)
    _, encode = chat_encoder(tokenizer_dir)
    message = lambda s: [dict(role="user", content=s)]
    single = encode(message("0"))
    digit_id = encode(message("1"))
    leading, = [i for i, (a, b) in enumerate(zip(single, digit_id, strict=True)) if a != b]
    size = 4096 - len(single) + 1
    rng = random.Random(206)
    rows = []
    for pct in GROUPS:
        target = (4096 * pct // 100) // 64 * 64
        head = rng.choices("0123456789", k=max(0, target - leading))
        prior = []
        for i in range(60):
            tail = rng.choices("0123456789", k=size - len(head))
            messages = message("".join(head + tail))
            ids = encode(messages)
            reused = reusable_tokens(ids, prior, 64)
            if len(ids) != 4096 or reused != (target if i else 0):
                raise ValueError("共享块或完整模板输入长度不符")
            rows.append(dict(id=f"prefix-{pct}-{i:03d}", group=str(pct), input_tokens=len(ids),
                             reusable_tokens=reused, request=dict(messages=messages, temperature=0,
                             ignore_eos=True, max_completion_tokens=64, cache_salt=f"stage2-prefix-{pct}",
                             chat_template_kwargs={"enable_thinking": False})))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            write_row(stream, row)


def business_tokens(rows, tokenizer_dir):
    """用 32B 的完整工具模板重新分词，保留原始 HTTP 消息。"""
    from jinja2 import Environment
    from tokenizers import Tokenizer
    check_tokenizer(tokenizer_dir)
    tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    env = Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda obj: json.dumps(obj, ensure_ascii=False)
    template = env.from_string(json.loads((tokenizer_dir / "tokenizer_config.json").read_text())["chat_template"])
    prior = []
    for row in rows:
        messages = json.loads(json.dumps(row["request"]["messages"]))
        for msg in messages:
            for call in msg.get("tool_calls") or []:
                fn = call["function"]
                if isinstance(fn["arguments"], str):
                    fn["arguments"] = json.loads(fn["arguments"])
        text = template.render(messages=messages, tools=row["request"]["tools"],
                               add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False).ids
        yield dict(row, input_tokens=len(ids), reusable_tokens=reusable_tokens(ids, prior, 64))


def prepare(case, run, out, tokenizer_dir=None):
    """每个用例单独调用 benchmark。run 对应本次冷缓存测点，须唯一。"""
    workloads = {"mixed": ("mixed", None), "long": ("long", None), "stress": ("long", 512)}
    if case in workloads:
        source, limit = workloads[case]
        rows = objects(ROOT / f"sweep/datasets/{source}.jsonl")
        shared = False
    elif case == "minecraft":
        source = objects(ROOT / "bench/datasets/minecraft_agent.jsonl")
        rows = islice((r for r in source if r["request"]["model"] == LOCAL_MODEL), 100)
        if tokenizer_dir is None:
            raise ValueError("Minecraft 输入须使用 --tokenizer 指定阶段 1 的 32B 分词器")
        rows = business_tokens(rows, tokenizer_dir)
        limit, shared = 64, True
    else:
        if case not in {str(pct) for pct in GROUPS}:
            raise ValueError(f"未知实验 {case}")
        rows = (r for r in objects(ROOT / "observer/datasets/prefix_bench.jsonl") if r["group"] == case)
        limit, shared = 64, True
    with out.open("x", encoding="utf-8") as stream:
        for row in rows:
            body = dict(row["request"], temperature=0, ignore_eos=True, request_id=row["id"],
                        cache_salt=f"{run}:{case}" if shared else f"{run}:{case}:{row['id']}")
            body.pop("max_tokens", None)
            if limit:
                body["max_completion_tokens"] = limit
            write_row(stream, {**row, "request": body})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("prefix")
    build.add_argument("tokenizer", type=Path)
    build.add_argument("out", type=Path)
    dataset = sub.add_parser("prepare")
    dataset.add_argument("case", choices=["mixed", "long", "stress", "minecraft", *map(str, GROUPS)])
    dataset.add_argument("run")
    dataset.add_argument("out", type=Path)
    dataset.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    if args.action == "prefix":
        prefix_dataset(args.tokenizer, args.out)
    else:
        prepare(args.case, args.run, args.out, args.tokenizer)
