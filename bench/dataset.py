"""从轨迹的实际线包生成数据集。用同一 Qwen 分词器描述不同来源的负载。"""
import argparse
import bisect
import hashlib
import json
import re
from collections import Counter
from itertools import islice
from pathlib import Path

from transformers import AutoTokenizer

SIMULATED_MODELS = {"random-legal-206", "synthetic-script-v1"}


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def distribution(values):
    import numpy as np
    return dict(zip(("p50", "p99"), np.percentile(values, [50, 99]).tolist())) if values else {}


def read_usage(directory):
    """日志的局名 + 步号能与轨迹对应时，保留后端的原始 usage。"""
    log = directory.parent.with_suffix(".log")
    if not log.exists():
        return {}
    episode = pending = None
    counts = {}
    for line in log.read_text().splitlines():
        if re.fullmatch(r"(?:train|validation|test)-[\w-]+-\d+", line):
            episode, pending = line, None
        usage = re.fullmatch(r"usage: (\d+) input, (\d+) output", line)
        step = re.match(r"step (\d+) ·", line)
        if usage:
            pending = [int(i) for i in usage.groups()]
        if step:
            if episode == directory.name and pending:
                counts[int(step[1])] = pending
            pending = None
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    ap.add_argument("tokenizer")
    ap.add_argument("output", type=Path)
    ap.add_argument("--stats", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, help="按已有统计文件的源文件和行数重建")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    files = (json.loads(args.snapshot.read_text())["files"] if args.snapshot else
             {str(p.relative_to(args.runs)): None for p in sorted(args.runs.rglob("model_inputs.jsonl"))
              if not any(s.startswith(".") for s in p.relative_to(args.runs).parts)})
    counts, records, seen_inputs, prefixes, source_counts = {}, {}, [], [], Counter()
    skip = Counter()
    for name, limit in files.items():
        path = args.runs / name
        usage = read_usage(path.parent)
        count = 0
        with path.open() as fp, (path.parent / "steps.jsonl").open() as sp:
            for a, b in islice(zip(fp, sp, strict=True), limit):
                row, step = json.loads(a), json.loads(b)
                count += 1
                raw = row["request"]
                req = json.loads(raw)
                if not req.get("model") or req["model"] in SIMULATED_MODELS:
                    skip[req.get("model", "非推理操作")] += 1
                    continue
                digest = hashlib.sha256(raw.encode()).hexdigest()
                if digest != step["model_input_sha256"] or row["step"] != step["step"]:
                    raise ValueError(f"{name} 第 {count} 行与配对轨迹不符")
                source_counts[req["model"]] += 1
                src = [name, row["step"]]
                if digest in records:
                    records[digest]["sources"].append(src)
                    if records[digest]["source_usage"] is None:
                        records[digest]["source_usage"] = usage.get(row["step"])
                    continue
                # 历史消息中的工具参数按 OpenAI 协议是字符串，Jinja 模板消费对象。
                messages = json.loads(json.dumps(req["messages"]))
                for message in messages:
                    for call in message.get("tool_calls") or []:
                        fn = call["function"]
                        if isinstance(fn["arguments"], str):
                            fn["arguments"] = json.loads(fn["arguments"])
                opts = dict(tools=req["tools"], tokenize=False, enable_thinking=False)
                prompt = tok.apply_chat_template(messages, add_generation_prompt=True, **opts)
                ids = tok.encode(prompt, add_special_tokens=False)
                pos = bisect.bisect_left(seen_inputs, ids)
                prefix = max((common(ids, other) for other in seen_inputs[max(0, pos-1):pos+1]), default=0)
                seen_inputs.insert(pos, ids)
                prefixes.append(prefix)
                answer = dict(step["model_output"])
                answer["content"] = answer.get("content") or ""
                if answer.get("reasoning"):
                    answer["reasoning_content"] = answer["reasoning"]
                # 同一模板重序列化可见回复。无效工具参数保留原始文本并另标口径。
                basis = "template"
                try:
                    for call in answer.get("tool_calls") or []:
                        fn = call["function"]
                        if isinstance(fn["arguments"], str):
                            fn["arguments"] = json.loads(fn["arguments"])
                    full = tok.apply_chat_template(messages + [answer], **opts)
                    marker = "<|im_start|>assistant\n"
                    if marker not in full:
                        raise ValueError("模板没有 assistant 标记")
                    suffix = full.rsplit(marker, 1)[1]
                    suffix = suffix.removeprefix("<think>\n\n</think>\n\n").removesuffix("\n")
                except (ValueError, TypeError, KeyError):
                    suffix = json.dumps(step["model_output"], ensure_ascii=False, separators=(",", ":"))
                    basis = "visible_message_json"
                records[digest] = dict(id=digest, request=req, sources=[src], input_tokens=len(ids),
                                       historical_output_retokenized=len(tok.encode(suffix, add_special_tokens=False)),
                                       output_basis=basis, source_usage=usage.get(row["step"]), prefix_tokens=prefix)
        if limit is not None and limit != count:
            raise ValueError(f"快照行数不符 {name}")
        counts[name] = count
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for row in records.values():
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    rows = list(records.values())
    exact = [r["source_usage"][1] for r in rows if r["source_usage"]]
    stats = dict(files=counts, source_counts=source_counts, excluded=skip, unique=len(rows),
                 input_tokens=distribution([r["input_tokens"] for r in rows]),
                 output_retokenized=distribution([r["historical_output_retokenized"] for r in rows]),
                 native_usage_count=len(exact), native_output_tokens=distribution(exact),
                 output_basis=Counter(r["output_basis"] for r in rows),
                 prior_prefix_fraction=sum(prefixes)/sum(r["input_tokens"] for r in rows),
                 dataset_sha256=hashlib.file_digest(args.output.open("rb"), "sha256").hexdigest())
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k:v for k,v in stats.items() if k != "files"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
