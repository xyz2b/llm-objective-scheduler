"""使用阶段 0 已校验的 Qwen3-32B 分词器和模板生成合成负载。"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
TOKENIZER_SHA = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
LENGTHS = {"short": (256, 64), "long": (4096, 128)}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout(name, count, rng):
    if count < 400 or count % 5:
        raise ValueError("每份至少 400 条且条数为 5 的倍数")
    if name in LENGTHS:
        return [name] * count
    if name != "mixed":
        raise ValueError("未知负载 " + name)
    kinds = []
    for _ in range(count // 5):
        block = ["short"] * 4 + ["long"]
        rng.shuffle(block)
        kinds.extend(block)
    return kinds


def chat_encoder(tokenizer_dir):
    from jinja2 import Environment
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    external = tokenizer_dir / "chat_template.jinja"
    template_text = (external.read_text() if external.exists() else
                     json.loads((tokenizer_dir / "tokenizer_config.json").read_text())["chat_template"])
    template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(template_text)
    def encode(messages):
        rendered = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
        return tokenizer.encode(rendered, add_special_tokens=False).ids
    return tokenizer, encode


def generate(tokenizer_dir, out, count=400, seed=206):
    for name, digest in TOKENIZER_SHA.items():
        if sha256(tokenizer_dir / name) != digest:
            raise ValueError(f"{name} 与阶段 0 分词器哈希不符")
    tokenizer, encode = chat_encoder(tokenizer_dir)
    # 数字独立成 token，首个英文词元在整个实验数据中无放回选取。
    vocab = sorted(w for w in tokenizer.get_vocab() if re.fullmatch(r"[A-Za-z]{3,}", w)
                   and tokenizer.encode(w, add_special_tokens=False).tokens == [w])
    rng = random.Random(seed)
    words = iter(rng.sample(vocab, 3 * count))
    stats = {"seed": seed, "model": "Qwen3-32B", "tokenizer_sha256": TOKENIZER_SHA, "datasets": {}}
    out.mkdir(exist_ok=True, parents=True)
    prefixes = set()
    for name in ("short", "long", "mixed"):
        lengths, outputs, kinds = [], [], layout(name, count, rng)
        path = out / (name + ".jsonl")
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for i, kind in enumerate(kinds):
                target, output = LENGTHS[kind]
                messages = [{"role": "user", "content": next(words)}]
                messages[0]["content"] += "".join(rng.choices("0123456789", k=target - len(encode(messages))))
                ids = encode(messages)
                prefix = tuple(ids[:8])
                if abs(len(ids) - target) > 5 or prefix in prefixes:
                    raise ValueError(f"{name}/{i} 输入长度或前缀校验失败")
                prefixes.add(prefix)
                row = dict(id=f"{name}-{i:05d}", kind=kind, input_tokens=len(ids),
                           request=dict(messages=messages, temperature=0, ignore_eos=True,
                                        max_completion_tokens=output, chat_template_kwargs={"enable_thinking": False}))
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
                lengths.append(len(ids))
                outputs.append(output)
        tmp.replace(path)
        stats["datasets"][name] = dict(count=count, groups=dict(Counter(kinds)), sha256=sha256(path))
        for label, values in (("input_tokens", lengths), ("requested_output_tokens", outputs)):
            stats["datasets"][name][label] = dict(p50=median(values), p99=quantiles(values, n=100, method="inclusive")[98],
                                                 min=min(values), max=max(values))
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "datasets")
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--seed", type=int, default=206)
    args = parser.parse_args()
    print(json.dumps(generate(args.tokenizer, args.out, args.count, args.seed), indent=2))

