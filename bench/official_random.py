"""为自写客户端重建 vLLM 0.34.0 random 对照的请求和实测发送时刻。"""
import argparse
import asyncio
import json
import random
from pathlib import Path

import numpy as np
from vllm.benchmarks.datasets import get_samples
from vllm.benchmarks.serve import _align_prompts_to_server_tokenizer, add_cli_args
from vllm.tokenizers import get_tokenizer
from vllm.utils.argparse_utils import FlexibleArgumentParser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official", type=Path)
    parser.add_argument("tokenizer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache-salt", help="给本次对照分配独立的前缀缓存")
    args = parser.parse_args()
    result = json.loads(args.official.read_text())
    cli = FlexibleArgumentParser()
    add_cli_args(cli)
    opts = cli.parse_args(["--dataset-name", "random", "--backend", "openai-chat",
                           "--model", result["model_id"], "--tokenizer", args.tokenizer,
                           "--num-prompts", str(result["num_prompts"]), "--seed", str(result["seed"]),
                           "--random-input-len", str(result["random_input_len"]),
                           "--random-output-len", str(result["random_output_len"])])
    random.seed(opts.seed)
    np.random.seed(opts.seed)
    samples = get_samples(opts, get_tokenizer(args.tokenizer))
    samples = asyncio.run(_align_prompts_to_server_tokenizer(
        "http://127.0.0.1:8000", opts.model, samples))
    starts = result["start_times"]
    if result["completed"] != len(samples) or len(starts) != len(samples):
        raise ValueError("官方对照须全数成功，且保存 --save-detailed 的逐请求记录")
    with args.output.open("x") as output:
        for i, (s, t) in enumerate(zip(samples, starts, strict=True)):
            messages = [{"role": "user", "content": [{"type": "text", "text": s.prompt}]}]
            body = dict(messages=messages, temperature=0, max_completion_tokens=s.expected_output_len,
                        ignore_eos=True)
            if args.cache_salt:
                body["cache_salt"] = args.cache_salt
            output.write(json.dumps(dict(id=f"official-{i}", request=body, arrival_s=t-starts[0]))+"\n")


if __name__ == "__main__":
    main()
