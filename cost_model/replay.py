"""生成并回放阶段 3 的独立泊松负载，逐请求核对客户端 usage 与 observer 的 token 计数。"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from observer.schema import iterations, objects, write_row
from sweep.workloads import chat_encoder


def dataset(kind, tokenizer, path):
    sizes = [(128, 32)]*60 + [(1536, 96)]*36 + [(6144, 64)]*24 if kind == "trimodal" else (
            [(256, 64)]*80 + [(4096, 128)]*20)
    rng = random.Random(309 if kind == "trimodal" else 311)
    arrival_rng = random.Random(310 if kind == "trimodal" else 312)
    rng.shuffle(sizes)
    _, encode = chat_encoder(tokenizer)
    overhead = len(encode([dict(role="user", content="1")]))-1
    arrival = 0.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        for i, (n, completion) in enumerate(sizes):
            arrival += arrival_rng.expovariate(2.5 if kind == "trimodal" else 6)
            messages = [dict(role="user", content="".join(rng.choices("0123456789", k=n-overhead)))]
            if len(encode(messages)) != n:
                raise ValueError(f"模板分词长度不符 {i}")
            name = f"stage3-{kind}-{i:03}"
            write_row(f, dict(id=name, input_tokens=n, arrival_s=arrival,
                              request=dict(request_id=name, cache_salt=name, messages=messages,
                              max_completion_tokens=completion, temperature=0, ignore_eos=True,
                              chat_template_kwargs={"enable_thinking": False})))


def run(source, model, trace, out):
    out.mkdir(parents=True)
    run_id = uuid4().hex
    expected = {}
    with (out/"inputs.jsonl").open("x") as f:
        for r in objects(source):
            name = r["id"]+"-"+run_id
            body = dict(r["request"], request_id=name, cache_salt=name)
            expected[name] = r["input_tokens"], body["max_completion_tokens"]
            write_row(f, dict(r, id=name, request=body))
    offset = trace.stat().st_size
    subprocess.run([sys.executable, "bench/benchmark.py", "--out", str(out/"client"),
        "--dataset", str(out/"inputs.jsonl"), "--base-url", "http://127.0.0.1:18002",
        "--rates", "recorded", "--model", model, "--count", str(len(expected)),
        "--warmup", "0", "--timeout", "600", "--no-plot"], check=True)
    with trace.open("rb") as f:
        f.seek(offset)
        (out/"iterations.jsonl").write_bytes(f.read())
    verify(out)


def verify(out):
    expected = {r["id"]: (r["input_tokens"], r["request"]["max_completion_tokens"])
                for r in objects(out/"inputs.jsonl")}
    rows = list(iterations(out/"iterations.jsonl"))
    actual = {r["id"]: (r["input_tokens"], r["output_tokens"]) for r in objects(out/"client/rate_recorded.jsonl")
              if not r["error"] and r["finish_reason"]=="length"}
    if actual != expected or {a["req_id"] for r in rows for a in r["admissions"]} != set(expected):
        raise ValueError("客户端 usage、请求集合或观察窗口不符")
    covered = dict.fromkeys(expected, 0)
    repeated = 0
    for row in rows:
        for c in row["prefill_chunks"]:
            key, start, size = c["req_id"], c["start"], c["tokens"]
            if start > covered[key] or start + size > expected[key][0]:
                raise ValueError("prefill 区间缺失或越过输入末尾")
            repeated += min(size, covered[key] - start)
            covered[key] = max(covered[key], start + size)
    if (any(covered[k] != n for k,(n,_) in expected.items()) or any(r["prefix_cached_tokens_admitted"] for r in rows)
            or repeated > sum(r["recomputed_tokens"] for r in rows)):
        raise ValueError("prompt 实际覆盖、缓存或抢占重算量与输入不符")
    print(f"{len(actual)} 条请求、{len(rows)} 个迭代，长度与缓存隔离通过")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="action", required=True)
    p = sp.add_parser("generate")
    p.add_argument("kind", choices=("mixed", "trimodal"))
    p.add_argument("tokenizer", type=Path)
    p.add_argument("path", type=Path)
    p = sp.add_parser("run")
    p.add_argument("source", type=Path)
    p.add_argument("model")
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.action == "generate":
        dataset(a.kind, a.tokenizer, a.path)
    else:
        run(a.source, a.model, a.trace, a.out)
