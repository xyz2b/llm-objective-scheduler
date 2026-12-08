"""重建两条离线输入。哈希包含上一块，追加轮次保留会话历史。"""
import hashlib
import json
import random
from pathlib import Path

SEED = 7061
ROOT = Path(__file__).parent


def hashes(session, count):
    parent = f"session-{session}"
    chain = []
    for i in range(count):
        parent = hashlib.sha256(f"{parent}/{i}".encode()).hexdigest()[:16]
        chain.append(parent)
    return chain


def agent_trace():
    rng = random.Random(SEED)
    sizes = [rng.randrange(32, 65) for _ in range(8)]
    for turn in range(6):
        order = list(range(8))
        rng.shuffle(order)
        for j, session in enumerate(order):
            blocks = sizes[session] + turn * 2
            at = j * 1.2 if not turn else 10 + (turn-1) * 2.8 + j * .025
            yield dict(req_id=f"a-{turn}-{session}", arrival_s=round(at, 4),
                       input_tokens=blocks * 64 + 8, output_tokens=4, req_class="agent",
                       block_hashes=hashes(session, blocks))


def mixed_trace():
    rng = random.Random(SEED)
    for burst in range(3):
        base = burst * 1.2
        for j in range(32):
            yield dict(req_id=f"b-{burst}-{j:02}", arrival_s=base,
                       input_tokens=rng.choice([1536, 2048, 3072]), output_tokens=24, req_class="batch")
        for j in range(4):
            n = 24 + 2 * burst
            yield dict(req_id=f"a-{burst}-{j}", arrival_s=base + .01, input_tokens=n * 64 + 8,
                       output_tokens=6, req_class="agent", block_hashes=hashes(j, n))
        for j in range(12):
            yield dict(req_id=f"c-{burst}-{j:02}", arrival_s=base + .35 + .002 * j,
                       input_tokens=rng.choice([64, 96, 128]), output_tokens=5, req_class="chat")


if __name__ == "__main__":
    for name, rows in (("cluster_agent_prefix", agent_trace()), ("cluster_mixed_slo", mixed_trace())):
        (ROOT / (name + ".jsonl")).write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
