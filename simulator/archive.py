"""将冻结的压测输入投影为回放字段。测量结果由校准程序另读。"""
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import date
from struct import pack
from functools import lru_cache
from pathlib import Path

from cost_model.model import CostModel
from observer.schema import objects

from .types import EngineConfig, RequestSpec

ROOT = Path(__file__).resolve().parents[1]
STAGE1 = ROOT / "sweep/results/2026-11-23_stage1"
STAGE2 = ROOT / "observer/results/2026-11-24_stage2"
_ARCHIVE_MODELS = ROOT / "cost_model/results/2026-11-27_stage3/cloud/analysis"
MODELS = _ARCHIVE_MODELS if _ARCHIVE_MODELS.is_dir() else ROOT / "cost_model/profiles"
REFERENCE = ROOT / "simulator/results/2026-12-02_stage4"
OUT = REFERENCE.parent / f"{date.today().isoformat()}_stage4"


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


@lru_cache
def model(hybrid=False, version=1):
    if version not in (1, 2):
        raise ValueError("未知模型版本")
    name = "qwen35_4b" if hybrid else "qwen3_32b"
    return CostModel.load(MODELS / (name + ("_v2.json" if version == 2 else ".json")))


@lru_cache
def log_parameters(service):
    text = (service / "service.log").read_text()
    def setting(name):
        return int(re.search(rf"'{name}': (\d+)", text)[1])
    align = re.search(r"Setting attention block size to (\d+) tokens", text)
    return dict(async_scheduling=True, decode_capture_limit=setting("max_decode_cudagraph_capture_requests"),
                prefill_capture_limit=setting("max_prefill_cudagraph_capture_tokens"),
                enable_prefix_caching=re.search(r"enable_prefix_caching=(True|False)", text)[1] == "True",
                **(dict(architecture="hybrid", block_size=int(align[1]), hybrid_align_tokens=int(align[1]))
                   if align else {}))


def request_stream(data, classes=None, hashes=None):
    meta, = read_csv(data / "summary.csv")
    # start_s 是 bench 独立写入的起算时刻，包含预热时的进程时钟偏移。
    start = float(meta["start_s"])
    return [RequestSpec(r["id"], r["send_s"] - start, r["input_tokens"], r["output_tokens"],
                        req_class=(classes or {}).get(r["id"], ""),
                        block_hashes=(hashes or {}).get(r["id"], ()))
            for r in objects(data / f"rate_{meta['rate']}.jsonl")]


@lru_cache
def classes(workload):
    return {r["id"]: r["kind"] for r in objects(ROOT / f"sweep/datasets/{workload}.jsonl")}


def grid_case(row, version=1):
    pars = log_parameters(STAGE1 / "engines" / row["engine_id"])
    blocks = int(row["kv_blocks"])
    block_size = int(row["kv_tokens"]) // blocks
    cfg = EngineConfig(int(row["max_num_batched_tokens"]), int(row["max_num_seqs"]), blocks,
                       **(dict(block_size=block_size) | pars),
                       measurement_duration_s=float(row["duration"] or 0))
    requests = request_stream(STAGE1 / "runs" / row["run_dir"] / "data", classes(row["workload"]))
    return requests, cfg, model(cfg.architecture == "hybrid", version)


def prompt_hashes(path, tokenizer_dir):
    """用阶段 2 的工具模板和盐重建每个 64-token 块的哈希链，不读取命中计数。"""
    from jinja2 import Environment
    from tokenizers import Tokenizer
    from observer.workloads import check_tokenizer
    check_tokenizer(tokenizer_dir)
    tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    env = Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda obj: json.dumps(obj, ensure_ascii=False)
    template = env.from_string(json.loads((tokenizer_dir / "tokenizer_config.json").read_text())["chat_template"])
    hashes = {}
    for row in objects(path):
        body = row["request"]
        for msg in body["messages"]:
            for call in msg.get("tool_calls") or ():
                fn = call["function"]
                if isinstance(fn["arguments"], str):
                    fn["arguments"] = json.loads(fn["arguments"])
        text = template.render(messages=body["messages"], tools=body.get("tools"),
                               add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) != row["input_tokens"]:
            raise ValueError(f"模板分词与冻结输入不符 {row['id']}")
        parent = body["cache_salt"].encode()
        keys = []
        for i in range(0, len(ids) - 63, 64):
            parent = hashlib.sha256(parent + pack("<64I", *ids[i:i+64])).digest()
            keys.append(parent)
        hashes[row["id"]] = tuple(keys)
    return hashes


def prefix_inputs(tokenizer_dir=None):
    """保存真实共享块的等价类。独有后缀按请求隔离，保留相同的 LRU/抢占行为。"""
    baseline = {} if tokenizer_dir else json.loads((REFERENCE / "stage2_prefix_blocks.json").read_text())
    result = {}
    for group in ("0", "50", "80", "95", "minecraft"):
        name = f"on1-{group}"
        path = STAGE2 / "inputs" / f"{name}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if tokenizer_dir:
            hashes = prompt_hashes(path, tokenizer_dir)
            counts = Counter(h for chain in hashes.values() for h in chain)
            shared = {h:i for i,h in enumerate(h for h in counts if counts[h] > 1)}
            chains = {k:[shared[h] for h in chain if h in shared] for k,chain in hashes.items()}
        else:
            if baseline[name]["inputs_sha256"] != digest:
                raise ValueError("原始输入已变化，请用相同分词器重建块索引")
            chains = baseline[name]["shared_block_ids"]
        result[name] = dict(inputs_sha256=digest, shared_block_ids=chains)
    return result


def observer_case(case, prefixes):
    service = {"seq64": "b8192", "stress": "seq256"}.get(case, case)
    raw = case
    if case.startswith("prefix/"):
        mode, group = case.split("/")[1].split("-")
        service = "observed" if mode == "on" else "cache-off"
        raw = f"{mode}1-{group}"
    directory = STAGE2 / "services" / service
    cmd = json.loads((directory / "command.json").read_text())
    budget, seqs = (int(cmd[cmd.index(flag)+1]) for flag in ("--max-num-batched-tokens", "--max-num-seqs"))
    text = (directory / "service.log").read_text()
    blocks = int(re.findall(r"Extended KV cache to ([\d,]+) blocks", text)[-1].replace(",", ""))
    cfg = EngineConfig(budget, seqs, blocks, **log_parameters(directory))
    inputs = STAGE2 / "inputs" / f"{raw}.jsonl"
    hashes = prefixes[raw]["shared_block_ids"] if case.startswith("prefix/on-") else {}
    kinds = {r["id"]: r.get("kind", "") for r in objects(inputs)}
    return request_stream(STAGE2 / "raw" / raw, kinds, hashes), cfg
