"""只读 safetensors 头，核对磁盘权重、词嵌入和一次前向会流读的文本权重。"""
import json
import math
import struct
from collections import Counter
from pathlib import Path

if __package__:
    from .registry import integer
else:  # python cost_model/weights.py
    from registry import integer


def checkpoint(path, *, num_loop_steps=None, num_recurrent_layers=None, recurrent_prefixes=(".core_block.",)):
    config = json.loads((path/"config.json").read_text())
    t = config.get("text_config", config)
    dims = config | t
    steps = integer(dims.get("total_ut_steps", 1) if num_loop_steps is None else num_loop_steps, "num_loop_steps")
    core_text = 0
    byte_counts = Counter()
    dtypes = Counter()
    parameters = Counter()
    for shard in sorted(path.glob("*.safetensors")):
        with shard.open("rb") as f:
            size, = struct.unpack("<Q",f.read(8))
            header = json.loads(f.read(size))
        for name,v in header.items():
            if name=="__metadata__": continue
            start,end = v["data_offsets"]
            kind = ("visual" if ".visual." in name or name.startswith("visual.") else
                    "embed" if "embed_tokens.weight" in name or "wte.weight" in name else
                    "head" if "lm_head.weight" in name else "text")
            byte_counts[kind] += end-start
            if kind == "text" and any(prefix in name for prefix in recurrent_prefixes):
                core_text += end-start
            dtypes[v["dtype"]] += end-start
            parameters[kind] += math.prod(v["shape"])
    tied = t.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    if not byte_counts["text"] or not byte_counts["embed"]: raise ValueError("未识别文本权重")
    unique = byte_counts["text"] + byte_counts["embed" if tied else "head"]
    result = dict(text_config=t, bytes=byte_counts, parameter_counts=parameters, dtype_bytes=dtypes,
                  total_bytes=sum(byte_counts.values()), forward_weight_bytes=unique, tied_embeddings=tied)
    if steps > 1:
        layers = dims.get("num_hidden_layers", dims.get("n_layers"))
        core = dims.get("n_layers_in_recurrent_block", layers) if num_recurrent_layers is None else num_recurrent_layers
        if layers is not None:
            integer(layers, "num_hidden_layers")
        if core is not None:
            integer(core, "num_recurrent_layers")
            if layers is not None and core > layers:
                raise ValueError("num_recurrent_layers 不能超过 num_hidden_layers")
        repeated = (steps - 1) * (core_text or byte_counts["text"])
        if not core_text and core != layers:
            if layers is None:
                raise ValueError("按层数拆分文本权重时须提供 num_hidden_layers 或 n_layers")
            # 无核心前缀时按层数估算，展开后只舍入一次。
            repeated = (repeated * core + layers // 2) // layers
        result.update(forward_weight_bytes=unique + repeated,
                      vram_forward_weight_bytes=unique, num_loop_steps=steps)
    return result


if __name__=="__main__":
    import sys
    print(json.dumps({Path(p).name:checkpoint(Path(p)) for p in sys.argv[1:]},indent=2))
