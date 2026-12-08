"""只读 safetensors 头，核对磁盘权重、词嵌入和一次前向会流读的文本权重。"""
import json
import struct
from collections import Counter
from pathlib import Path


def checkpoint(path):
    config = json.loads((path/"config.json").read_text())
    t = config.get("text_config", config)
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
                    "embed" if "embed_tokens.weight" in name else "head" if "lm_head.weight" in name else "text")
            byte_counts[kind] += end-start
            dtypes[v["dtype"]] += end-start
            import math
            parameters[kind] += math.prod(v["shape"])
    tied = t.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    if not byte_counts["text"] or not byte_counts["embed"]: raise ValueError("未识别文本权重")
    return dict(text_config=t, bytes=byte_counts, parameter_counts=parameters,dtype_bytes=dtypes,
                total_bytes=sum(byte_counts.values()),forward_weight_bytes=byte_counts["text"]+
                (byte_counts["embed"] if tied else byte_counts["head"]),tied_embeddings=tied)


if __name__=="__main__":
    import sys
    print(json.dumps({Path(p).name:checkpoint(Path(p)) for p in sys.argv[1:]},indent=2))
