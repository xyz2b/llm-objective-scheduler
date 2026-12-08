"""检查搜索推荐，打印命令或部署到单台实验服务。"""
import argparse
import json
import shlex
from pathlib import Path

from sweep import server
from .deployer import deploy, plan, service_lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recommendation", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--gpu-ids", help="按顺序选用的物理 GPU 卡号，逗号分隔")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--baseline", action="store_true", help="显式下发同场默认基线")
    parser.add_argument("--out", type=Path, help="真实部署的全新审计目录")
    args = parser.parse_args()
    if not args.dry_run and not args.out:
        parser.error("真实部署需要 --out 新目录")
    try:
        p = plan(json.loads(args.recommendation.read_text()), baseline=args.baseline, profile=args.profile)
        ids, selected = server.normalize_gpu_ids(args.gpu_ids, count=p.get("gpu_count", p["profile"]["gpu"]["count"]))
        print("参数校验通过。相对默认配置的变更", json.dumps(p["diff_from_default"], ensure_ascii=False))
        if "parallel" in p:
            print("TP={tp} DP={dp} EP={ep}".format(**p["parallel"]), f"GPU={p['gpu_count']} source={p['source']}")
        if "replicas" in p:
            tp = p.get("parallel", {}).get("tp", 1)
            for i, replica in enumerate(p["replicas"]):
                devices = ",".join(ids[i*tp:(i+1)*tp]) if ids else replica["env"]["CUDA_VISIBLE_DEVICES"]
                env = replica["env"] | dict(CUDA_VISIBLE_DEVICES=devices)
                print(" ".join(f"{key}={value}" for key, value in env.items()), shlex.join(replica["cmd"]))
                if "sidecar_cmd" in replica:
                    print(shlex.join(replica["sidecar_cmd"]))
            if not args.dry_run:
                raise ValueError("多副本下发支持 --dry-run")
        else:
            prefix = f"CUDA_VISIBLE_DEVICES={selected} " if ids else ""
            print(prefix + shlex.join(p["cmd"]))
        if not args.dry_run:
            with service_lock():
                deploy(p, args.out, gpu_ids=selected)
            print("服务就绪，启动日志核验通过。", args.out / "deployment.json")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"下发失败：{exc}\n")


if __name__ == "__main__":
    main()
