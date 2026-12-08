"""按声明搜索参数，写出可供 apply 使用的 JSON。"""
import argparse
import json
from datetime import date
from pathlib import Path

from observer.schema import objects
from simulator import RequestSpec
from simulator.archive import ROOT
from simulator.compare_policies import workload
from spec import load
from sweep.results import digest, json_file
from .grid import search


def inputs(spec, directory, dataset=None):
    w = spec.workload
    if "trace" in w:
        if dataset is not None:
            raise ValueError("trace 与 --dataset 不能同时使用")
        path = directory / w["trace"]
        rows = []
        for i, r in enumerate(objects(path), 1):
            try:
                rows.append(RequestSpec(**r))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"trace 第 {i} 行无效：{exc}") from exc
        return rows, dict(sha256=digest(path), count=len(rows))
    if w["name"] != "mixed":
        raise ValueError("内置负载支持 mixed，也可指定 trace 文件")
    path = dataset or ROOT / "sweep/datasets/mixed.jsonl"
    sha = digest(path)
    if dataset is None and sha != json.loads(path.with_name("stats.json").read_text())["datasets"]["mixed"]["sha256"]:
        raise ValueError("冻结混合数据 SHA-256 不符")
    rows = workload(w["rate"], path)
    n = w.get("count", len(rows))
    if n > len(rows):
        raise ValueError("count 超出独立冻结请求数")
    return rows[:n], dict(sha256=sha, count=n, seed=206)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--dataset", type=Path, help="按目标分词器冻结的 mixed JSONL")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--cluster-replicas", type=int, help="独立集群副本数")
    parser.add_argument("--render-epp-dir", type=Path, help="导出 EPP 配置、端点及启动计划")
    parser.add_argument("--gpu-count", type=int, help="开启整机 TP/DP/EP 联合搜索")
    parser.add_argument("--interconnect", help="nvlink、pcie，或含 alpha_us 和 bw_gb_s 的 JSON 对象")
    parser.add_argument("--extra-profiles", type=Path, nargs="+", help="已标定的额外 TP/EP 环境档案")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--deployable-only", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    try:
        spec = load(args.spec)
        requests, source = inputs(spec, args.spec.parent, args.dataset)
        options = dict(deployable_only=args.deployable_only, top_k=args.top_k)
        cluster = bool(spec.cluster) or args.cluster_replicas is not None
        if args.render_epp_dir and not cluster:
            raise ValueError("--render-epp-dir 需要集群配置或 --cluster-replicas")
        if cluster:
            if args.gpu_count is not None or args.interconnect or args.extra_profiles:
                raise ValueError("独立集群与 TP/DP/EP 搜索参数不能同时指定")
            from .cluster_grid import search as cluster_search
            result = cluster_search(spec, requests, profile=args.profile, num_replicas=args.cluster_replicas, **options)
        elif args.gpu_count is None:
            if args.interconnect or args.extra_profiles:
                raise ValueError("互联与额外档案需要 --gpu-count")
            result = search(spec, requests, profile=args.profile, **options)
        else:
            from cost_model.profile import resolve_profile
            from .parallel_grid import search as parallel_search, topology
            profiles = {(1, False): resolve_profile(spec.model, args.profile)}
            for path in args.extra_profiles or []:
                env = resolve_profile(spec.model, path)
                key = topology(env)
                if key in profiles:
                    raise ValueError(f"重复的并行档案 {key}")
                profiles[key] = env
            link = args.interconnect
            if link and link.lstrip().startswith("{"):
                link = json.loads(link)
            result = parallel_search(spec, requests, args.gpu_count, profiles, interconnect=link, **options)
        result.update(input=source, profile_sha256=result["profile"]["cost_model"]["sha256"])
        mode = "deployable" if result["deployable_only"] else "research"
        stage = "stage7b1" if cluster else ("stage5" if args.gpu_count is None else "stage6a")
        out = args.out or ROOT / f"search/results/{date.today().isoformat()}_{stage}" / args.spec.stem / mode
        out.mkdir(exist_ok=True, parents=True)
        json_file(out / "recommendation.json", result)
        if args.render_epp_dir and not result["recommended"]:
            print("当前网格无可行推荐，跳过配置导出。")
        if args.render_epp_dir and result["recommended"]:
            from apply.epp_config import render_cluster_bundle
            render_cluster_bundle(result, args.render_epp_dir)
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.exit(2, f"搜索失败：{exc}\n")
    print(f"{spec.name}　共 {len(result['candidates'])} 组，原始达标 {result['raw_count']}，"
          f"加余量达标 {result['strict_count']}，耗时 {result['elapsed_seconds']:.3f} 秒")
    if args.gpu_count is not None:
        for excluded in result["excluded"]:
            if "params" not in excluded:
                print("未评估拓扑", excluded["parallel"], excluded["reason"])
    print("配置                     主目标       TTFT P99(ms)    ITL P99(ms)")
    baselines = [("RR", result["baseline_rr"]), ("llm-d", result["baseline_llm_d_default"])] if cluster else [("默认", result["baseline"])]
    for label, row in baselines + [("候选", r) for r in result["top_k"]]:
        if row is None:
            continue
        p, m = row["params"], row["metrics"]
        config = f"{label} {p['max_num_batched_tokens']}/{p['max_num_seqs']} {p['policy']}"
        if cluster:
            config += f" {row['scorer_profile']}/{row['shed_profile']}"
        if "topology" in row:
            layout = row["topology"]
            config += (f" {layout['prefill_replicas']}P{layout['decode_replicas']}D"
                       if layout["mode"] == "disaggregated" else f" {result['num_replicas']}×Agg")
        if "parallel" in row:
            config += " TP{tp}/DP{dp}/EP{ep}".format(**row["parallel"])
        itl = m["tbt_ms_p99"]
        primary = row["raw"]["primary_value"]
        primary_text = f"{primary:10.3f}" if primary is not None else "无样本"
        ttft = m["ttft_ms_p99"]
        print(f"{config:<24} {primary_text} " + (f"{ttft:14.2f} " if ttft is not None else "无样本 ")
              + (f"{itl:14.2f}" if itl is not None else "无样本"))
    if result["diagnosis"]:
        d = result["diagnosis"]
        print("加余量不可行。当前网格单项可达极值：")
        for c in d["extrema"]:
            value = "无样本" if c["value"] is None else f"{c['value']:.3f}"
            print(f"  {c['metric']} 最佳 {value}，筛查要求 {c['op']} {c['limit']:.3f}")
        print("最接近的三组：")
        for r in d["closest"]:
            print(" ", r["params"], "各约束绝对余量", [round(c["slack"], 3) if c["slack"] is not None else None for c in r["constraints"]])
        print(f"帕累托前沿有 {len(d['pareto'])} 个不同坐标，详见结果文件。")
    elif result["primary_improvement_pct"] is not None:
        print(f"推荐相对默认的主目标提升 {result['primary_improvement_pct']:+.2f}%")
    print(out / "recommendation.json")


if __name__ == "__main__":
    main()
