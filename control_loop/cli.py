"""离线运维入口。运行 python -m control_loop.cli 子命令 --help 查看参数。"""
import argparse
import json
from pathlib import Path

from cost_model.profile import ROOT, load_profile
from spec import load
from sweep.results import json_file
from .advisor import advise, write_advisory
from .applier import approve_advisory, reject_advisory
from .archive import LocalFileTraceSource, archive_day
from .backtest import backtest
from .interfaces import SCOPES
from .topology import FileBundleTopologyProvider, StaticTopologyProvider


def _topology(args):
    options = dict(mutable_scope=args.scope) if args.scope else {}
    if args.bundle:
        return FileBundleTopologyProvider(args.bundle, **options).snapshot()
    return StaticTopologyProvider(args.topology, **options).snapshot()


def _archive(args, profile=None):
    source = LocalFileTraceSource(args.requests, metadata=args.metadata, iterations_path=args.iterations, gpu_csv=args.gpu_csv)
    return archive_day(source, args.archive_root, args.date, profile=profile)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    daily = subs.add_parser("run-daily", help="归档并生成待审批建议")
    archive = subs.add_parser("archive", help="仅归档一日")
    advice = subs.add_parser("advise", help="从归档生成建议")
    approve = subs.add_parser("approve", help="审批并导出配置")
    reject = subs.add_parser("reject", help="记录拒绝理由")
    test = subs.add_parser("backtest", help="滚动验证连续日建议")
    for p in (archive, daily):
        p.add_argument("--requests", required=True, type=Path)
        p.add_argument("--metadata", type=Path)
        p.add_argument("--iterations", type=Path)
        p.add_argument("--gpu-csv", type=Path)
        p.add_argument("--archive-root", required=True, type=Path)
        p.add_argument("--date", required=True)
    archive.add_argument("--profile", type=Path)
    for p in (daily, advice, test):
        provider = p.add_mutually_exclusive_group(required=True)
        provider.add_argument("--topology", type=Path, help="拓扑 JSON 或历史 recommendation.json")
        provider.add_argument("--bundle", type=Path, help="现役 EPP 文件发现目录")
        p.add_argument("--scope", choices=SCOPES)
        p.add_argument("--objective", required=True, type=Path)
        p.add_argument("--min-gain-pct", type=float, default=3.)
        p.add_argument("--out", required=True, type=Path, help="建议目录或回测 JSON 文件")
    advice.add_argument("--day", required=True, type=Path)
    for p in (approve, reject):
        p.add_argument("--advisory", required=True, type=Path)
        p.add_argument("--reviewer", required=True)
    approve.add_argument("--target-dir", required=True, type=Path)
    approve.add_argument("--note", default="")
    reject.add_argument("--reason", required=True)
    test.add_argument("--days", required=True, type=Path, nargs="+")
    test.add_argument("--anchors", type=Path, help="日期 → {topology, summary, metrics} JSON")
    test.add_argument("--regimes", type=Path, help="日期 → 负载类别 JSON")
    test.add_argument("--recalibration-error-pct", type=float, default=15.)
    online = subs.add_parser("replay-online", help="重放在线切换，输出窗口和审计日志")
    online.add_argument("--requests", type=Path, help="请求 JSONL，须与 --catalog 配合使用")
    online.add_argument("--catalog", type=Path, help="包含起始状态、策略、阈值和 ApplyPlan 的 JSON")
    online.add_argument("--window-s", type=float, default=32.)
    online.add_argument("--step-s", type=float, default=32.)
    capacity = subs.add_parser("dynamo-sim", help="回放本地 Planner 扩容剧本")
    for p in (online, capacity):
        p.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command in ("replay-online", "dynamo-sim"):
        from .stage8b_demo import CLUSTER, run
        if args.command == "replay-online":
            if (args.requests is None) != (args.catalog is None):
                online.error("--requests 和 --catalog 须一起提供")
            if args.requests is None and (args.window_s, args.step_s) != (32., 32.):
                online.error("固定演练使用 32 秒窗口，自定义切窗请提供请求和计划")
            if args.requests is None and not (CLUSTER / "topology.json").is_file():
                online.error(
                    "内置历史演练依赖完整实验归档；公开仓库请传 --requests <req.jsonl> "
                    "--catalog examples/fixtures/stage8b/catalog.json，或运行 python3 examples/quickstart_online_control.py"
                )
            print(run(args.out, dynamo=False, requests=args.requests, catalog=args.catalog,
                      window_s=args.window_s, step_s=args.step_s))
        else:
            if not (CLUSTER / "topology.json").is_file():
                capacity.error(
                    "dynamo-sim 内置剧本依赖完整历史实验归档；公开仓库请参考 docs/api-reference.md 示例 3 编程调用 DynamoBridge"
                )
            print(run(args.out, online=False))
        return
    if args.command == "archive":
        print(_archive(args, load_profile(args.profile) if args.profile else None))
    elif args.command == "approve":
        result = approve_advisory(args.advisory, args.reviewer, note=args.note, target_dir=args.target_dir)
        print(json.dumps(result["receipt"], ensure_ascii=False))
    elif args.command == "reject":
        print(reject_advisory(args.advisory, args.reviewer, args.reason)["status"])
    else:
        spec, top = load(args.objective), _topology(args)
        if args.command == "backtest":
            anchors = json.loads(args.anchors.read_text()) if args.anchors else None
            regimes = json.loads(args.regimes.read_text()) if args.regimes else None
            result = backtest(spec, top, args.days, anchors=anchors, regimes=regimes, min_gain_pct=args.min_gain_pct,
                              recalibration_error_pct=args.recalibration_error_pct)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            json_file(args.out, result)
            print(args.out)
        else:
            if args.command == "run-daily":
                profiles = {g.profile_path for g in top.effective_groups()}
                path = profiles.pop() if len(profiles) == 1 else None
                profile = load_profile(ROOT / path) if path and (ROOT / path).is_file() else None
                day = _archive(args, profile)
            else:
                day = args.day
            print(write_advisory(advise(spec, top, day, min_gain_pct=args.min_gain_pct), args.out))


if __name__ == "__main__":
    main()
