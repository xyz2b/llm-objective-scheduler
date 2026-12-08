"""由本地引擎记录或单实例四档测量生成 EnvironmentProfile。"""
import argparse
import json
import math
import statistics
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory

import numpy as np

from apply.thermal import busy_samples
from observer.schema import iterations
from sweep.results import digest
from .calibration_logs import archived, measured
from .evaluate import metrics, valid_steps
from .features import features
from .registry import architecture_for
from .model import CostModel, fit_coefficients, matrix
from .profile import EnvironmentProfile, REGISTERED, metadata, portable, save_profile

RIDGE_CANDIDATES = (None, 256, 512, 768, 1024, 2048, 4096)
GRAPH_TERMS = ("piecewise", "eager")


def timing_windows(trace, ridge, *, architecture="dense", arch_params=None):
    """每个有效步只计一次。连续 mixed 步及其两侧相邻步合并，其余 decode 单独成窗。"""
    steps = [(r["step_id"], features(r, prefill_ridge=ridge, architecture=architecture, arch_params=arch_params), r["step_duration_ms"])
             for r in valid_steps(trace)]
    covered = {i + delta for i, f, _ in steps if f["path"] == "prefill_or_mixed"
               for delta in (-1, 0, 1)}
    window = []
    previous = None
    for i, f, ms in steps:
        if window and (i != previous + 1 or i not in covered):
            yield window
            window = []
        if i in covered:
            window.append((f, ms))
        else:
            yield [(f, ms)]
        previous = i
    if window:
        yield window


def _has_prefill(window):
    return any(f["num_prefill_tokens"] for f, _ in window)


def _window_times(model, window):
    return (sum(ms for _, ms in window),
            sum(c * f[k] for f, _ in window for k, c in model.coefficients[f["path"]].items()))


def window_metrics(model, windows):
    """在同一组窗口上比较成本模型；没有孤立 decode 时该分项为 null。"""
    actual, predicted, decode, prefill = [], [], [], []
    for w in windows:
        duration, estimate = _window_times(model, w)
        actual.append(duration)
        predicted.append(estimate)
        decode.append(len(w) == 1 and w[0][0]["path"] == "pure_decode")
        prefill.append(_has_prefill(w))
    actual, predicted = np.array(actual), np.array(predicted)
    return {key: metrics(actual[mask], predicted[mask])["wape_pct"] for key, mask in (
        ("window_wape_pct", slice(None)), ("decode_wape_pct", decode), ("prefill_window_wape_pct", prefill))}


def _fit_windows(model, windows):
    isolated = [w[0] for w in windows if len(w) == 1 and w[0][0]["path"] == "pure_decode"]
    decode = isolated or [(f, ms) for w in windows for f, ms in w if f["path"] == "pure_decode"]
    terms = model.terms["pure_decode"]
    xd = matrix((f for f, _ in decode), terms)
    yd = np.array([ms for _, ms in decode])
    dc = fit_coefficients(xd, yd)
    model.coefficients["pure_decode"] = dict(zip(terms, map(float, dc), strict=True))

    terms = model.terms["prefill_or_mixed"]
    x, y, offsets, prefill_sizes = [], [], [], []
    for w in windows:
        mixed = [f for f, _ in w if f["path"] == "prefill_or_mixed"]
        if mixed:
            x.append(matrix(mixed, terms).sum(axis=0))
            y.append(sum(ms for _, ms in w))
            offsets.append(sum(c * f[k] for f, _ in w if f["path"] == "pure_decode"
                               for k, c in model.coefficients["pure_decode"].items()))
            prefill_sizes.append(max(f["num_prefill_tokens"] for f in mixed))
    x, y, offsets = np.asarray(x), np.asarray(y), np.asarray(offsets)
    mc = fit_coefficients(x, y, offset=offsets)
    mixed_coefs = dict(zip(terms, map(float, mc), strict=True))
    model.coefficients["prefill_or_mixed"] = mixed_coefs

    # 以训练范围内的最大贡献判零，避免舍入残差冒充物理斜率。
    prefill = np.asarray(prefill_sizes) > 0
    scaling = [terms.index(k) for k in ("num_prefill_tokens", "prefill_above_ridge", "prefill_attn_area")
               if k in terms]
    if max(prefill_sizes) >= 512 and prefill.sum() >= 3 and np.all(
            x[:, scaling] @ mc[scaling] <= 32 * np.finfo(float).eps * y):
        raise ValueError("Prefill 斜率塌缩：多尺度训练窗口的全部 Prefill 缩放项为零")
    return decode, len(isolated), int(prefill.sum())


def _ridge_folds(groups):
    prefill = [[w for w in group if _has_prefill(w)] for group in groups]
    anchors = [i for i, windows in enumerate(prefill) if windows]
    if len(anchors) >= 2:
        for i in anchors:
            yield [w for j, group in enumerate(groups) if j != i for w in group], prefill[i]
    elif anchors and len(windows := prefill[anchors[0]]) >= 4:
        background = [w for group in groups for w in group if not _has_prefill(w)]
        for fold in range(4):
            yield background + [w for i, w in enumerate(windows) if i % 4 != fold], windows[fold::4]


def _cv_wape(model, folds, *, check_hinge):
    actual, predicted = [], []
    for train, held in folds:
        if check_hinge and model.prefill_ridge is not None and not any(f["prefill_above_ridge"] for w in train for f, _ in w):
            raise ValueError("训练折没有超过拐点的样本")
        _fit_windows(model, train)
        for w in held:
            duration, estimate = _window_times(model, w)
            actual.append(duration)
            predicted.append(estimate)
    return metrics(actual, predicted)["wape_pct"]


def select_prefill_spec(traces, architecture, *, arch_params=None, candidates=RIDGE_CANDIDATES, graph_terms=GRAPH_TERMS):
    """返回图模式项、拐点、该方向各拐点的 CV WAPE 和各方向的选型摘要。"""
    traces = [list(trace) for trace in traces]
    candidates = tuple(dict.fromkeys(candidates))
    graph_terms = tuple(dict.fromkeys(graph_terms))
    if not candidates or not graph_terms or any(t not in GRAPH_TERMS for t in graph_terms):
        raise ValueError("需要有效的图模式项和 Prefill 拐点候选")
    scores = {t: dict.fromkeys(candidates) for t in graph_terms}
    # 固定唯一拐点只比较图模式；训练折没跨过它时，NNLS 仍能拟合观测区间。
    graph_only = len(candidates) == 1 and len(graph_terms) > 1
    failures = {}
    for ridge in candidates:
        groups = [list(timing_windows(t, ridge, architecture=architecture, arch_params=arch_params)) for t in traces]
        for term in graph_terms:
            model = CostModel("padded_tokens", False, architecture=architecture, arch_params=arch_params,
                              prefill_ridge=ridge, mixed_graph_term=term)
            try:
                scores[term][ridge] = _cv_wape(model, _ridge_folds(groups), check_hinge=not graph_only)
            except (ValueError, np.linalg.LinAlgError) as exc:
                failures[term, ridge] = str(exc)
                continue
            if scores[term][ridge] is None:
                preferred = "piecewise" if "piecewise" in scores else "eager"
                default = architecture_for(architecture).prefill_ridge
                fallback = default if default in candidates else candidates[0]
                return preferred, fallback, scores[preferred], {
                    t: dict(prefill_ridge=fallback, wape_pct=None) for t in graph_terms}

    best = {}
    for term, by_ridge in scores.items():
        valid = [r for r in candidates if by_ridge[r] is not None]
        ridge = min(valid, key=lambda r: (by_ridge[r], r or 0)) if valid else None
        if None in valid and by_ridge[ridge] >= by_ridge[None] - 0.2:
            ridge = None
        best[term] = dict(prefill_ridge=ridge, wape_pct=by_ridge.get(ridge))
    available = [t for t in graph_terms if best[t]["wape_pct"] is not None]
    if not available:
        raise ValueError(f"没有通过交叉验证的 Prefill 拐点：{failures}")
    if len(available) == 2:
        term = "eager" if best["eager"]["wape_pct"] < best["piecewise"]["wape_pct"] - 0.5 else "piecewise"
    else:
        term, = available
    return term, best[term]["prefill_ridge"], scores[term], best


def select_prefill_ridge(traces, architecture, *, arch_params=None, candidates=RIDGE_CANDIDATES):
    """旧接口只对 piecewise 选点，折数不足时沿用架构默认值。"""
    _, ridge, scores, _ = select_prefill_spec(traces, architecture, arch_params=arch_params,
                                              candidates=candidates, graph_terms=("piecewise",))
    if all(v is None for v in scores.values()):
        ridge = architecture_for(architecture).prefill_ridge
    return ridge, scores


def fit(traces, architecture, floor_ms, *, arch_params=None, parallel=None, prefill_ridge="auto", mixed_graph_term="auto"):
    traces = [list(trace) for trace in traces]
    if not traces:
        raise ValueError("没有现成成本模型时至少需要一份 iterations.jsonl")
    auto_ridge = prefill_ridge == "auto"
    cv, graph_cv = {}, {}
    if auto_ridge or mixed_graph_term == "auto":
        mixed_graph_term, prefill_ridge, cv, graph_cv = select_prefill_spec(
            traces, architecture, arch_params=arch_params, candidates=RIDGE_CANDIDATES if auto_ridge else (prefill_ridge,),
            graph_terms=GRAPH_TERMS if mixed_graph_term == "auto" else (mixed_graph_term,))
    model = CostModel("padded_tokens", False, architecture=architecture, prefill_ridge=prefill_ridge,
                      arch_params=arch_params, parallel=parallel, mixed_graph_term=mixed_graph_term)
    windows = [w for t in traces for w in timing_windows(t, prefill_ridge, architecture=architecture, arch_params=model.arch_params)]
    decode, isolated_steps, prefill_windows = _fit_windows(model, windows)

    stats = window_metrics(model, windows)
    base = model.coefficients["pure_decode"]["base"]
    warnings = []
    if not isolated_steps:
        warnings.append("缺少孤立 pure_decode 步，使用全部 pure_decode 步拟合，孤立步 WAPE 无样本")
    for key in ("decode_wape_pct", "prefill_window_wape_pct"):
        wape = stats[key]
        if wape is not None and wape > 15:
            warnings.append(f"{key} = {wape:.2f}% 超出 15%")
    if floor_ms is not None and base < floor_ms:
        warnings.append(f"decode 截距 {base:.3f} ms 低于权重流读物理下限 {floor_ms:g} ms")
    if floor_ms is None:
        warnings.append("缺少权重流读物理下限，可用 --decode-floor-ms 指定 权重字节数 / 峰值带宽 的毫秒值")
    if architecture_for(architecture).legacy_decode_options:
        observed = [ms for f, ms in decode if f["num_decode_reqs"] == 1]
        if base <= 0 or observed and base < .5 * statistics.median(observed):
            warnings.append("dense 截距偏低，请核对单请求 decode 覆盖与系数可辨识性")
    mixed_coefs = model.coefficients["prefill_or_mixed"]
    slope = mixed_coefs["num_prefill_tokens"] + mixed_coefs.get("prefill_above_ridge", 0.)
    print(json.dumps(dict(fit_unit="守恒窗口", training_wape_pct=stats["window_wape_pct"], **stats,
                          prefill_ridge=prefill_ridge, mixed_graph_term=mixed_graph_term, graph_cv_wape_pct=graph_cv,
                          ridge_cv_wape_pct={"none" if r is None else str(r): v for r, v in cv.items()} if auto_ridge else {},
                          isolated_decode_steps=isolated_steps, prefill_windows=prefill_windows,
                          decode_base_ms=base, prefill_slope_above_ridge_ms_per_tok=slope,
                          warnings=warnings), ensure_ascii=False))
    return model


def build(meta, logs, out, *, cost=None, min_sm_mhz=None, floor_ms=None, prefill_ridge="auto", mixed_graph_term="auto"):
    meta = metadata(meta, require_clock=False)
    m, g = meta["model"].copy(), meta["gpu"].copy()
    table, clocks, traces = {}, [], []
    sources = {log.with_name(name).resolve() for log in logs for name in (log.name, "iterations.jsonl", "gpu.csv")}
    if out.resolve() in sources or cost is not None and out.resolve() == cost.resolve():
        raise ValueError("输出路径与标定输入重合")
    if not logs:
        raise ValueError("至少需要一份 service.log")
    for log in logs:
        key, h = measured(log, meta | {"model": m})
        if key not in table or h["kv_blocks"] < table[key]["kv_blocks"]:
            table[key] = h
        if "hybrid_align_tokens" in architecture_for(m["architecture"]).param_names:
            m.setdefault("hybrid_align_tokens", h["block_size"])
        gpu = log.with_name("gpu.csv")
        if gpu.exists():
            clocks.extend(sm for _, sm in busy_samples(gpu))
        trace = log.with_name("iterations.jsonl")
        if cost is None and trace.exists():
            caps = {k: h[k] for k in ("decode_capture_limit", "prefill_capture_limit")}
            traces.append([row | caps for row in iterations(trace)])
    if clocks:
        median = statistics.median(clocks)
        g["min_sm_mhz"] = 50 * math.floor(.90 * median / 50)
        print(f"繁忙期 {len(clocks)} 个样本，中位频率 {median:g} MHz，建议下限 {g['min_sm_mhz']} MHz")
    if min_sm_mhz is not None:
        g["min_sm_mhz"] = min_sm_mhz
    data = metadata(meta | dict(model=m, gpu=g))
    if cost is None:
        topology = {k: data["baseline"][k] for k in ("tensor_parallel_size", "enable_expert_parallel") if k in data["baseline"]}
        model = fit(traces, m["architecture"], floor_ms, arch_params=architecture_for(m["architecture"]).params(m),
                    parallel=topology or None, prefill_ridge=prefill_ridge, mixed_graph_term=mixed_graph_term)
        # 成本文件按内容寻址，重跑失败也不会破坏仍在使用的旧档案。
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            path = Path(tmp) / "cost.json"
            model.save(path, version=max(2, model.version))
            cost = out.with_name(f"{out.stem}.cost-{digest(path)}.json")
            path.replace(cost)
    env = EnvironmentProfile(**data, cost_model=dict(path=portable(cost)), hardware_table=table)
    save_profile(env, out)
    print(f"{env.profile_id}　{len(table)} 个实测硬件档位　{out}")
    return env


def _parse_ridge(value):
    if value == "auto":
        return value
    if value == "none":
        return None
    if value.isascii() and value.isdecimal() and int(value) > 0:
        return int(value)
    raise argparse.ArgumentTypeError("Prefill 拐点须为 auto、none 或正整数")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--from-traces", action="store_true")
    mode.add_argument("--run-cloud", action="store_true")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--builtin", choices=REGISTERED, help="从阶段 1/3/4B 真实归档重建")
    source.add_argument("--meta", type=Path, help="含 version、profile_id、model、gpu、baseline 的 JSON")
    p.add_argument("--traces", type=Path, nargs="+", help="每档的目录或 service.log，同目录可放 iterations.jsonl、gpu.csv")
    p.add_argument("--cost-model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-sm-mhz", type=int)
    p.add_argument("--decode-floor-ms", type=float, help="目标设备权重流读理想下限，单位毫秒")
    p.add_argument("--prefill-ridge", type=_parse_ridge, default="auto", help="auto 交叉验证选点（默认）、none 禁用折线，或正整数 token 数")
    p.add_argument("--mixed-graph-term", choices=("auto", *GRAPH_TERMS), help="混批图模式项，默认通过交叉验证选择")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workdir", type=Path, help="云端采集的新目录")
    p.add_argument("--continuation", action="store_true", help="附加续块微基准")
    p.add_argument("--gpu-ids", help="云端物理 GPU 卡号，按顺序逗号分隔")
    p.add_argument("--rates", help="云端四档各自回放的请求速率，逗号分隔（默认 12）")
    p.add_argument("--count", type=int, help="每档每个速率的请求数（默认 32）")
    p.add_argument("--dataset", type=Path, help="按目标分词器冻结的 JSONL（默认 sweep/datasets/mixed.jsonl）")
    p.add_argument("--timeout-minutes", type=float, help="四档采集共用的分钟数（默认 15）")
    a = p.parse_args(argv)
    cloud_options = {k: v for k, v in vars(a).items()
                     if k in ("gpu_ids", "rates", "count", "dataset", "timeout_minutes") and v is not None}
    if a.min_sm_mhz is not None and a.min_sm_mhz <= 0:
        p.error("--min-sm-mhz 必须为正数")
    if a.decode_floor_ms is not None and not (math.isfinite(a.decode_floor_ms) and a.decode_floor_ms > 0):
        p.error("--decode-floor-ms 必须为有限正数")
    if a.from_traces and (a.dry_run or a.workdir or a.continuation or cloud_options):
        p.error("干跑、采集与选卡参数仅用于 --run-cloud")
    if a.builtin and (a.run_cloud or a.traces or a.cost_model):
        p.error("--builtin 仅用于从实测归档离线重建")
    if a.run_cloud and a.traces:
        p.error("--run-cloud 将自行采集 traces")
    if (a.builtin or a.cost_model) and a.prefill_ridge != "auto":
        p.error("--prefill-ridge 仅用于从 traces 拟合成本模型")
    if (a.builtin or a.cost_model) and a.mixed_graph_term is not None:
        p.error("--mixed-graph-term 仅用于从 traces 拟合成本模型")
    try:
        if a.out.is_dir() or any(a.out.resolve() == f.resolve() for f in (a.meta, a.cost_model, a.workdir, a.dataset) if f):
            raise ValueError("档案输出需要独立文件路径")
        if a.builtin:
            meta, logs, cost = archived(a.builtin)
        else:
            meta = metadata(json.loads(a.meta.read_text()), require_clock=False)
            logs = [t / "service.log" if t.is_dir() else t for t in a.traces or []]
            cost = a.cost_model
        if a.run_cloud:
            from .calibration_cloud import collect
            if cost is not None and CostModel.load(cost).architecture != meta["model"]["architecture"]:
                raise ValueError("指定成本模型架构与元信息不符")
            logs = collect(meta, a.workdir or a.out.with_suffix(".traces"), a.continuation, a.dry_run, **cloud_options)
            if a.dry_run:
                return
        build(meta, logs, a.out, cost=cost, min_sm_mhz=a.min_sm_mhz, floor_ms=a.decode_floor_ms,
              prefill_ridge=a.prefill_ridge, mixed_graph_term=a.mixed_graph_term or "auto")
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, SubprocessError) as exc:
        p.exit(2, f"标定失败：{exc}\n")


if __name__ == "__main__":
    main()
