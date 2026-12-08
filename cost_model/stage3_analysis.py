"""用固定的训练测点拟合两种架构，评估独立留出，并从各测点的原始记录出表、作图。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import font_manager

from observer.plot import plt, save
from observer.schema import iterations, objects, write_row
from .baseline import ARCHIVE, HOLDOUT, fit_baseline, load_archive
from .evaluate import evaluate, valid_steps
from .features import features
from .model import CostModel, fit_coefficients, matrix

for font in ("Noto Sans SC", "Noto Sans SC Thin"):
    if font in font_manager.get_font_names():
        plt.rcParams["font.sans-serif"] = [font, *plt.rcParams["font.sans-serif"]]
        break


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def tagged(path, decode=64, prefill=128):
    return [r | dict(decode_capture_limit=decode, prefill_capture_limit=prefill) for r in iterations(path)]


def calibration(cloud, service, measured):
    """只接受指定微基准的实际步号，前缀无关流量与验证负载无法进入训练。"""
    steps = set()
    for path in measured:
        steps.update(r["step_id"] for r in iterations(path))
    return [r for r in tagged(cloud/service/"iterations.jsonl") if r["step_id"] in steps]


def micro_rows(cloud):
    records = []
    for series in ("matrix","repeat","refine","flashinfer-matrix","hybrid-matrix"):
        directory="hybrid32768-matrix" if series=="hybrid-matrix" else series
        for f in sorted((cloud/directory).glob("*/summary.json")):
            summary = json.loads(f.read_text())
            records.append(dict(series=series, case=f.parent.name.rsplit("-",1)[0], source=str(f.relative_to(cloud)),
                                **{k:v for k,v in summary.items() if k != "prefill_steps"}))
    return records


def calibrate(model, path, traces, fixed_term, slope, *, adjustment=None):
    """将独立微基准测得的斜率代入，再按原相对误差目标拟合自由项。"""
    measurements=[(features(r, prefill_ridge=model.prefill_ridge),r["step_duration_ms"]) for t in traces for r in valid_steps(t)]
    selected=[(f,y) for f,y in measurements if f["path"]==path]
    terms=[k for k in model.terms[path] if k!=fixed_term]
    x=matrix((f for f,y in selected),terms)
    values=np.array([f[fixed_term] for f,y in selected])
    coefs = constrained_fit(terms, x, np.array([y for f,y in selected]),
                            fixed_term, values, slope, (adjustment,) if adjustment else ())
    model.coefficients[path] = {k: coefs[k] for k in model.terms[path]}


def constrained_fit(terms, x, y, fixed_term, values, slope, adjustments):
    """微基准固定联合斜率，消去该等式后拟合自由项，再恢复固定项。"""
    if adjustments:
        x = x.copy()
        for name, scale in adjustments:
            x[:, terms.index(name)] -= values / scale
    coefs = dict(zip(terms, fit_coefficients(x, y, offset=slope * values), strict=True))
    coefs[fixed_term] = slope - sum(coefs[name] / scale for name, scale in adjustments)
    if min(coefs.values()) < 0:
        raise ValueError("微基准与非负物理约束不相容")
    return {k: float(v) for k, v in coefs.items()}


def micro_plots(records, out):
    with (out/"microbench.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]); w.writeheader(); w.writerows(records)
    fig, axes = plt.subplots(1, 3, figsize=(14,4.4), layout="constrained")
    dense = [r for r in records if r["series"] in ("matrix","repeat","refine")]
    for ax, backend in zip(axes[:2], ("FLASH_ATTN","FLASHINFER")):
        src = dense if backend=="FLASH_ATTN" else [r for r in records if r["series"]=="flashinfer-matrix"]
        for tag,label in (("A1","B=16，KV≈16k"),("A2","B=8，KV≈32k"),("A3","B=4，KV≈16k")):
            rows = [r for r in src if r["case"].startswith(tag)]
            if not rows: continue
            pts = []
            for case in sorted(set(r["case"] for r in rows)):
                group=[r for r in rows if r["case"]==case]
                pts.append((np.median([r["kv_max_median"] for r in group]),np.median([r["median_ms"] for r in group])))
                ax.scatter([r["kv_max_median"] for r in group],[r["median_ms"] for r in group],s=10,color="#777777",alpha=.55)
            pts.sort()
            ax.plot(*zip(*pts), marker="o",ms=4,label=label)
        ax.set(xlabel="实测最长 KV（token）",ylabel="纯 Decode 稳态中位数（ms）",title=backend)
        if src: ax.legend(fontsize=8)
    for prefix,tag in (("B-single-", "B=1"),("B-16x","B=16")):
        rows=sorted((r for r in dense if r["case"].startswith(prefix)), key=lambda r:r["kv_sum_median"])
        axes[2].plot([r["kv_sum_median"] for r in rows],[r["median_ms"] for r in rows],"-o",label=tag)
    axes[2].set(xlabel="实测 KV 总量（token）",ylabel="纯 Decode 稳态中位数（ms）",title="均匀上下文 · FLASH_ATTN")
    axes[2].legend()
    save(fig,out,"kv_skew_analysis.png")


def dense_training(archive, cloud):
    train={k:v for k,v in archive.items() if k not in HOLDOUT}
    roots = {"dense8192":["warm/*","matrix/*","repeat/*"], "dense2048":["warm2048/*","matrix/C-chunks-*"],
             "refine8192":["refine-warm/*","refine/*"]}
    for service, globs in roots.items():
        files=[p for pattern in globs for p in cloud.glob(pattern+"/iterations.jsonl")
               if not (service=="dense8192" and p.parent.name.startswith("C-chunks-"))]
        if not files: raise ValueError(f"{service} 缺少校准 trace")
        train[service]=calibration(cloud, service, files)
    return train


def chunk_slope(cloud):
    chunk_file,=(cloud/"matrix").glob("C-chunks-*/summary.json")
    chunks=json.loads(chunk_file.read_text())["prefill_steps"]
    starts=[r["prefill_chunks"][0]["start"] for r in chunks]
    if starts!=[0,2048,4096,6144]: raise ValueError("固定续块微基准缺失")
    return float(np.polyfit(starts,[r["step_duration_ms"] for r in chunks],1)[0]/2048)


def collect(out, cloud, archive_root, dense_only=False):
    out.mkdir(parents=True, exist_ok=True)
    archive,_=load_archive(archive_root)
    train = dense_training(archive, cloud)
    dense,diag=fit_baseline(train)
    raw_fit={"dense":dense.explain_coefficients()}
    slope = chunk_slope(cloud)
    calibrate(dense,"prefill_or_mixed",train.values(),"prefill_attn_area",slope,adjustment=("kv_tokens_sum",2048))
    records=micro_rows(cloud)
    dense.save(out/"qwen3_32b.json")
    dense=CostModel.load(out/"qwen3_32b.json")
    holdouts={**{k:archive[k] for k in HOLDOUT}, **{f"trimodal-{b}":tagged(cloud/f"valid{b}/iterations.jsonl")
              for b in (8192,2048)}}
    evidence=dict(train_steps={k:len(list(valid_steps(t))) for k,t in train.items()},
                  models={"dense":dense.explain_coefficients()}, unconstrained_by_micro=raw_fit,
                  chunk_slope_ms_per_pair=slope, dense_selection=diag, validation={}, worst={})
    if not dense_only:
        hybrid_micro=calibration(cloud,"hybrid32768",[*cloud.glob("hybrid32768-warm/*/iterations.jsonl"),
                                                     *cloud.glob("hybrid32768-matrix/*/iterations.jsonl")])
        hybrid_train=tagged(cloud/"hybrid-mixed/iterations.jsonl")
        hybrid=CostModel(architecture="hybrid").fit(hybrid_micro,hybrid_train)
        lengths=[r for r in records if r["series"]=="hybrid-matrix" and r["requests"]==16]
        if len(lengths)!=3: raise ValueError("4B 固定 B=16 的长度对照不完整")
        kv_slope=float(np.polyfit([r["kv_sum_median"] for r in lengths],[r["median_ms"] for r in lengths],1)[0])
        calibrate(hybrid,"pure_decode",[hybrid_micro,hybrid_train],"kv_tokens_sum",kv_slope)
        hybrid.save(out/"qwen35_4b.json")
        hybrid=CostModel.load(out/"qwen35_4b.json")
        evidence["models"]["hybrid"]=hybrid.explain_coefficients()
        evidence["hybrid_train_steps"]=[len(list(valid_steps(t))) for t in (hybrid_micro,hybrid_train)]
        evidence["hybrid_B16_slope"]=kv_slope
        holdouts["hybrid-trimodal"]=tagged(cloud/"hybrid-trimodal/iterations.jsonl")
    fig,axes=plt.subplots(2,2,figsize=(11,8.2),layout="constrained")
    for name,trace in holdouts.items():
        model=hybrid if name.startswith("hybrid") else dense
        evidence["validation"][name]=evaluate(model,trace)
        valid=list(valid_steps(trace))
        pred=np.array(model.predict_trace(valid))
        actual=np.array([r["step_duration_ms"] for r in valid])
        ape=100*abs(pred-actual)/actual
        details=[]
        for row,t_hat,err in zip(valid,pred,ape,strict=True):
            f=features(row)
            details.append(dict(step=row["step_id"],actual_ms=row["step_duration_ms"],predicted_ms=t_hat,ape_pct=err,
                          decode=row["num_decode_tokens"],prefill=row["num_prefill_tokens"],kv_sum=row["kv_tokens_sum"],
                          kv_max=row["kv_tokens_max"],area=f["prefill_attn_area"],estimated_area=f["area_estimated"],
                          padded=f["padded_tokens"],mode=f["graph_mode"],recomputed=row.get("recomputed_tokens"),
                          preemptions=len(row["preempted_reqs"]),schedule_ms=row["schedule_ms"]))
        evidence["worst"][name]=sorted(details,key=lambda r:r["ape_pct"],reverse=True)[:3]
        with (out/("predictions_"+name.replace("/","_")+".jsonl")).open("w") as stream:
            for d in details: write_row(stream,d)
        if name.startswith("trimodal-"):
            col=int(name.endswith("2048")); mask=np.array([r["num_prefill_tokens"]>0 for r in valid])
            for typ,sel in (("纯 Decode",~mask),("含 Prefill",mask)):
                axes[0,col].scatter(actual[sel],pred[sel],s=10,alpha=.45,label=typ)
            lo=min(actual.min(),pred.min()); hi=max(actual.max(),pred.max())
            axes[0,col].plot([lo,hi],[lo,hi],"k--",lw=1)
            axes[0,col].set(xscale="log",yscale="log",xlabel="实测步耗时（ms）",ylabel="预测步耗时（ms）",
                            title="Qwen3-32B · "+name.split("-")[1]+"/64")
            axes[0,col].legend()
            axes[1,col].hist(100*(pred-actual)/actual,bins=50,color="#30689c")
            axes[1,col].axvline(0,color="black",lw=1)
            axes[1,col].set(xlabel="有符号相对误差（%）",ylabel="迭代步数")
    save(fig,out,"qwen3_32b_validation.png")
    micro_plots(records,out)
    if dense_only:
        dump(out/"dense_evidence.json",evidence)
        return
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),layout="constrained")
    for series,label in (("matrix","Qwen3-32B"),("hybrid-matrix","Qwen3.5-4B")):
        src=[r for r in records if r["series"]==series]
        for ax,sub,key,xlab in [(axes[0],[r for r in src if r["case"].startswith(("B-16x","H-16x"))],"kv_sum_median","实测 KV 总量（token）"),
                                 (axes[1],[r for r in src if r["case"].startswith("B-b")],"requests","活动序列数 B")]:
            sub.sort(key=lambda r:r[key])
            ax.plot([r[key] for r in sub],[r["median_ms"] for r in sub],"-o",label=label)
            ax.set(xlabel=xlab,ylabel="纯 Decode 稳态中位数（ms）")
    axes[0].set_title("固定 B=16，改变上下文长度"); axes[1].set_title("固定 L=256，改变并发")
    for ax in axes: ax.legend()
    save(fig,out,"hybrid_vs_dense_comparison.png")
    dump(out/"stage3_evidence.json",evidence)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--cloud",type=Path)
    ap.add_argument("--archive",type=Path,default=ARCHIVE)
    ap.add_argument("--dense-only", action="store_true", help="独立复核本地已回传的 32B 数据")
    args=ap.parse_args()
    collect(args.out,args.cloud or args.out/"cloud",args.archive,args.dense_only)
