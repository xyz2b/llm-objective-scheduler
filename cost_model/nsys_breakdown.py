"""从 Nsight SQLite 和 observer 提取单步，以 GPU 时间区间并集对账。"""
import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from observer.schema import objects
from .stage3_analysis import dump, plt, save

LABELS = ("线性投影 GEMM", "Attention", "Norm / RoPE / 激活", "KV 写入", "LM Head / 采样", "调度 / 空闲")
COLORS = ("#305e92","#df893e","#4a997a","#9673a6","#aa525b","#a9b5bf")


def summarize(sqlite, observer, scene):
    db=sqlite3.connect(f"file:{sqlite}?mode=ro",uri=True)
    kernels=list(db.execute("""select k.start,k.end,s.value,f.value from CUPTI_ACTIVITY_KIND_KERNEL k
        join StringIds s on s.id=k.shortName join StringIds f on f.id=k.demangledName order by k.start"""))
    steps=list(db.execute("""select start,end,text from NVTX_EVENTS where text like 'execute_context_%' order by start"""))
    ends=[end for start,end,name,full in kernels if name=="_post_update_kernel"]
    if len(steps)!=len(ends): raise ValueError("NVTX 步型与 GPU 采样后更新边界不匹配")
    expected=("execute_context_0(0)_generation_1(1)", "execute_context_0(0)_generation_16(16)",
              "execute_context_1(4096)_generation_0(0)")[scene-1]
    windows=[(ends[i-1] if i else step[0],ends[i]) for i,step in enumerate(steps)
             if step[2]==expected and (scene==3 or 0<i<len(steps)-1)]
    if not windows: raise ValueError("采样中缺少完整目标步型")
    mid=median(b-a for a,b in windows)
    start,end=min(windows,key=lambda w:abs(w[1]-w[0]-mid))
    seq=[r for r in kernels if start <= r[0] and r[1] <= end]
    linear=[i for i,r in enumerate(seq) if r[2] in ("Kernel2","kernel")]
    if (len(linear)!=4*64+1 or sum("reshape_and_cache" in r[2] for r in seq)!=64 or
            sum("flash_fwd_splitkv_kernel"==r[2] for r in seq)!=64):
        raise ValueError("所选步的 64 层投影、Attention 或 KV 写入计数不符")
    head=linear[-1]
    final_norm=max(i for i,r in enumerate(seq[:head]) if "rms_norm" in r[2])
    activities=[]
    for i,(a,b,name,full) in enumerate(seq):
        if i>final_norm and name!="_post_update_kernel":
            cat=4
        elif "reshape_and_cache" in name:
            cat=3
        elif "flash_fwd" in name:
            cat=1
        elif name in ("Kernel2","kernel","splitKreduce_kernel"):
            if not any(key in full.lower() for key in ("gemm","gemv","splitkreduce","cutlass")):
                raise ValueError(f"无法确认矩阵核 {full}")
            cat=0
        elif "triton_" in name or (linear[0] < i < head and name.startswith(("elementwise","index_"))):
            cat=2
        elif (name.startswith(("_prepare","_combine","_apply","_compute","_gather","_post","elementwise",
                               "vectorized","index_"))):
            cat=5
        else:
            raise ValueError(f"未识别的 GPU 核 {name}")
        activities.append((a,b,cat,"kernel",name,full))
    for table in ("MEMCPY","MEMSET"):
        tab="CUPTI_ACTIVITY_KIND_"+table
        if db.execute("select 1 from sqlite_master where name=?",(tab,)).fetchone():
            for a,b in db.execute(f"select start,end from {tab} where end>? and start<?",(start,end)):
                activities.append((max(start,a),min(end,b),5,"memory",table,table))
    epoch,=db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()
    db.close()
    events=defaultdict(list)
    for a,b,cat,kind,*_ in activities:
        priority=cat if kind=="kernel" else 6
        events[a].append((priority,1)); events[b].append((priority,-1))
    events[start]; events[end]
    times=sorted(events)
    active=Counter(); exclusive=np.zeros(7); idle=overlap=0
    for a,b in zip(times,times[1:]):
        for priority,delta in events[a]: active[priority]+=delta
        keys=[k for k,v in active.items() if v]
        if keys:
            exclusive[min(keys)]+=b-a
            if sum(active.values())>1: overlap+=b-a
        else: idle+=b-a
    ns=exclusive[:6].copy(); ns[5]+=exclusive[6]+idle
    if int(ns.sum())!=end-start: raise ValueError("占比无法加总到单步时间")
    end_epoch=(epoch+end)*1e-9
    target=[r for r in objects(observer) if (r["num_prefill_tokens"],r["num_decode_reqs"])==
            ((4096,0) if scene==3 else (0,1 if scene==1 else 16))]
    match=min(target,key=lambda r:abs(r["ts_wall_s"]-end_epoch))
    if abs(match["ts_wall_s"]-end_epoch)>.04:
        raise ValueError("GPU 边界与 observer 完成时钟未对齐")
    return dict(scene=scene,nvtx=expected,candidate_steps=len(windows),start_ns=start,end_ns=end,
                span_ms=(end-start)/1e6,ms=(ns/1e6).tolist(),pct=(100*ns/ns.sum()).tolist(),
                gpu_idle_ms=idle/1e6,dispatch_gpu_ms=exclusive[5]/1e6,memory_only_ms=exclusive[6]/1e6,
                overlap_wall_ms=overlap/1e6,kernels=len(seq),projection_count=256,
                observer_step=match["step_id"],observer_ms=match["step_duration_ms"],
                observer_clock_delta_ms=1000*(match["ts_wall_s"]-end_epoch),
                kv_sum=match["kv_tokens_sum"],kv_max=match["kv_tokens_max"]),activities


def build(cloud,out):
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    with (out/"nsys_selected_intervals.csv").open("w",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(["scene","start_ns","end_ns","category","activity","short_name","demangled_name"])
        for i,case in enumerate(("B-single-4096","B-16x2048","C-cold-4096"),1):
            trace,=(cloud/"profile-work").glob(case+"-*/iterations.jsonl")
            info, intervals=summarize(cloud/f"nsys/scene.{i}.sqlite",trace,i)
            for a,b,c,kind,n,f in intervals:
                writer.writerow([i,a,b,LABELS[c],kind,n,f])
            results.append(info)
    dump(out/"nsys_breakdown.json",dict(categories=LABELS,steps=results))
    fig,ax=plt.subplots(figsize=(10.3,4),layout="constrained")
    y=np.arange(3);left=np.zeros(3)
    for j,label in enumerate(LABELS):
        vals=[r["pct"][j] for r in results]; ax.barh(y,vals,left=left,color=COLORS[j],label=label)
        for i,v in enumerate(vals):
            if v>=4: ax.text(left[i]+v/2,i,f"{v:.1f}%",ha="center",va="center",color="white",fontsize=10)
        left+=vals
    ax.set(yticks=y,yticklabels=[f"{s}\n{r['span_ms']:.2f} ms" for s,r in
           zip(("Decode B=1","Decode B=16","Prefill 4096"),results)],xlim=(0,100),xlabel="单轮迭代耗时占比（%）")
    ax.invert_yaxis();ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.19),frameon=False)
    save(fig,out,"nsys_breakdown.png")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cloud",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();build(a.cloud,a.out)
