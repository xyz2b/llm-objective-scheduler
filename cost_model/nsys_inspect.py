"""在 Nsight 导出的 SQLite 中列出活跃 kernel、NVTX 步型和启动顺序。"""
import sqlite3
import sys
from collections import Counter
from pathlib import Path


def inspect(path):
    con=sqlite3.connect(f"file:{path}?mode=ro",uri=True)
    names=dict(con.execute("select id,value from StringIds"))
    tables=[r[0] for r in con.execute("select name from sqlite_master where type='table'")]
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise ValueError(f"{path.name} 缺少 GPU kernel 活动记录")
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL","NVTX_EVENTS","TARGET_INFO_SESSION_START_TIME",
                  "CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_MEMCPY","CUPTI_ACTIVITY_KIND_MEMSET"):
        if table in tables:
            print(table,[r[1] for r in con.execute(f"pragma table_info({table})")])
    rows=list(con.execute("select start,end,shortName,demangledName,correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start"))
    totals=Counter(); counts=Counter()
    for start,end,short,full,corr in rows:
        name=names[short]; totals[name]+=end-start; counts[name]+=1
    print("kernel 数",len(rows),"覆盖 ms",(rows[-1][1]-rows[0][0])/1e6)
    for n,v in totals.most_common(): print(counts[n],round(v/1e6,4),n)
    print("NVTX",[(t or names.get(s),start,end) for t,s,start,end in con.execute(
        "select text,textId,start,end from NVTX_EVENTS where end is not null order by start") if 'execute_context' in str(t or names.get(s))][:20])
    print("首 22 kernel",[(names[r[2]][:110],r[4]) for r in rows[:22]])
    print("末 14 kernel",[(names[r[2]][:110],r[4]) for r in rows[-14:]])
    con.close()


if __name__=="__main__":
    for file in sys.argv[1:]:
        inspect(Path(file))
