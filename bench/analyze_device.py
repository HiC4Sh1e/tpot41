"""Decode 8-rank MegaMLA on-chip clock samples in a separate profile build."""
import csv
from pathlib import Path
import sys
import numpy as np

LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
TP, MLA, LI = "TP8", "MLA", "LI"


def measurements(job, n, mode, rank):
    with np.load(job/f"ticks-{n}-{mode}-{rank}.npz", allow_pickle=False) as f:
        x = f["ticks"]
        elapsed = float(f["elapsed_us"])
        assert tuple(f["layers"]) == LAYERS
    assert x.shape[1:] == (8,64,16) and len(x) >= 16
    # Independently compare first-to-last same-core stamps with synchronized
    # host wall time. CANN's reg_base_impl on 3510 declares 1000 ticks/us.
    ratio = (int(x[-1,0,0,0])-int(x[0,0,0,0]))*len(x)/(len(x)-1)/elapsed
    if not 900 < ratio < 1100:
        raise ValueError(f"Unexpected counter rate {ratio} ticks/us on rank {rank}")
    role = TP if mode=="tp8" else LI if rank%2 else MLA
    k = np.arange(64)
    reduction = (k%4 == 0) if role==LI else ((k%2==0) & (k%16 < 8))
    # Each boundary uses the latest AIV in one rank. Never subtract absolute
    # timestamps across NPUs. Each subinterval has the same per-step origin.
    t = x.max(axis=2)
    start = x[...,0].min(axis=2)
    def dt(a,b):
        return (b-a).astype(float)/1000
    def span(a,b):
        return dt(t[...,a],t[...,b])
    r = {"total": dt(start,t[...,9]), "front":dt(start,t[...,1])}
    if role!=MLA:
        r["score"]=span(2 if role==LI else 1,3)
    r["select_or_q"]=span(3,4)
    if role!=TP:
        r["exchange"]=span(4,6)
    if role==MLA:
        # Wait loop only. Excludes mailbox setup and payload copy.
        lanes=x[:,:,:12,:]
        assert np.all(lanes[...,11]>=lanes[...,10]) and np.all(lanes[...,10]>0)
        r["index_poll"]=dt(lanes[...,10],lanes[...,11]).max(axis=2)
        r["o_group0"]=span(7,8)
    if role==LI:
        r["kv_publish"]=span(1,2)
        r["kv_materialize"]=span(6,7)
        r["kv_local_before_barrier"]=span(6,13)
        r["post_kv_reduce"]=span(7,9)
    else:
        r["gather_sfa"]=span(6 if role==MLA else 4,7)
        ready=x[:,:,reduction,12]
        assert np.all(ready>0)
        r["o_last_to_ready"]=dt(t[...,8 if role==MLA else 7],ready.max(axis=2))
        r["reduce_tail"]=dt(ready.max(axis=2),t[...,9])
        r["o_with_reduce"]=span(7,9)
    for stage,us in r.items():
        if np.min(us)<-0.5 or np.max(us)>3000:
            raise ValueError((mode,rank,stage,us.min(),us.max()))
    return role, ratio, r


def main(job):
    lengths=sorted({int(p.name.split("-")[1]) for p in job.glob("ticks-*.npz")})
    assert lengths
    rows=[]
    for n in lengths:
        for mode in sorted({p.name.split("-")[2] for p in job.glob(f"ticks-{n}-*.npz")}):
            data = [measurements(job,n,mode,r) for r in range(8)]
            print(n,mode,"ticks/us",round(min(d[1] for d in data),1),round(max(d[1] for d in data),1))
            for role in sorted({d[0] for d in data}):
                group = [d[2] for d in data if d[0]==role]
                for stage in group[0]:
                    values=np.stack([d[stage] for d in group])
                    for column in range(9):
                        v=values.sum(axis=2) if column==8 else values[:,:,column]
                        rows.append(dict(length=n,mode=mode,role=role,layer="all" if column==8 else LAYERS[column],
                                         stage=stage,observations=v.size,mean_us=round(float(v.mean()),4),
                                         p50_us=round(float(np.median(v)),4),
                                         p95_us=round(float(np.percentile(v,95)),4)))
    with (job/"device.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
