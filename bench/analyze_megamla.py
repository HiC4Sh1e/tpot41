"""Analyze paired trials. Usage: python bench/analyze_megamla.py OUT JOB1 [JOB2 ...]"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]

def summarize(job):
    events=read(job/"observations.jsonl")
    if not events or events[-1]["event"] != "complete":
        raise ValueError(f"{job}: incomplete run")
    expected={(t["pos"],t["mode"]) for t in events if t["event"]=="trace"}
    if not expected or any(t["bad_ranks"] for t in events if t["event"]=="trace"):
        raise ValueError(f"{job}: missing or failed correctness checks")
    traces=defaultdict(dict)
    for r in range(8):
        for t in read(job/f"trace-{r}.jsonl"):
            assert r not in traces[t["pos"],t["mode"]]
            traces[t["pos"],t["mode"]][r]=t
    assert traces.keys()==expected
    print(job.name,"complete")
    for (pos,mode),ranks in traces.items():
        assert len(ranks)==8
        assert not any(t["errors"] for t in ranks.values()), (pos,mode)
        for key in [f"index{i}" for i in (2,8,14,20,24,28,32,36)]+["candidates"]:
            required=range(1,8,2) if key=="candidates" and mode in ("pair","late","wide") else range(8)
            assert len({ranks[r]["hashes"][key] for r in required})==1, (pos,mode,key)
        print("PASS",pos,mode,"all ranks")
    samples=defaultdict(dict)
    hashes={}
    seen=set()
    prompts={t["length"]:t["anchor"] for t in events if t["event"]=="prompt"}
    for row in events:
        if row["event"]!="sample": continue
        n,r,mode=row["length"],row["rep"],row["mode"]
        assert (n,r,mode) not in seen
        seen.add((n,r,mode))
        with np.load(job/f"{n}-{r}-{mode}.npz",allow_pickle=False) as f:
            pk=f["packets"]
            dt=f["latency_ms"]
        assert abs(float(dt.sum())-row["ms"])<1e-5
        assert np.all(dt>0) and len(dt)==row["steps"]==len(pk)
        assert pk.shape==(len(dt),10)
        assert row["mismatches"]==0
        ctrl=pk[:,:2].copy().view("<i4")[:,:3]
        assert np.all(ctrl[:,0]==1024+n+np.cumsum(ctrl[:,1]))
        assert np.all(ctrl[:,1]==1+ctrl[:,2])
        assert np.all((ctrl[:,1]>=1)&(ctrl[:,1]<=6))
        assert abs(float(ctrl[:,2].mean()/5)-row["accept"])<1e-8
        seq=np.array([x for p,k in zip(pk,ctrl[:,1]) for x in p[4:4+k]],dtype="<i4")
        assert seq.size==row["tokens"] and hashlib.sha256(seq.tobytes()).hexdigest()==row["digest"]
        assert abs(float(dt.sum()/seq.size)-row["tpot"])<1e-8
        # Ignore padding in the output control packet. Compare all six predictions.
        digest=hashlib.sha256(np.concatenate([ctrl.astype("<i8"),pk[:,4:]],axis=1).tobytes()).digest()
        assert hashes.setdefault((n,r),digest)==digest
        if n not in prompts:
            assert row["pattern_ok"] is None
            print("short",mode,len(pk),"steps",seq.size,"tokens",round(row["tpot"],6),"ms/token",
                  "accept[0..5]",np.bincount(ctrl[:,2],minlength=6).tolist())
            continue
        # DeepSeek-V4.1-Flash-1017: the prefill predicts "A", then the
        # repeating token IDs below are " B", " C", " D", " A".
        assert prompts[n]==35 and np.array_equal(seq,np.resize([406,345,420,334],len(seq)))
        assert not row["eos"] and row["pattern_ok"], (n,r,mode)
        samples[n,mode][r]=(dt,seq.size,ctrl[:,2].sum(),int(row["pattern_ok"]),int(row["eos"]))
    assert {(1024+n,mode) for n,r,mode in seen if mode!="tp8"}==expected
    assert {n for n,mode in samples}==prompts.keys()
    for n,r,mode in seen:
        assert (n,r,"tp8") in seen
    for (n,mode),data in samples.items():
        rng=np.random.default_rng(41)
        base=samples[n,"tp8"]
        assert data.keys()==base.keys()==set(range(len(base)))
        order=sorted(data)
        steps=np.concatenate([data[i][0] for i in order])
        tokens=sum(data[i][1] for i in order)
        accept=sum(data[i][2] for i in order)/(steps.size*5)
        a=np.array([base[i][0].sum() for i in order])
        b=np.array([data[i][0].sum() for i in order])
        idx=rng.integers(len(order),size=(10000,len(order)))
        delta=(b[idx].sum(1)/a[idx].sum(1)-1)*100
        lo,hi=np.percentile(delta,[2.5,97.5])
        # Use the same bootstrap draws for both comparisons. The packet
        # checks above guarantee identical denominators within each trial.
        old_mode = {"l2wide":"l2", "wide":"pair"}.get(mode)
        extras = dict(v1_mode="",vs_v1_pct="",vs_v1_us_per_step="",faster_than_v1="",
                      vs_v1_ci_low="",vs_v1_ci_high="")
        if old_mode and (n, old_mode) in samples:
            old = samples[n, old_mode]
            assert data.keys()==old.keys()
            old_ms = np.array([old[i][0].sum() for i in order])
            gain = (b[idx].sum(1)/old_ms[idx].sum(1)-1)*100
            low, high = np.percentile(gain, [2.5, 97.5])
            extras.update(v1_mode=old_mode,
                          vs_v1_pct=round(100*(b.sum()/old_ms.sum()-1),3),
                          vs_v1_us_per_step=round(1000*(b.sum()-old_ms.sum())/steps.size,3),
                          faster_than_v1=int((b<old_ms).sum()),
                          vs_v1_ci_low=round(low,3),vs_v1_ci_high=round(high,3))
            if mode=="l2wide" and any(r["event"]=="gate" for r in events):
                gate=next(r for r in events if r["event"]=="gate")
                assert gate["wins"]==extras["faster_than_v1"] and gate["reps"]==len(order)
                assert gate["passed"] and gate["wins"]*4>=len(order)*3 and b.sum()<old_ms.sum()
        label=job.parent.name+"/l2" if job.name=="l2" else job.name
        yield dict(job=label,length=n,mode=mode,reps=len(order),rounds=steps.size,
                   tokens=tokens,accept_pct=round(accept*100,3),step_ms=round(steps.mean(),5),
                   tpot_ms=round(steps.sum()/tokens,6),tps=round(tokens*1000/steps.sum(),2),
                   step_p50=round(float(np.median(steps)),5),step_p95=round(float(np.percentile(steps,95)),5),
                   step_p99=round(float(np.percentile(steps,99)),5),
                   tpot_delta_pct=round(100*(b.sum()/a.sum()-1),3),
                   step_delta_us=round(1000*(b.sum()-a.sum())/steps.size,3),
                   slower_reps=int((b>a).sum()),
                   ci_low=round(lo,3),ci_high=round(hi,3),pattern_pass=sum(data[i][3] for i in order),
                   eos_cases=sum(data[i][4] for i in order), **extras)

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled for result validation")
    out=Path(sys.argv[1])
    rows=[row for job in sys.argv[2:] for row in summarize(Path(job))]
    with out.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
