"""Compare clean TP8, wide (V2), and V3 trials, checking every result packet."""
import csv
from pathlib import Path
import sys
import numpy as np
from analyze_megamla import read, summarize


def compare(job):
    # summarize also checks all eight traces and checks parity of predictions
    # including uncommitted suffixes. No raw profiling data in this comparison.
    samples = list(summarize(job))
    events = read(job/"observations.jsonl")
    if any(e["event"]=="ticks" for e in events):
        raise ValueError("use an uninstrumented run for comparison")
    for n in sorted({r["length"] for r in samples}):
        metrics = {r["mode"]:r for r in samples if r["length"]==n}
        rows = [e for e in events if e["event"]=="sample" and e["length"]==n]
        reps = sorted({r["rep"] for r in rows})
        assert set(metrics)>={"wide","tp8"}
        assert len(reps)>=2
        orders = [[r["mode"] for r in rows if r["rep"]==rep] for rep in reps]
        assert all(order==orders[0][::(-1 if j%2 else 1)] for j,order in enumerate(orders))
        trials = {(r["rep"],r["mode"]):r for r in rows}
        elapsed = {m:np.array([trials[i,m]["ms"] for i in reps]) for m in metrics}
        rng = np.random.default_rng(41)
        boot = rng.integers(len(reps),size=(10000,len(reps)))
        for name,metric in metrics.items():
            if name in ("tp8","wide"):
                continue
            b=elapsed[name]
            result=dict(job=job.name,length=n,mode=name,reps=len(reps),rounds=metric["rounds"],
                        tokens=metric["tokens"],accept_pct=metric["accept_pct"],
                        tpot_ms=metric["tpot_ms"],tps=metric["tps"],step_p95=metric["step_p95"],
                        step_p99=metric["step_p99"])
            for base in ("tp8","wide"):
                a=elapsed[base]
                changes=(b[boot].sum(1)/a[boot].sum(1)-1)*100
                lo,hi=np.percentile(changes,[2.5,97.5])
                stats=dict(tpot=metrics[base]["tpot_ms"],delta_pct=100*(b.sum()/a.sum()-1),
                           ci_low=lo,ci_high=hi,wins=int((b<a).sum()),
                           delta_step_us=1000*(b.sum()-a.sum())/metric["rounds"],
                           forward_pct=100*(b[::2].sum()/a[::2].sum()-1),
                           reverse_pct=100*(b[1::2].sum()/a[1::2].sum()-1))
                result.update({base+"_"+k:round(v,6) for k,v in stats.items()})
            yield result


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions are required")
    records=[v for path in sys.argv[2:] for v in compare(Path(path))]
    with Path(sys.argv[1]).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
