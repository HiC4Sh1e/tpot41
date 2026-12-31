"""Combine independent TP8 runs only when prompt bytes and references agree."""
import json
from pathlib import Path
import subprocess
import sys
import os
import statistics

def collect(roots):
    records={}
    prompts={}
    for root in roots:
        path=Path(root)
        env=dict(os.environ,K7_RESULTS=str(path))
        report=json.loads(subprocess.check_output([sys.executable,str(Path(__file__).with_name('report_spec7.py'))],env=env))
        for name,sample in report["samples"].items():
            if prompts.setdefault(name,sample["sha256"])!=sample["sha256"]:
                raise ValueError("changed prompt "+name)
            for stage,row in sample["stages"].items():
                if not row["matched"] or len(row["times"])!=5:
                    raise ValueError(f"{name}/{stage} failed")
                group=records.setdefault(stage,{})
                if name in group:
                    raise ValueError(f"{name}/{stage} duplicated")
                group[name]=row
    return records

if __name__=="__main__":
    for stage,rows in collect(sys.argv[1:]).items():
        n=sum(len(r["commits"]) for r in rows.values())
        a=sum(r["accepted"] for r in rows.values())
        ms=statistics.mean(t for r in rows.values() for t in r["times"])
        print(stage,len(rows),round(ms,4),f"{a/(7*n):.3%}",*(f"{k}={r['mean']:.3f}" for k,r in sorted(rows.items())))
