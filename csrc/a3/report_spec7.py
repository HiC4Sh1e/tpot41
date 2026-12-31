"""Audit all five runs against the same serial reference for each prompt."""
import ast
import hashlib
import json
import os
import statistics
from pathlib import Path

root = Path(os.getenv("K7_RESULTS", "a3_runtime/results"))
report = dict(model="DeepSeek-V4.1-Flash-1214", tp_size=8,
              draft_width=7, measured_tokens=128, warmups=1, rounds=5,
              metric="decode ms/token after first token", samples={})
for path in sorted((root/"ax1229").glob("ax[0-7].json")):
    name = path.stem
    ids = json.loads(path.read_text())
    sample = dict(length=len(ids), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), stages={})
    report["samples"][name] = sample
    old = path.with_suffix(".log")
    reference = None
    if old.exists():
        lines = old.read_text(errors="replace").splitlines()
        tokens = [ast.literal_eval(l[4:]) for l in lines if l.startswith("ids [")]
        steps = [ast.literal_eval(l.split("commits ")[-1]) for l in lines if l.startswith("DSpark K=7")]
        if tokens and steps:
            reference = tokens[0], steps[0]
            sample["historical_ms"] = float(next(l.split()[-1] for l in lines if l.startswith("decode ms/token ")))
    for stage in ("pre","draft","resident","tp","graph","attfix","att2","both","fabric8","journal8","native8","shard8","commit8","seed8","vs8","rotate7","mark7","proj7","bridge7","anchor7","head7","bank7","full7","out7","hc7","span7","epi7","shared7","pick7","layer7","chain7","ring8","combo7","balance7","overlap7"):
        log = root/"batch7"/f"{name}-{stage}.log"
        if not log.exists() and name == "ax3":
            log = root/f"k7{stage}.log"
        if not log.exists():
            continue
        lines = log.read_text(errors="replace").splitlines()
        if not any(l.startswith("K7 PASS ") for l in lines):
            continue
        outputs = [ast.literal_eval(l[4:]) for l in lines if l.startswith("ids [")]
        checks = [l for l in lines if l.startswith("K7 check ")]
        runs = [ast.literal_eval(l[l.index("{"):]) for l in checks]
        if reference is None:
            reference = outputs[0], runs[0]["commits"]
        c = reference[1]
        matched = (len(outputs)==7 and [int(l.split()[2]) for l in checks]==list(range(-1,6))
                   and sum(c)==128 and len(reference[0])==129
                   and all((out,r["commits"])==reference for out,r in zip(outputs,runs)))
        ms = [r["ms"] for r in runs[2:]]
        devices=next((l.split()[-1] for l in lines if l.startswith("K7 devices ")),None)
        sample["stages"][stage] = dict(devices=devices,matched=matched, serial_ms=runs[0]["ms"], commits=c,
            accepted=sum(c)-len(c), rate=(sum(c)-len(c))/(7*len(c)), times=ms, mean=statistics.mean(ms))
print(json.dumps(report,indent=2))
