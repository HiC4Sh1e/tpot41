"""Audit a single code-context K5 run including the checked replay and every timed repeat."""
import argparse
import ast
from decimal import Decimal
from pathlib import Path
from statistics import mean


def audit(path, prefix, tokens, repeats, require_tp_tail=False, require_clocks=False):
    return audit_lines(path.read_text(errors="replace").splitlines(), prefix, tokens, repeats,
                       require_tp_tail, require_clocks)


def audit_lines(lines, prefix, tokens, repeats, require_tp_tail, require_clocks, short=False):
    expected = list(range(-1, repeats+1))
    through, times = [], []
    reference = trace = None
    current = None
    size = prefix if short else None
    graph = False
    checks = []
    experts_enabled = False
    expert_ticks = []
    worker_epochs = []
    clocks = []
    tail_clocks = []
    tail_tp = False
    for line in lines:
        if line.startswith("K5 graph kernels per rank "):
            counts = ast.literal_eval(line[line.index("{"):])
            split={0:5, **{r:4 if r<4 else 2 if r<8 else 1 for r in range(1,16)}}
            experts={0:5, **{r:4 if r<8 else 1 for r in range(1,16)}}
            if counts not in (split,experts) and not any(counts == {rank: n if rank else 5 for rank in range(8)} for n in (3,4)):
                raise ValueError("unexpected K5 graph layout")
            experts_enabled = counts == experts
            graph = True
            tail_tp |= counts[1] == 4
        elif line.startswith("TP8 tail exact "):
            checks.append(int(line.split()[-1]))
        elif line.startswith("tail lane ticks "):
            tail_clocks.append(list(map(int,line.split()[3:])))
        elif line.startswith("expert lane ticks "):
            expert_ticks.append(list(map(int,line.split()[3:])))
        elif line.startswith("MoE16 completed epochs ") and current is not None and current>=0:
            group=ast.literal_eval(line[line.index("["):])
            if len(group)!=16 or len(set(group))!=1 or group[0]<=0 or group[0]%120:
                raise ValueError("invalid MoE16 completion")
            worker_epochs.append(group[0])
        elif line.startswith("target lane ticks "):
            clocks.append(list(map(int,line.split()[3:])))
        elif line.startswith("code prefix length "):
            size = int(line.split()[-1])
        elif line.startswith("case "):
            if size != prefix or current is not None or not expected:
                raise ValueError((size, current, line))
            current = int(line.split()[1])
            if current != expected.pop(0):
                raise ValueError(line)
            ids = commits = latency = None
        elif line.startswith("state verified through "):
            if current != 0:
                raise ValueError(line)
            through.append(int(line.split()[-1]))
        elif line.startswith("decode ms/token "):
            latency = Decimal(line.split()[-1])
        elif line.startswith(("output [", "ids [")):
            ids = ast.literal_eval(line[line.index("["):line.index("]")+1])
            if current == -1 and len(ids) == tokens:
                reference = ids
                current = None
        elif line.startswith("DSpark K=5 steps "):
            commits = ast.literal_eval(line.split(" commits ")[1])
            if (len(commits) != int(line.split()[3]) or sum(commits) != tokens-1
                    or not all(1 <= n <= 6 for n in commits)):
                raise ValueError(line)
        elif line.startswith("verified "):
            if (current != int(line.split()[1]) or int(line.split()[2]) != tokens
                    or ids != reference or not commits or not latency):
                raise ValueError((current, line))
            if current == 0:
                from itertools import accumulate
                trace = commits
                if through != list(accumulate(trace,initial=prefix))[1:]:
                    raise ValueError("missing checked state")
            elif trace != commits:
                raise ValueError("different acceptance boundaries")
            else:
                times.append(latency)
            current = None
    if not graph or expected or current is not None or len(times) != repeats or not trace:
        raise ValueError("incomplete run")
    starts = [prefix]+through[:-1]
    if checks or require_tp_tail:
        if not tail_tp or checks != starts:
            raise ValueError("TP8 score check coverage")
        print("TP8 tail exact steps",len(checks))
    if tail_clocks or (require_clocks and tail_tp):
        if not tail_tp or [r[0] for r in tail_clocks] != starts or any(
                len(r)!=9 or min(r[1:])<0 or not sum(r[1:]) for r in tail_clocks):
            raise ValueError("tail clock probe coverage")
        totals = [sum(c) for c in list(zip(*tail_clocks))[1:]]
        labels = "head+first select1 next2 next3 next4 next5 embed+hash lookup".split()
        print("Tail AIV0 interval shares",dict(zip(labels,[round(100*x/sum(totals),2) for x in totals])))
    if clocks or require_clocks:
        if [row[0] for row in clocks] != starts or any(len(row)!=8 or min(row[1:])<0 or not sum(row[1:]) for row in clocks):
            raise ValueError("clock probe coverage")
        sums = [sum(col) for col in list(zip(*clocks))[1:]]
        labels = "MoE+HC joint cache attention fold route fence".split()
        print("Target AIV0 interval shares",dict(zip(labels,[round(100*x/sum(sums),2) for x in sums])))
    if experts_enabled:
        if len(worker_epochs)!=repeats+1 or any(b-a!=120*len(trace) for a,b in zip(worker_epochs,worker_epochs[1:])):
            raise ValueError(("incomplete MoE16 worker participation",worker_epochs))
        print("MoE16 epochs",worker_epochs)
    if expert_ticks:
        if [r[0] for r in expert_ticks]!=starts or any(len(r)!=8 or min(r[1:])<0 or not sum(r[1:]) for r in expert_ticks):
            raise ValueError("expert clock probe coverage")
        ticks=[sum(c) for c in list(zip(*expert_ticks))[1:]]
        labels="setup input+plan gate+up exchange down retire merge".split()
        print("Expert AIV0 interval shares",dict(zip(labels,[round(100*x/sum(ticks),2) for x in ticks])))
    tau = (tokens-1)/len(trace)
    print(f"{prefix}+{tokens} steps={len(trace)} tau={tau:.4f} accepted/step={tau-1:.4f}")
    print(f"TPOT={mean(times):.3f} ms/token repeats={list(map(float,times))} mean step={mean(times)*(tokens-1)/len(trace):.3f} ms")


    return reference, trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("--prefix",type=int,default=16384)
    parser.add_argument("--tokens",type=int,default=1000)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--compare-kv",action="store_true",help="require committed 40-layer KV traces in both logs")
    parser.add_argument("--reference-repeats",type=int)
    parser.add_argument("--require-tp-tail",action="store_true")
    parser.add_argument("--require-clocks",action="store_true")
    args = parser.parse_args()
    if args.compare_kv and not args.reference:
        parser.error("--compare-kv requires --reference")
    result = audit(args.path,args.prefix,args.tokens,args.repeats,args.require_tp_tail,args.require_clocks)
    if args.reference:
        def prefix_hash(path):
            hashes=[line.split()[-1] for line in path.read_text(errors="replace").splitlines()
                    if line.startswith("prefix sha256 ")]
            if not hashes:
                return None
            if len(hashes)!=1 or len(hashes[0])!=64:
                raise ValueError(("invalid prefix digest",path))
            return bytes.fromhex(hashes[0])

        digest=prefix_hash(args.path)
        if digest!=prefix_hash(args.reference):
            raise ValueError("different input prefix or missing prefix digest")
        if digest:
            print("identical input prefix",digest.hex())
        other = audit(args.reference,args.prefix,args.tokens,args.reference_repeats or args.repeats)
        for label, a, b in zip(("token","commit"),result,other):
            if a != b:
                i = next((i for i,(x,y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))
                raise ValueError((label,i,a[i:i+1],b[i:i+1]))
        print("identical output tokens and commit boundaries")
        if args.compare_kv:
            if not digest:
                raise ValueError("missing input digest")
            def read_rows(path):
                rows=[line.split()[2:] for line in path.read_text(errors="replace").splitlines()
                      if line.startswith("kv sha256 ")]
                if len(rows)!=len(result[1]):
                    raise ValueError(("KV step count",path,len(rows)))
                pos=args.prefix
                for row,count in zip(rows,result[1]):
                    if row[:2]!=[str(pos),str(count)] or len(row)!=42:
                        raise ValueError(("invalid KV step",path,pos))
                    for layer,h in enumerate(row[2:]):
                        value=bytes.fromhex(h)
                        if len(value)!=32:
                            raise ValueError(("invalid KV digest",path,pos,layer))
                        yield pos,layer,value
                    pos+=count
            for a,b in zip(read_rows(args.path),read_rows(args.reference)):
                if a!=b:
                    raise ValueError(("different committed KV",a[0],a[1]))
            print("identical committed KV at all 40 layers")
