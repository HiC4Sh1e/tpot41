"""Compare K5 packet boundaries and token IDs against a full-K baseline log."""
import argparse
import ast
from itertools import accumulate
from pathlib import Path
from statistics import mean
from parity_result import summarize_lines

def read(path, repeats):
    lines=Path(path).read_text(errors="replace").splitlines()
    summarize_lines(path,"",lines,repeats)
    has_tail=any(line.startswith("TP8 tail exact ") for line in lines)
    traces={}
    refs={}
    times=[]
    for line in lines:
        if line.startswith("case "):
            _,rep,prompt=line.split(maxsplit=2)
            rep=int(rep)
            tokens=commits=None
            states=[]
            tail=[]
        elif line.startswith("TP8 tail exact "):
            if rep!=0:
                raise ValueError("tail reference enabled in timed path")
            tail.append(int(line.split()[-1]))
        elif line.startswith("state verified through "):
            if rep!=0:
                raise ValueError((path,prompt,rep,"unexpected state probe"))
            states.append(int(line.split()[-1]))
        elif line.startswith("output ["):
            tokens=tuple(ast.literal_eval(line[7:line.index("]")+1]))
        elif line.startswith("decode ms/token "):
            if len(tokens)!=48:
                raise ValueError((path,prompt,rep,"output length"))
            if rep<0:
                refs[prompt]=tokens
            elif rep>0:
                times.append(float(line.split()[2]))
        elif line.startswith("DSpark K=5 steps "):
            commits=tuple(ast.literal_eval(line.split(" commits ")[1]))
            if len(commits)!=int(line.split()[3]) or sum(commits)!=47 or not all(1<=n<=6 for n in commits):
                raise ValueError(line)
        elif line.startswith("verified "):
            if not commits or refs[prompt]!=tokens:
                raise ValueError((path,prompt,rep,"greedy"))
            if rep==0:
                # BOS plus the fixed, tokenized short prompts in bench_verify6.
                starts={"中国的首都是":4, "The capital of France is":6,
                        "def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return":21}
                expected=list(accumulate(commits,initial=starts[ast.literal_eval(prompt)]))[1:]
                if has_tail and tail!=[starts[ast.literal_eval(prompt)]]+expected[:-1]:
                    raise ValueError((path,prompt,"incomplete TP8 score checks"))
                if states!=expected:
                    raise ValueError((path,prompt,"missing or misplaced KV checks",states,expected))
            trace=(tokens,commits)
            if traces.setdefault(prompt,trace)!=trace:
                raise ValueError((path,prompt,rep,"non-deterministic acceptance"))
    if traces.keys()!=refs.keys() or len(times)!=3*repeats:
        raise ValueError(path)
    return traces,mean(times)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("baseline")
    p.add_argument("runs",nargs="+")
    args=p.parse_args()
    base,t=read(args.baseline,args.repeats)
    for path in args.runs:
        traces,current=read(path,args.repeats)
        if traces.keys()!=base.keys():
            raise ValueError((path,"prompt set"))
        for prompt,pair in traces.items():
            for key,a,b in zip(("tokens","commits"),base[prompt],pair):
                if a!=b:
                    i=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
                    raise ValueError((path,prompt,key,i,a[i],b[i]))
        print("identical tokens and acceptance",f"delta={100*(current/t-1):+.2f}%")

if __name__=="__main__":
    main()

