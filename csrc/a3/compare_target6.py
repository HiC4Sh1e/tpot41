"""Compare every timed run to the original single-token greedy IDs."""
import ast
import sys

def outputs(path):
    with open(path) as f:
        for line in f:
            if line.startswith('case '):
                _,rep,prompt=line.split(' ',2)
                rep=int(rep)
            elif line.startswith('output ['):
                ids=ast.literal_eval(line[7:line.index(']')+1])
                if len(ids)==48:
                    yield prompt.strip(),rep,ids

def main(paths):
    ref={s:ids for s,r,ids in outputs(paths[0]) if r==-1}
    assert len(ref)==3
    failed=False
    for path in paths:
        seen=set()
        matches=0
        for s,r,ids in outputs(path):
            if r<=0:
                continue
            assert (s,r) not in seen and r<=3
            seen.add((s,r))
            if ids!=ref[s]:
                i=next(j for j,(a,b) in enumerate(zip(ids,ref[s])) if a!=b)
                print(path,s,r,'first difference (zero-based)',i,ref[s][i],ids[i])
            else:
                matches+=1
        print(path,matches,'matched out of',len(seen),'completed, expected 9')
        failed |= matches!=9
    return int(failed)

if __name__=='__main__':
    sys.exit(main(sys.argv[1:]))
