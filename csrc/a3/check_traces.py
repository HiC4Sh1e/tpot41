"""Compare two completed Stream traces, including rejected predictions."""
import ast
from pathlib import Path
import re
import sys


def trace(path):
    lines=Path(path).read_text().splitlines()
    drafts=[line for line in lines if line.startswith('draft ')]
    outputs=[ast.literal_eval(re.match(r'output (\[.*?\])',line)[1])
             for line in lines if line.startswith('output ')]
    assert any(line.startswith('decode ms/token ') for line in lines),path
    assert drafts and len(outputs)==len(drafts)+1,path
    return drafts,outputs


if __name__=='__main__':
    a,b=map(trace,sys.argv[1:])
    for name,left,right in zip(('draft/target/accepted','outputs'),a,b):
        assert len(left)==len(right),(name,len(left),len(right))
        for step,(x,y) in enumerate(zip(left,right)):
            assert x==y,(name,step,x,y)
    print('Exact',len(a[0]),'DSpark blocks and',len(a[1][-1]),'tokens',a[1][-1])
