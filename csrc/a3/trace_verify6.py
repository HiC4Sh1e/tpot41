"""Compare six-row intermediate tensors to the same six teacher-forced decode steps."""
import os
from engine import a3_stream as e
import torch,time
@torch.inference_mode()
def trace(m,args,ids):
    if os.getenv('TRACE_RING')=='1':
        ids=(ids*126)[:126]
        print('ring test pos',len(ids))
    m.start=time.monotonic()
    seq=[6127,303,4372,42257,320,1207]
    data=[]
    def record(tag,x):
        if active:data.append((tag,x.clone()))
        return x
    prep=m.prepare
    def pr(*a):
        record('h',a[1])
        out=prep(*a)
        for name,z in zip(('x','pre','post','comb'),out):record(name,z)
        return out
    m.prepare=pr
    moe=m.moe
    m.moe=lambda *a:record('moe',moe(*a))
    att=e.Attention.forward_prefill
    e.Attention.forward_prefill=lambda *a,**k:record('att',att(*a,**k))
    for size in (1,6):
        active=False
        m.hash.history.fill_(m.hash.pad)
        m.rings.zero_()
        m.bank.zero_()
        for i,(r,kv,_) in m.state.items():m.state[i]=(r,kv,None)
        print(m.forward(torch.tensor([ids]),0))
        active=True
        data=[]
        for j in range(0,6,size):
            print(m.forward(torch.tensor([seq[j:j+size]]),len(ids)+j))
        if size==1:ref=data
        else:
            assert len(data)==480 and len(ref)==6*len(data)
            for i,(tag,x) in enumerate(data):
                y=torch.cat([v for _,v in ref[i::len(data)]],1)
                assert x.shape==y.shape
                if not torch.equal(x,y):
                    raise AssertionError((i//12,tag,(x.float()-y.float()).abs().reshape(6,-1).amax(1).tolist()))
    print("trace matched",len(data),"tensors across 40 layers")
    m.prepare=prep
    m.moe=moe
    e.Attention.forward_prefill=att
if __name__=='__main__':
    e.generate=trace
    e.main()
