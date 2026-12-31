"""Short-context 16-device benchmark. Warm active experts, audit every timed route."""
import os
import torch
from engine.a3_resident import Resident,expand
from engine.a3_moe import ExpertGraphs
from engine.a3_stream import Stream,generate
from engine.a3_attention import configure
from argparse import Namespace


class Active(Resident):
    fp4=False
    def __init__(self,m):
        self.tables={}
        self.activations={}
        self.experts=self.mx=None
        self.model=m
        self.loaded=[set() for _ in range(40)]
        self.compare=False
        self.audit=None
        self.trace=torch.empty((40*32,6),device='npu:8',dtype=torch.long)
        for i in range(40):
            d=(i+8)%16
            self.tables[i]=(torch.device('npu',d),[None]*384)
            self.ensure(i,torch.tensor([0]))
            table=self.tables[i][1]
            table[1:]=[table[0]]*383

    def ensure(self,i,ids):
        dev,table=self.tables[i]
        missing=set(ids.flatten().tolist())-self.loaded[i]
        if not missing:
            return
        if len(self.loaded[i])+len(missing)>(144 if dev.index<8 else 320):
            raise RuntimeError(f'active expert budget exceeded on layer {i}')
        with torch.npu.device(dev):
            for e in missing:
                p,h=self.model.route(i,e)
                parts=[]
                for j,n,k in [(0,2*h,5120),(4,5120,h)]:
                    w=torch.empty(n,k,dtype=torch.int8)
                    s=torch.empty(n,k//32,dtype=torch.bfloat16)
                    for a in range(2 if not j else 1):
                        expand(p[j+2*a],p[j+2*a+1],w[a*h].data_ptr(),
                               s[a*h].data_ptr(),h*5120//32)
                    parts.append((w.to(dev),s.to(dev)))
                table[e]=parts
                self.loaded[i].add(e)
                if self.experts:
                    ptr=[t.data_ptr() for pair in parts for t in pair]
                    self.experts.ptr[i][e].copy_(torch.tensor(ptr,dtype=torch.long))

    def run(self,i,x,ids,weight,y):
        self.ensure(i,ids)
        return super().run(i,x,ids,weight,y)

    def verify(self):
        for i,row in zip(self.audit,self.trace[:len(self.audit)].tolist()):
            if set(row)-self.loaded[i]:
                raise RuntimeError(f'invalid measurement: missing expert on layer {i}')
        self.audit=None


class Checked(ExpertGraphs):
    def dispatch(self,i,x,ids,weights,packet=None):
        r=self.active
        if r.audit is None:
            r.ensure(i,ids)
        else:
            r.trace[len(r.audit)].copy_(ids.reshape(-1))
            r.audit.append(i)
        out=super().dispatch(i,x,ids,weights,packet)
        if r.compare:
            # Only during indexed warmup. Identical inputs, independent graphs.
            test=self.fast.dispatch(i,x,ids,weights,self.route_packet(x,ids,weights))
            a,b=out.cpu(),test.cpu()
            r.checked+=a.numel()
            if not torch.equal(a,b):
                r.diffs+=int((a!=b).sum())
                if i not in r.failed:
                    print('layer mismatch',i,int((a!=b).sum()),float((a.float()-b.float()).abs().max()))
                    r.failed.add(i)
        return out


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.npu.set_device(8)
    m=Stream('/model',24)
    m.graph_enabled=True
    r=m.resident=Active(m)
    try:
        r.experts=Checked(r,fused=True,exact_hc=True)
        r.experts.active=r
        modes=('base','indexed')
        if os.getenv('DIRECT_TEST')=='1':
            modes=('indexed','direct','hybrid')
            r.experts.enable_direct_tail(r)
        extended=os.getenv('EXTENDED_TEST')=='1'
        if extended:
            if not r.experts.fast:
                r.experts.enable_direct_tail(r)
            modes=('indexed','direct','hybrid')
        configure(m,True,False)
        native=m.native_attention
        refs={}
        prompts=('The capital of France is','中国的首都是') if extended else ('1+1=','中国的首都是')
        for trial in range(3 if extended else 5):
            for mode in (modes if trial%2==0 else modes[::-1]):
                r.experts.pack_routes=mode=='direct'
                r.experts.direct_from={'direct':0,'hybrid':20}.get(mode,40)
                m.native_attention=native if mode!='base' else None
                for prompt in prompts:
                    print('trial',trial,mode,prompt)
                    m.hash.history.fill_(m.hash.pad)
                    m.rings.zero_()
                    m.bank.zero_()
                    for i,(ring,kv,_) in m.state.items():
                        m.state[i]=(ring,kv,None)
                    args=Namespace(model='/model',profile=False,dspark=False,tokens=24 if extended else 12,decode_graph=True)
                    ids=m.tok.encode('<｜begin▁of▁sentence｜>'+prompt).ids
                    if trial:
                        r.audit=[]
                    r.compare=bool(not trial and mode=='indexed' and r.experts.fast
                                   and os.getenv('CHECK_LAYERS')=='1')
                    r.checked=r.diffs=0
                    r.failed=set()
                    out=generate(m,args,ids)
                    if r.compare:
                        assert r.checked==40*(len(out)-1)*6*5120
                        print('compared',r.checked,'differences',r.diffs,'layers',sorted(r.failed))
                        assert r.diffs==0
                    if trial:
                        assert len(r.audit)==40*(len(out)-1)
                        r.verify()
                    assert refs.setdefault(prompt,out)==out,(trial,mode,prompt)
                    print('verified',trial,mode,prompt,'match',refs[prompt]==out,
                          'loaded',sum(map(len,r.loaded)),max(map(len,r.loaded)))
    finally:
        r.close()


if __name__=='__main__':
    main()
