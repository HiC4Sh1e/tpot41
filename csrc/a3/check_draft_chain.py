"""Exercise graph replay, cache reset and window rollover with real MTP weights."""
import os
import torch
from types import SimpleNamespace
from engine.a3_stream import Stream
from engine.a3_draft import DraftChain
from engine.a3_fp4 import packed_pair,fp4_lookup,draft15
from engine.a3_mx import calibrate,quant8
from engine.a3_fused import activation_table
from engine.backbone import _rope_table


@torch.inference_mode()
def check():
    torch.manual_seed(41)
    torch.set_num_threads(8)
    m=Stream('/model',4)
    dev=m.head.device
    m.draft_lut=lut=calibrate().to(dev)
    m.draft_cache=True
    m.draft_head_mx=True
    m.seed_lut=lut
    m.chain5_input=lambda anchor,logits,block,hx,tail:tail
    rope=_rope_table(m.cfg,False,dev)
    m.shared['rope',False]=rope
    e=SimpleNamespace(lookup={dev:fp4_lookup().to(dev)},luts={dev:lut},act={dev:activation_table().to(dev)})
    m.resident=SimpleNamespace(tables={},experts=e,quant=lambda x:quant8(m.spec,lut,x))
    for j in range(3):
        rows=[]
        key=('mtp',j)
        for idx in range(128):
            ptr,h=m.route(key,idx)
            rows.append([tuple(t.to(dev) for t in packed_pair(ptr,a,n,k))
                         for a,n,k in [(0,2*h,5120),(4,5120,h)]])
        m.resident.tables[key]=(dev,rows)
    m.draft_runner=runner=DraftChain(m)
    # Compare eager layer scheduling and separate route reduction using the
    # same deterministic Cube router. The old split-K GEMM is non-repeatable.
    merged=runner.routed
    choices={}
    def separate(i,x,ids,p,y,bridge=None):
        choices[i]=(ids,p)
        assert bridge is None
        parts=draft15(m.spec,ids,runner.ptr[i],x,e.lookup[dev],p,lut,e.act[dev])
        for part in parts.unbind(1):
            y=y+part.float()
        return y
    def compare(i,x,ids,p,y,bridge=None):
        choices[i]=(ids,p)
        return merged(i,x,ids,p,y,bridge)
    original=m.moe
    trace=[]
    def record(i,x,w,**kw):
        chain=m.draft_chain
        runner.routed=compare if chain else separate
        m.draft_chain=True
        try:
            ff=original(i,x,w,**kw)
        finally:
            m.draft_chain=chain
        trace.extend((x,ff))
        return ff
    def observe(i,x,ff,picked):
        trace.extend((x,ff))
        choices[i]=picked
    runner.observe=observe
    m.moe=record
    traces={}
    cases=[[4,1,6,3,2,5],[123,5,1,6],[1]]
    if os.getenv("ALL_WINDOWS")=="1":
        cases.append([1]*130)
    for steps in cases:
        pos=0
        eager,graph=[],[]
        for n in steps:
            pos+=n
            hidden=torch.randn(1,n,15360,device=dev).bfloat16()
            start=(torch.randn(1,5,4,5120,device=dev).bfloat16(),
                   torch.eye(4,device=dev)[0].expand(1,5,4).contiguous(),rope[pos:pos+5],None)
            m.draft_chain=False
            m.draft_banks=eager
            m.draft_pos=pos-n
            trace.clear()
            _,ref=m.draft(0,pos,hidden,start)
            eager=m.draft_banks
            expect=trace.copy()+list(ref)
            refs=choices.copy()
            m.draft_chain=True
            m.draft_banks=graph
            m.draft_pos=pos-n
            trace.clear()
            _,out=m.draft(0,pos,hidden,start)
            graph=m.draft_banks
            if trace:
                traces[min(pos,128)]=trace[-6:],choices.copy()
            outputs,got=traces[min(pos,128)]
            actual=outputs+list(out)
            if runner.native_chain and os.getenv("DEBUG_CHAIN"):
                def err(a,b):
                    return (int((a!=b).sum()),float((a.float()-b.float()).abs().max()))
                print("outputs",[err(a,b) for a,b in zip(expect,actual)])
                for j in (0,1):
                    d=runner.chain_buffers[j]
                    e1=runner.chain_buffers[j+1]
                    mixed=d[41].transpose(-1,-2)@d[29].float()
                    h1,r1=runner.bridge(d[29],d[59],d[27],d[41],d[28])
                    print("bridge",j,err(mixed,d[26]),err(h1,e1[31]),err(r1,e1[32]))
            for key in refs:
                for kind,(a,b) in enumerate(zip(refs[key],got[key])):
                    if not torch.equal(a,b):
                        raise AssertionError((pos,key,kind,a.cpu(),b.cpu(),(a-b).abs().max().item()))
            diff=[int((a!=b).sum()) for a,b in zip(expect,actual)]
            print('position',pos,'layer x/ff and tail differences',diff)
            assert len(actual)==len(expect)==12 and not any(diff)
            for repeat in range(5):
                (runner.replay_live if runner.native_live else runner.graphs[min(pos,128)][1].replay)()
                assert all(torch.equal(a,b) for a,b in zip(expect,actual))
            for j in range(3):
                assert torch.equal(graph[0][:,:,j],eager[j])
    print("graphs",len(runner.graphs),"peak allocated GiB",torch.npu.max_memory_allocated()/2**30)

if __name__=='__main__':
    check()
