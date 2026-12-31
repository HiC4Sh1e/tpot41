"""Peer Embedding boundary test with real E4M3/E8M0 formats."""
from types import SimpleNamespace
import torch
from engine.a3_engram import EngramTP
from engine.a3_spec import SpecA3
from engine.backbone import Engram,_quant
from engine.a3_mx import quant8,calibrate

@torch.inference_mode()
def check():
    torch.npu.set_device(0)
    torch.manual_seed(41)
    spec=SpecA3()
    lut=calibrate().npu()
    layers=[]
    for n in (211,253):
        x=torch.randint(0,255,(n,256),dtype=torch.uint8)
        x[x==127]=0
        s=torch.randint(112,130,(n,8),dtype=torch.uint8)
        layers.append(SimpleNamespace(rows=n,table=x,scales=s,start=0,end=n,
            lut=torch.arange(256,dtype=torch.uint8).view(torch.float8_e4m3fn).float(),
            scale_lut=2.**(torch.arange(256)-127)))
    import os
    if os.getenv("ENGRAM_MAPPED")=="1":
        from engine.a3_tp8 import TargetTP
        peers=TargetTP()
        peers.enable_peers()
    tp=EngramTP(layers,spec)
    for rep in range(8):
        ids=torch.randint(-1,260,(1,6,2,24))
        for j,l in enumerate(layers):
            k=(l.rows+7)//8
            ids[0,0,j,:19]=torch.tensor([i*k+r for i in range(8) for r in (-1,0)]+[l.rows-1,l.rows,0])
        ref=torch.stack([Engram.local_lookup(l,ids[...,i,:]) for i,l in enumerate(layers)])
        raw=tp.lookup(ids.npu())
        torch.testing.assert_close(_quant(raw.cpu()),ref,atol=0,rtol=0)
        got=quant8(spec,lut,raw)
        torch.testing.assert_close(got.cpu(),ref,atol=0,rtol=0)
        print('peer Engram exact',rep)
    from engine.a3_stream import Stream
    from engine.a3_spec import Markov5
    m=Stream('/model',1)
    m.enable_journal_embed()
    m.enable_draft_head()
    m.markov=Markov5('/model')
    m.plan40=SimpleNamespace(engram_tp=tp)
    m.engram_tp8=True
    m.seed_lut=lut
    m.hash.moduli.fill_(7)
    for i,l in enumerate(layers):
        m.hash.origins[i].copy_(torch.linspace(0,l.rows-7,24).long())
    block=torch.empty(6,dtype=torch.long,device='npu')
    tile=torch.empty(16,5,8192,device='npu')
    hx=torch.empty(5,5120,device='npu',dtype=torch.bfloat16)
    for k in range(10):
        tail=tuple(torch.randn(*shape).to(dtype).npu() for shape,dtype in [
            ((1,5,4,5120),torch.bfloat16),((1,5,4),torch.float32),((5120,),torch.float32),
            ((1,5,5120),torch.bfloat16),((1,5,4),torch.float32),((1,5,4,4),torch.float32)])
        m.engram_chain=False
        h,p,idx=m.chain5_input(k*421,tile,block,hx,tail)
        ids=block.clone()
        ref=torch.stack([Engram.local_lookup(l,idx.cpu()[...,i,:]) for i,l in enumerate(layers)])
        m.engram_chain=True
        a,b,got=m.chain5_input(k*421,tile,block,hx,tail)
        for u,v in ((a,h),(b,p),(ids,block),(got.cpu(),ref)):
            torch.testing.assert_close(u.cpu(),v.cpu(),atol=0,rtol=0)
        print('exact K5 epilogue + peer lookup + MX',k)
if __name__=='__main__':
    check()
