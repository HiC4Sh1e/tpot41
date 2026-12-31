"""Validate 4 router and 18 shared AICs against independent projections."""
import torch
import torch.nn.functional as F
from engine.a3_stream import Stream
from engine.a3_draft import gate_up
from engine.a3_mx import calibrate,quant8

@torch.inference_mode()
def check():
    torch.manual_seed(41)
    torch.set_num_threads(8)
    m=Stream('/model',4)
    lut=calibrate().npu()
    for j in range(3):
        w=m.dense(('mtp',j))
        for r in range(4):
            x=torch.randn(5,5120).bfloat16().npu()
            xq=quant8(m.spec,lut,x)
            ref=F.linear(x.cpu().double(),w['ffn.gate.weight'].cpu().double())
            a,pair=gate_up(m.spec,x,xq,w)
            err=(a.cpu()-ref).abs().max().item()
            diff=[int((v!=F.linear(xq,w[f'ffn.shared_experts.w{k}.weight'])).sum())
                  for v,k in zip(pair,(1,3))]
            print('stage',j,'max abs vs FP64',err,'w1/w3 BF16 mismatches',diff)
            torch.testing.assert_close(a.cpu().double(),ref,atol=1e-5,rtol=1e-5)
            assert not any(diff)
            for _ in range(10):
                b,q=gate_up(m.spec,x,xq,w)
                assert torch.equal(a,b) and all(torch.equal(u,v) for u,v in zip(pair,q))

if __name__=='__main__':
    check()
