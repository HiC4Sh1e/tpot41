"""Exact Draft HC comparison against the eager five-row path."""
import torch
from engine.a3_stream import Stream
from engine.a3_draft import DraftChain,draft_hc5,pack_hc
from engine.backbone import HC,_collapse
from types import SimpleNamespace


@torch.inference_mode()
def check():
    torch.manual_seed(41)
    torch.set_num_threads(8)
    m=Stream('/model',4)
    runner=SimpleNamespace(m=m)
    def balance(*args):
        return DraftChain.balance(runner,*args)
    total=0
    for j in range(3):
        w=m.dense(('mtp',j))
        for part in ('attn','ffn'):
            hc=HC(m.cfg,w,part)
            hc.packed=pack_hc(hc.fn,hc.scale,hc.base)
            for k in range(6):
                h=torch.randn((1,5,4,5120),device=m.head.device).bfloat16()
                pre=torch.rand((1,5,4),device=h.device)
                raw=_collapse(h,pre)
                ref=hc.prepare_ref(h,pre,balance=balance,collapsed=raw)
                got=draft_hc5(m.spec,hc,h,raw)
                diff=[int((a!=b).sum()) for a,b in zip(ref,got)]
                proj,inv=draft_hc5(m.spec,hc,h,raw,True)
                flat=h.flatten(-2).float()
                diff.extend([int((proj!=torch.nn.functional.linear(flat,hc.fn)).sum()),
                             int((inv!=torch.rsqrt(flat.square().mean(-1,keepdim=True)+hc.rms_eps)).sum())])
                total+=sum(diff)
                print(j,part,k,diff)
    assert total==0,total


if __name__=='__main__':
    check()
