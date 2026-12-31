"""Exact BF16 verifier for eight rows. Keep prefill and other modes unchanged."""
import torch
import torch.nn.functional as F
from .backbone import _collapse

class Head8:
    def __init__(self,m,mode):
        self.m=m
        self.mode=mode
        self.calls=0
        self.base=m._predict
        assert mode in ('graph','tp')
        assert m.head.shape==(129280,5120) and m.head.dtype==torch.bfloat16
        assert getattr(m,'vocab_tp',None) is None and not getattr(m,'vocab_seed',False)
        if mode=='tp':
            self.shards=[]
            for i in range(8):
                start=i*16128
                w=m.head[start:(i+1)*16128 if i<7 else None].to(f'npu:{i}')
                self.shards.append((start,w))

    def normalize(self,h,pre):
        x=_collapse(h,pre).float()
        return (x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.m.cfg.norm_eps)*self.m.norm).bfloat16()

    def full(self,h,pre):
        return F.linear(self.normalize(h,pre),self.m.head).float().argmax(-1)

    def __call__(self,h,pre,device_output,finish,pos):
        if h.size(1)!=8 or not device_output or finish is not None:
            return self.base(h,pre,device_output,finish,pos)
        self.calls+=1
        if self.mode=='graph':
            return self.m.plan40.replay('head8',self.full,h,pre)
        x=self.normalize(h,pre)
        parts=[]
        for offset,w in self.shards:
            with torch.npu.device(w.device):
                z=x.to(w.device,non_blocking=True)
                v,j=F.linear(z,w).float().max(-1)
                parts.append(torch.stack((v,(j+offset).float()),-1))
        pairs=torch.stack([p.to(x.device,non_blocking=True) for p in parts],2)
        # First shard wins ties, indices fit exactly in fp32.
        win=pairs[...,0].argmax(2,keepdim=True)
        return pairs[...,1].gather(2,win).squeeze(-1).long()
