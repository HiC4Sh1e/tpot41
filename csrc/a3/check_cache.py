import torch
from engine.a3_spec import SpecA3
from engine.backbone import _e4m3,_rmsnorm,_rotate,_quant
from torch.nn.functional import linear

spec=SpecA3()
torch.manual_seed(41)
def rnd(*shape): return torch.randn(*shape,device='npu')
peak=torch.arange(32768,dtype=torch.int32).short().view(torch.bfloat16).float()
tab=_e4m3((peak.npu()/6.).clamp_min(2.**-9)).contiguous()
tmp=rnd(65536)
for r in (1,2):
    w=rnd(r*512,5120).bfloat16()
    if r==2: w=w.float()
    norm=rnd(512)
    for pos in range(64):
        x=rnd(1,6,5120).bfloat16()
        tail=rnd(1,1,5120).bfloat16()
        rope=rnd(6//r,2,32)
        journal=torch.empty_like(x)
        mem=rnd(1,128,512).bfloat16()
        expected=mem.clone()
        row=[0]*64+[t.data_ptr() for t in (w,norm,rope,tab,tail,journal)]
        d=torch.tensor(row,dtype=torch.long,device='npu')
        spec.bind('check_cache',[d,x,tmp,mem],pos+6,r)()
        if r==2:
            torch.testing.assert_close(journal,x,rtol=0,atol=0)
            raw=torch.cat((tail,x[:,:5]),1) if pos%2 else x
            z=torch.cat([linear(pair.float(),w) for pair in raw.split(2,1)],1)
            v,g=z.unflatten(1,(-1,2)).chunk(2,-1)
            pooled=(v*g.softmax(2)).sum(2).bfloat16()
        else: pooled=linear(x,w)
        projection=tmp[32768:32768+3072*r].view(1,6,-1)
        if r==2: torch.testing.assert_close(projection,z,rtol=0,atol=0)
        else: torch.testing.assert_close(projection.bfloat16(),pooled,rtol=0,atol=0)
        expected[:,pos//r:(pos+6)//r]=_quant(_rotate(_rmsnorm(pooled,norm,1.e-20),rope),4,16)
        torch.testing.assert_close(mem,expected,rtol=0,atol=0)
    print('cache exact',r,64)
