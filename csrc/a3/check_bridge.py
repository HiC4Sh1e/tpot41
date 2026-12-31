import torch
from engine.a3_spec import SpecA3
from engine.backbone import HC,_collapse
torch.manual_seed(41)
spec=SpecA3()
def rnd(*shape):
    return torch.randn(1,5,*shape,device='npu')
for r in range(32):
    h=rnd(4,5120).bfloat16()
    ff=rnd(5120).bfloat16()
    pre,post,comb=rnd(4).sigmoid(),rnd(4).sigmoid()*2,rnd(4,4).softmax(-1)
    dst,raw=torch.empty_like(h),torch.empty_like(ff)
    mixed=comb.transpose(-1,-2)@h.float()
    spec.bind('draft_bridge',[mixed,ff,post,pre,dst,raw])()
    ref=HC.finish_ref(None,h,ff,post,comb)
    print(r,int((ref!=dst).sum()),int((raw!=_collapse(dst,pre)).sum()))
    assert torch.equal(ref,dst) and torch.equal(raw,_collapse(ref,pre))
