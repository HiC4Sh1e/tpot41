"""Compare HC6 intermediates to each independent greedy row, including collapse."""
import torch
from engine.a3_target import prepare6,finish6
from engine.a3_spec import SpecA3
from engine.backbone import HC,_collapse
spec=SpecA3()
torch.manual_seed(41)
def rnd(*shape):return torch.randn(*shape,device='npu')
hc=HC.__new__(HC)
hc.hc,hc.eps,hc.rms_eps,hc.rounds=4,1e-6,1e-6,20
hc.fn,hc.scale,hc.base,hc.norm=rnd(24,20480),rnd(3),rnd(24),rnd(5120)
for i in range(32):
    h=rnd(1,6,4,5120).bfloat16()
    pre=rnd(1,6,4).sigmoid()
    ff=rnd(1,6,5120).bfloat16()
    ref=[hc.prepare_ref(a,b) for a,b in zip(h.split(1,1),pre.split(1,1))]
    expected=[torch.cat(v,1) for v in zip(*ref)]
    vals=prepare6(spec,hc,h,pre,_collapse(h,pre) if i%2 else None)
    for a,b in zip(vals,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    _,p,q,c=vals
    dst,raw=finish6(spec,h,ff,q,c,p)
    out=hc.finish_ref(h,ff,q,c)
    for a,b in [(dst,out),(raw,_collapse(out,p))]:torch.testing.assert_close(a,b,rtol=0,atol=0)
print('HC6 exact 32 x 6 rows, 6 tensors')
