import torch
from engine.a3_spec import SpecA3
spec=SpecA3()
torch.manual_seed(41)
def rnd(*shape):return torch.randn(*shape,device='npu')
from engine.a3_mx import quant8,calibrate
lut=calibrate().npu()
def q(x):return quant8(spec,lut,x)
w=torch.cat([q(t) for t in rnd(1792,5120).bfloat16().split(128)])
for i in range(12):
    x=rnd(1,6,5120).bfloat16()
    qx=torch.empty_like(x)
    out=rnd(1,6,1792)
    spec.bind('target_qkv',[x,lut,qx,w,out],lut.numel())()
    torch.testing.assert_close(qx,q(x),rtol=0,atol=0)
    torch.testing.assert_close(out.bfloat16(),torch.nn.functional.linear(qx,w),rtol=0,atol=0)
    flat,fn=rnd(6,20480).bfloat16().float(),rnd(24,20480)
    proj=rnd(6,24)
    spec.bind('target_next',[x,lut,qx,w,out,flat,fn,rnd(107,144),rnd(24,144),proj],lut.numel())()
    torch.testing.assert_close(proj,torch.nn.functional.linear(flat,fn),rtol=0,atol=0)
    torch.testing.assert_close(qx,q(x),rtol=0,atol=0)
    torch.testing.assert_close(out.bfloat16(),torch.nn.functional.linear(qx,w),rtol=0,atol=0)
print('MX8 Q/KV exact 12 x 6 rows')

pair=[torch.cat([q(t) for t in rnd(2304,5120).bfloat16().split(128)]) for _ in range(2)]
for i in range(12):
    x=rnd(6,5120).bfloat16()
    out=rnd(2,6,2304)
    qx=torch.empty_like(x)
    spec.bind('target_up',[x,lut,qx,*pair,out],lut.numel())()
    torch.testing.assert_close(qx,q(x),rtol=0,atol=0)
    for o,v in zip(out,pair):
        torch.testing.assert_close(o.bfloat16(),torch.nn.functional.linear(qx,v),rtol=0,atol=0)
print('MX8 W1/W3 exact 12 x 6 rows')

# Match the six-row reduction and reciprocal rounding before MX8.
w=rnd(5120)
for _ in range(128):
    raw=rnd(1,6,5120).bfloat16()
    x=torch.empty_like(raw)
    dbg=w.new_empty(6,24)
    spec.bind('debug_norm',[raw,w,x,dbg])()
    m=raw.float().square().mean(-1,keepdim=True)
    inv=torch.rsqrt(m+1e-20)
    for actual,expected in [(dbg[:,0],m.flatten()),(dbg[:,16],inv.flatten()),(x,(raw.float()*inv*w).bfloat16())]:
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
print("RMS mean, inverse, BF16 exact")
