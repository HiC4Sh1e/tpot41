import torch
from engine.a3_spec import SpecA3
from engine.a3_target import finish6
spec=SpecA3()
torch.manual_seed(41)
def rnd(*shape):return torch.randn(*shape,device='npu')
from engine.a3_mx import quant8,calibrate
from engine.a3_fused import activation_table
act=activation_table().npu()
lut=calibrate().npu()
def q(x):return quant8(spec,lut,x)
w=rnd(5120,8192).bfloat16()
w=torch.cat([q(t) for t in w.split(128)])
weights=[torch.cat([q(z) for z in rnd(2304,5120).bfloat16().split(128)]) for j in range(2)]
wa=torch.cat([q(t) for t in rnd(8192,4096).bfloat16().split(128)]).view(8,1024,4096)
w2=torch.cat([q(t) for t in rnd(5120,2304).bfloat16().split(128)])
for i in range(32):
    x=rnd(1,6,8192).bfloat16()
    x=q(x)
    h=rnd(1,6,4,5120).bfloat16()
    pre,post=rnd(1,6,4),rnd(1,6,4)
    comb=rnd(1,6,4,4)
    mixed=comb.transpose(-1,-2)@h.float()
    out=rnd(1,6,5120)
    dst,raw=torch.empty_like(h),torch.empty_like(out,dtype=h.dtype)
    spec.bind('target_wo_hc',[x,w,out,mixed,post,pre,dst,raw])()
    flat,fn=rnd(6,20480),rnd(24,20480)
    proj=rnd(6,24)
    spec.bind('target_wo_proj',[x,w,out,mixed,post,pre,dst,raw,flat,fn,rnd(107,144),rnd(24,144),proj])()
    torch.testing.assert_close(flat,dst.float().view_as(flat),rtol=0,atol=0)
    torch.testing.assert_close(proj,torch.nn.functional.linear(flat,fn),rtol=0,atol=0)
    norm=rnd(5120)
    nx,qx=torch.empty_like(raw),torch.empty_like(raw)
    pair=rnd(2,6,2304)
    spec.bind('target_fold',[x,w,out,mixed,post,pre,dst,raw,flat,fn,rnd(107,144),rnd(24,144),
              proj,norm,nx,lut,qx,*weights,pair],lut.numel())()
    torch.testing.assert_close(proj,torch.nn.functional.linear(flat,fn),rtol=0,atol=0)
    torch.testing.assert_close(out.bfloat16(),torch.nn.functional.linear(x,w),rtol=0,atol=0)
    for o,v in zip(pair,weights):
        torch.testing.assert_close(o.bfloat16(),torch.nn.functional.linear(qx.view(6,5120),v),rtol=0,atol=0)
    inp=q(rnd(1,6,8,4096).bfloat16())
    down=rnd(1,6,8192)
    expected_down=torch.cat([torch.nn.functional.linear(inp[:,:,j],wa[j]) for j in range(8)],-1)
    spec.bind('target_group',[inp,wa,down,x,w,out,mixed,post,pre,dst,raw,flat,fn,rnd(107,144),rnd(24,144),
              proj,norm,nx,lut,qx,*weights,pair],lut.numel())()
    torch.testing.assert_close(proj,torch.nn.functional.linear(flat,fn),rtol=0,atol=0)
    torch.testing.assert_close(down.bfloat16(),expected_down,rtol=0,atol=0)
    torch.testing.assert_close(x,q(expected_down),rtol=0,atol=0)
    r=raw.float()
    ref=(r*torch.rsqrt(r.square().mean(-1,keepdim=True)+1e-20)*norm).bfloat16()
    torch.testing.assert_close(nx,ref,rtol=0,atol=0)
    torch.testing.assert_close(qx,q(ref),rtol=0,atol=0)
    for o,v in zip(pair,weights):
        torch.testing.assert_close(o.bfloat16(),torch.nn.functional.linear(qx.view(6,5120),v),rtol=0,atol=0)
    mid=qx.new_empty(6,2304)
    spec.bind('target_swiglu',[inp,wa,down,x,w,out,mixed,post,pre,dst,raw,flat,fn,rnd(107,144),rnd(24,144),
              proj,norm,nx,lut,qx,*weights,pair,act,mid],lut.numel())()
    sy=rnd(6,5120)
    spec.bind('target_shared',[inp,wa,down,x,w,out,mixed,post,pre,dst,raw,flat,fn,rnd(107,144),rnd(24,144),
              proj,norm,nx,lut,qx,*weights,pair,act,mid,w2,sy],lut.numel())()
    from engine.backbone import _rotate
    src=rnd(1,6,64,512).bfloat16()
    rope=rnd(6,2,32)
    actual=torch.empty_like(inp)
    from engine.a3_target import mix_indices
    observed=torch.empty_like(mixed)
    scratch=observed.new_empty(16*6*2592+96)
    if i%2:
        comb=comb.softmax(-1)+1e-6
        balanced=torch.empty_like(comb)
        spec.bind('balance6',[comb,balanced])()
        mixed=balanced.transpose(-1,-2)@h.float()
    tiles=rnd(107,144)
    spec.bind('target_mix6',[actual,wa,down,x,w,out,observed,post,pre,dst,raw,flat,fn,tiles,rnd(24,144),
              proj,norm,nx,lut,qx,*weights,pair,act,mid,w2,sy,src,rope,h,comb,mix_indices(h.device),scratch],i%2+2,lut.numel())()
    torch.testing.assert_close(tiles.view(-1)[:6].view(1,6,1),torch.rsqrt(torch.cat([r.mean(-1,keepdim=True) for r in flat.view(1,6,20480).square().split(1,1)],1)+1e-20),rtol=0,atol=0)
    torch.testing.assert_close(observed,mixed,rtol=0,atol=0)
    if i%2: comb=balanced
    torch.testing.assert_close(actual,q(_rotate(src,rope,True).view_as(inp)),rtol=0,atol=0)
    n=i+1
    k=32
    prob=rnd(6,64,n+1).softmax(-1)[:,:,:n]
    bank=rnd(6,n,512).bfloat16().float()
    ref=torch.cat([torch.bmm(prob[j:j+1],bank[j:j+1]) for j in range(6)])
    src=ref.bfloat16().view(1,6,64,512)
    pad=torch.nn.functional.pad
    pp=pad(prob,(0,k-n)).contiguous()
    vv=pad(bank.transpose(1,2),(0,k-n)).contiguous()
    pv=rnd(6,64,512)
    spec.bind('target_pv',[actual,wa,down,x,w,out,mixed,post,pre,dst,raw,flat,fn,rnd(107,144),rnd(24,144),
              proj,norm,nx,lut,qx,*weights,pair,act,mid,w2,sy,rope,pp,vv,pv],lut.numel(),k)()
    torch.testing.assert_close(pv,ref,rtol=0,atol=0)
    torch.testing.assert_close(actual,q(_rotate(src,rope,True).view_as(inp)),rtol=0,atol=0)
    x=q(torch.cat([torch.nn.functional.linear(actual[:,:,j],wa[j]) for j in range(8)],-1))
    g,u=pair.bfloat16().float().unbind()
    expected_mid=q((torch.nn.functional.silu(g.clamp_max(10))*u.clamp(-10,10)).bfloat16())
    torch.testing.assert_close(mid,expected_mid,rtol=0,atol=0)
    torch.testing.assert_close(sy.bfloat16(),torch.nn.functional.linear(expected_mid,w2),rtol=0,atol=0)
    expected=torch.nn.functional.linear(x,w)
    for u,v in zip((out.bfloat16(),dst,raw),(expected,*finish6(spec,h,expected,post,comb,pre))):
        torch.testing.assert_close(u,v,rtol=0,atol=0)
print('PV + Inverse RoPE + MX8, WO_A/B, HC, RMS, MX8 W1/W3 and SwiGLU + W2 exact 32 x 6 rows')
