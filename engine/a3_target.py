"""Six-row HC stage boundary. Keep the RMS mean reduction per row for greedy parity."""
import torch

def norm6(hc,raw):
    raw=raw.float()
    normed=raw*torch.rsqrt(raw.square().mean(-1,keepdim=True)+hc.rms_eps)
    return (normed*hc.norm).to(torch.bfloat16)


def pack_hc(fn,scale,base):
    assert fn.shape==(24,20480) and scale.numel()==3 and base.numel()==24
    a,b,c=scale.reshape(3).unbind()
    return torch.cat([fn.flatten(),a.expand(4),b.expand(4),c.expand(16),base.flatten()])

def unpack_gates(spec,x,proj,defer_balance):
    pre,post,comb=proj.flatten().split([32,32,128])
    comb=comb.view(1,8,4,4)
    if not defer_balance:
        dst=torch.empty_like(comb)
        spec.bind('balance8',[comb,dst])()
        comb=dst
    return x,pre.view(1,8,4),post.view(1,8,4),comb

def prepare6(spec,hc,h,pre,raw,dual=False,native=None,normalized=None,defer_balance=False):
    assert h.size(1) in (6,8)
    assert h.shape==(1,h.size(1),4,5120) and h.dtype==torch.bfloat16
    from .backbone import _collapse
    collapsed=raw
    def logits6(x,rounds,eps):
        assert rounds==20 and eps==1e-6
        s=x.softmax(-1)+eps
        if defer_balance: return s.contiguous()
        c=torch.empty_like(s)
        spec.bind(f'balance{h.size(1)}',[s,c])()
        return c
    flat=h.flatten(-2).float() if native is None else native[0]
    if native is not None:
        assert not dual
        projected=native[1]
    elif dual:
        assert hc.fn.shape==(48,20480) and hc.fn.dtype==torch.bfloat16
        partial=flat.new_empty(32,h.size(1),48)
        projected=flat.new_empty(1,h.size(1),24)
        spec.bind(f'target_dual{h.size(1)}',[h,hc.fn,partial,projected])()
    else:
        projected=torch.nn.functional.linear(flat,hc.fn)
    if native is not None and len(native)==3:
        assert hc.rms_eps==1e-20
        inv_rms=native[2]
    else:
        squared=flat.square()
        means=torch.cat([r.mean(-1,keepdim=True) for r in squared.split(1,1)],1)
        inv_rms=torch.rsqrt(means+hc.rms_eps)
    g = (projected * inv_rms).split([hc.hc, hc.hc, hc.hc**2], dim=-1)
    b = hc.base.split([hc.hc, hc.hc, hc.hc**2])
    next_pre = torch.sigmoid(g[0] * hc.scale[0] + b[0]) + hc.eps
    post = 2.0 * torch.sigmoid(g[1] * hc.scale[1] + b[1])
    logits = (g[2] * hc.scale[2] + b[2]).unflatten(-1, (hc.hc, hc.hc))
    comb = logits6(logits, hc.rounds, hc.eps)
    if normalized is None:
        normalized=norm6(hc,_collapse(h,pre) if collapsed is None else collapsed)
    return normalized,next_pre,post,comb

def finish6(spec,h,out,post,comb,pre):
    mixed=comb.transpose(-1,-2)@h.float()
    dst=torch.empty_like(h)
    raw=h.new_empty(1,h.size(1),5120)
    spec.bind('target_bridge8' if h.size(1)==8 else 'target_bridge',[mixed,out.bfloat16().contiguous(),post,pre,dst,raw])()
    return dst,raw


def mix_indices(device):
    # Byte offsets for 320 columns of H and the transposed 4x4 matrix.
    ix = [j*320+i if j < 4 else 1296 for i in range(320) for j in range(8)]
    ix += [1280+j*4+i if j < 4 else 1296 for i in range(4) for j in range(8)]
    return torch.tensor([4*v for v in ix],dtype=torch.int32,device=device)
