"""Single-token Flash MoE kernels for the A3 graph path."""
import torch
import torch.nn.functional as F


def activation_table():
    # Calibrate once using the same SiLU implementation as the reference graph.
    a=torch.arange(87*128,135*128).short().view(torch.bfloat16).float()
    return F.silu(torch.cat([a,-a]).npu().clamp_max(10)).cpu()


def gated(spec,lut,act,gate,up,p=None):
    rows=1 if p is None else 6
    assert gate.dtype==up.dtype==torch.bfloat16
    assert lut.dtype==torch.int16 and act.dtype==torch.float32 and act.numel()==12288
    if rows==1:
        assert gate.numel()==up.numel()==2304
        p=act  # unused in shared mode
    else:
        assert gate is up and gate.shape==(6,4608)
        assert p.dtype==torch.float32 and p.numel()==6
    dst=gate.new_empty(rows,2304)
    spec.bind('gated',[gate,up,p,lut,act,dst],rows,lut.numel())()
    return dst


def finish(spec,y,parts,mixed,post):
    assert y.dtype==parts.dtype==torch.bfloat16
    assert y.numel()==5120 and parts.shape==(6,5120)
    assert mixed.dtype==post.dtype==torch.float32
    assert mixed.shape==(1,1,4,5120) and post.numel()==4
    dst=y.new_empty(mixed.shape)
    spec.bind('moe_end',[y,parts,mixed.contiguous(),post.contiguous(),dst])()
    return dst


def direct(spec,ids,table,x,p,lut,act,down):
    assert ids.dtype==table.dtype==torch.int64 and ids.numel()==6 and table.shape==(384,4)
    assert p.dtype==act.dtype==torch.float32 and p.numel()==6 and act.numel()==12288
    assert x.dtype==torch.bfloat16 and lut.dtype==torch.int16
    assert x.shape==((6,2304) if down else (1,5120))
    dst=x.new_empty(6,5120 if down else 2304)
    spec.bind('direct',[ids,table,x,dst,p,lut,act],lut.numel(),int(down))()
    return dst
