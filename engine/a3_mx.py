"""Calibrate BF16 -> MX E4M3 -> BF16 rounding against this A3 runtime."""
import torch
from .backbone import _e4m3


def calibrate():
    # Peak 448 * 2**-22 is BF16 bit pattern 14560. Each subsequent
    # doubling shifts the BF16 exponent by one, i.e. 128 bit patterns.
    mag=torch.arange(32640).short().view(torch.bfloat16).float().npu()
    scales=(2.0**(mag.clamp_min(1e-4)/448.).log2().ceil()).cpu()
    s,ind=scales.unique(return_inverse=True)
    limits=14560+128*torch.arange(143)
    limits[:-1]-=ind[limits[:-1]]-torch.arange(142)
    if not torch.equal(ind,torch.bucketize(torch.arange(32640),limits)):
        raise RuntimeError('Unsupported A3 MX scale thresholds')
    # 20 binades cover subnormal rounding through saturation. Smaller
    # magnitudes map to zero. Deduplicate rows after removing the exponent.
    base=(94+torch.arange(143)[:,None])*128
    vals=mag.cpu()[(base+torch.arange(2560)).clamp_max(32639)].npu()
    scale=s.npu()[:,None]
    bits=(_e4m3(vals/scale)*scale).bfloat16().cpu().view(torch.int16)
    rows,index=torch.where(bits==0,0,bits.int()-base).unique(dim=0,return_inverse=True)
    if rows.numel()+288>60000 or rows[:,0].any():
        raise RuntimeError('Unsupported A3 MX rounding table')
    header=torch.zeros(288,dtype=torch.int32)
    header[:143]=288+index*2560
    header[144:287]=limits
    return torch.cat([header,rows.flatten()]).short()


def quant8(spec,lut,x):
    assert x.dtype==torch.bfloat16 and x.numel()%32==0
    x=x.contiguous()
    dst=torch.empty_like(x)
    spec.bind('mx8',[x,dst,lut],x.numel()//32,lut.numel())()
    return dst
