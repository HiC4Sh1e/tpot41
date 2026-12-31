"""Check the 32 Cube partials and A5's ordered FP32 high/low reduction."""
import torch
from engine.a3_spec import SpecA3
from engine.ops_attn import pack_fn_dual

torch.manual_seed(41)
torch.set_num_threads(4)
spec=SpecA3()
for trial in range(8):
    x=torch.randn(6,20480).bfloat16()
    fn=torch.randn(24,20480)*.007
    w=pack_fn_dual(fn)
    p=torch.empty(32,6,48,device='npu')
    y=p.new_empty(6,24)
    a,b=x.npu(),w.npu()
    spec.bind('target_dual6',[a,b,p,y])()
    parts=p.cpu()
    ref=torch.bmm(x.double().view(6,32,640).transpose(0,1),
                  w.double().view(48,32,640).permute(1,2,0)).float()
    torch.testing.assert_close(parts,ref,atol=2e-6,rtol=3e-6)
    s=parts[0]
    for v in parts[1:]:
        s=s+v
    torch.testing.assert_close(y.cpu(),s[:,:24]+s[:,24:],atol=0,rtol=0)
    base=torch.cat([torch.nn.functional.linear(r,fn.npu()) for r in a.float().split(1)]).cpu()
    print('trial',trial,'partial max',(ref-parts).abs().max().item(),
          'vs A3 FP32 max',(base-y.cpu()).abs().max().item())
