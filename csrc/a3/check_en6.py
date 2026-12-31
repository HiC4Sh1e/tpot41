"""Compare every Engram key/value with six independent model-shaped matmuls."""
import torch
from engine.a3_spec import SpecA3

torch.manual_seed(41)
torch.set_num_threads(4)
spec=SpecA3()
w=torch.randn(25600,6144,dtype=torch.bfloat16,device='npu')
y=torch.empty(6,25600,device=w.device)
for i in range(4):
    x=torch.randn(6,6144,dtype=w.dtype,device=w.device)
    ref=torch.cat([torch.nn.functional.linear(t,w) for t in x.split(1)])
    spec.bind("en_test6",[x,w,y])()
    a,b=y.cpu().bfloat16(),ref.cpu()
    print(i,int((a!=b).sum()),(a-b).abs().max().item(),flush=True)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
