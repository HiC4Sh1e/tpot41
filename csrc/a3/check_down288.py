"""Exact integer dot products for every rank and both panel waves."""
import torch
from engine.a3_spec import SpecA3

torch.manual_seed(41)
torch.set_num_threads(4)
spec=SpecA3()
x=torch.randint(-8,9,(6,2304)).bfloat16()
d=x.npu()
for r in range(8):
    w=torch.randint(-8,9,(5120,288)).bfloat16()
    expected=x[:,r*288:r*288+288].float() @ w.float().T
    y=torch.empty(6,5120,device=d.device)
    spec.bind("down288",[d,w.npu(),y],r)()
    torch.testing.assert_close(y.cpu(),expected,rtol=0,atol=0)
print("8 ranks x 6 rows x 5120 outputs exact")
