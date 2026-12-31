"""Test A3 ring replacement and causal compressed gather against sequential writes."""
import torch
from engine.a3_spec import SpecA3
torch.manual_seed(41)
torch.set_num_threads(4)
spec=SpecA3()
for pos,ratio in ((507,1),(509,1),(1021,2),(1023,2),(16383,1),(65530,1),(131066,2)):
    def sample(n): return torch.randn(n,512,dtype=torch.bfloat16)
    ring=sample(128)
    dev=ring.npu()
    mem=sample((pos+6)//ratio)
    kv=sample(6)
    ids=torch.full((6,512),-1,dtype=torch.int32)
    ref=torch.zeros(6,640,512)
    for row in range(6):
        n=(pos+row+1)//ratio
        ring[(pos+row)%128]=kv[row]
        ref[row,:128]=ring
        chosen=torch.randperm(n)[:512].sort().values
        ids[row,:chosen.numel()]=chosen
        ref[row,128:128+chosen.numel()]=mem[chosen]
        if chosen.numel()<512: ids[row,-1]=n
    out=torch.full_like(ref,float("nan"),device="npu")
    spec.bind("index_bank6",[dev,kv.npu(),mem.npu(),ids.npu(),out],pos,ratio)()
    torch.testing.assert_close(out.cpu(),ref,atol=0,rtol=0)
    torch.testing.assert_close(dev.cpu(),ring,atol=0,rtol=0)
    print("indexed bank",pos,ratio,flush=True)
