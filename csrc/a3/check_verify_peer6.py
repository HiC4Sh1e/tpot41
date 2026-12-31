"""Repeated eight-rank native verifier exchange vs independent rank results."""
import torch
from engine.a3_spec import SpecA3
from engine.a3_tp8 import TargetTP,VocabTP
torch.manual_seed(41)
torch.set_num_threads(8)
tp=TargetTP(kernel=True)
spec=SpecA3()
tp.enable_peers()
v=VocabTP.__new__(VocabTP)
v.weights=[torch.randint(-8,9,(16160,5120),dtype=torch.int8).bfloat16().to(d) for d in tp.devices]
v.mx=v.weights
for i in range(12):
    x=torch.randn(1,6,5120).npu()
    if i%4==1:x.zero_()
    base=v.verify6(x,spec).view(6,8,4,8).cpu()
    best=base[:,:,:,0].argmax(2)
    ref=base[torch.arange(6)[:,None],torch.arange(8)[None,:],best]
    got=v.verify_peer6(x,spec,tp).cpu()
    tp.assert_healthy()
    assert torch.equal(got.view(torch.int32),ref.view(torch.int32)),(i,got[:,:,0],ref[:,:,0])
    print('exact FP32 and global IDs',i,flush=True)
