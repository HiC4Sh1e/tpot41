import torch
from engine.a3_spec import SpecA3

spec=SpecA3()
torch.manual_seed(41)
for trial in range(3):
    q=torch.randn(6,64,512,device='npu').bfloat16().float()
    b=torch.randn(1,128,512,device='npu').bfloat16()
    for end in list(range(6,129,6))+[128]:
        bank=b[:,:end].float().repeat(6,1,1).contiguous()
        score=q.new_empty(6,64,(end+15)//16*16)
        spec.bind('check_ring_qk',[q,bank,score],end)()
        for row in range(6):
            n=end-5+row
            k=b[:,:n].float()
            assert k.stride(0)==128*512
            ref=torch.bmm(q[row:row+1],k.transpose(1,2))
            torch.testing.assert_close(ref,score[row:row+1,:,:n],atol=0,rtol=0,
                                       msg=lambda s: f'length {n} {s}')
print('Ring QK matched exactly for lengths 1 through 128')
