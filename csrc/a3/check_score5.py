from engine.a3_spec import SpecA3
import torch
torch.set_num_threads(1)
torch.manual_seed(41)
spec=SpecA3()
q=torch.randn(1,320,512).bfloat16().float().npu()
b=torch.randn(1,133,512).bfloat16().float().npu()
bias=torch.randn(64).npu()
for n in range(6,134):
    bank=b.new_empty(1,n,512).copy_(b[:,:n])
    assert bank.stride()==(n*512,512,1)
    ref=torch.bmm(q,bank.transpose(1,2))
    stride=(n+15)//16*16
    scores=q.new_empty(320,stride)
    p=q.new_empty(320,n+1)
    spec.bind('draft_score5',[q,bank,scores,bias,p],n,0)()
    gold=torch.cat((ref.view(1,5,64,n)*(512**-.5),bias.view(1,1,64,1).expand(1,5,64,1)),-1).softmax(-1)
    assert torch.equal(ref[0],scores[:,:n]),('scores',n)
    assert torch.equal(p.view_as(gold),gold),('softmax',n)
    bt=torch.nn.functional.pad(bank,(0,0,0,(-n)%8)).view(-1,8,512).transpose(1,2).contiguous()
    pv=torch.empty_like(q)
    spec.bind("draft_pv5",[p,bt,pv],n,0)()
    assert torch.equal(pv,torch.bmm(p[None,:,:-1],bank)),('pv',n)
print('PASS QK and sink softmax 6..133')
