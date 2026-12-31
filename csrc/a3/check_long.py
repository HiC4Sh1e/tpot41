import torch
from engine.a3_spec import SpecA3
from engine.a3_target40 import pv_workspace

spec=SpecA3()
torch.manual_seed(41)
ix,bt=pv_workspace('npu')
q=torch.randn(6,64,512,device='npu').bfloat16().float()
bias=torch.randn(64,device='npu')
bad=[]
for end in list(range(134,513,6))+[512]:
    width=end+128
    stride=(width+15)//16*16
    bank=torch.randn(6,width,512,device='npu').bfloat16().float()
    score=q.new_empty(6,64,stride)
    logits=q.new_empty(6,64*(stride+1))
    pv=torch.empty_like(q)
    spec.bind('check_long',[q,bank,score,bias,logits,ix,bt,pv],end)()
    for row in range(6):
        n=end-5+row
        n=min(n,128)+n
        b=bank[row,:n].view(1,n,512)
        ref=torch.bmm(q[row:row+1],b.transpose(1,2))
        prob=torch.cat([ref*512**-.5,bias.view(1,64,1)],-1).view(1,1,64,n+1).softmax(-1).view(1,64,n+1)
        actual=logits[row,:64*(n+1)].view_as(prob)
        z=torch.bmm(actual[:,:,:n],b)
        errs=[(x!=y).sum().item() for x,y in [(ref,score[row,:,:n]),(prob,actual),(z,pv[row])]]
        if any(errs):
            bad.append(n)
            print(n,errs)
assert not bad,len(bad)
print('Long QK, softmax and PV matched exactly through 640 keys')
