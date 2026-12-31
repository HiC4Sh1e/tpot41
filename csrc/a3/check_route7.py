"""Check Draft7 router against the model's torch FP32 implementation."""
import torch
import torch.nn.functional as F
from engine.a3_stream import Stream

@torch.inference_mode()
def check(cube=False):
    torch.manual_seed(41)
    torch.set_num_threads(8)
    m=Stream('/model',4)
    total=0
    for j in range(3):
        w=m.dense(('mtp',j))
        router=w['ffn.gate.weight'].contiguous()
        bias=w['ffn.gate.bias'].float().contiguous()
        print(router.dtype,router.shape,bias.shape)
        assert router.dtype==torch.bfloat16
        errors=[]
        for k in range(16):
            x=torch.randn((7,5120),device=router.device).bfloat16()
            scratch=x.new_empty(968,dtype=torch.float32)
            logits=F.linear(x.float(),router.float())
            if cube:
                m.spec.bind('probe_route7',[x,router,scratch,bias])()
            else:
                scratch[:896].copy_(logits.flatten())
                m.spec.bind('pick7',[scratch,bias])()
            score=F.softplus(logits).sqrt()
            ids=(score+bias).topk(3).indices
            p=score.gather(1,ids)
            p=p*m.cfg.route_scale/(p.sum(-1,keepdim=True)+1e-20)
            pairs=[(scratch[:896].view(7,128),logits),(scratch[896:938].view(torch.int64).view(7,3),ids),(scratch[944:965].view(7,3),p)]
            errors.append([int((a!=b).sum()) for a,b in pairs])
        diff=torch.tensor(errors).sum(0)
        print(j,diff.tolist())
        total+=int(diff.sum())
    assert total==0,total

if __name__=='__main__':
    check()
