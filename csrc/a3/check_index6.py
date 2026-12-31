"""Six-row A3 scores against A5 BF16 conversion points and head order."""
import torch
from engine.a3_spec import SpecA3

torch.manual_seed(41)
torch.set_num_threads(4)
spec=SpecA3()
for width in (513, 640, 1024, 8195, 16390):
    pad=(width+63)//64*64
    q=torch.randint(-6,7,(192,128)).bfloat16().npu()
    k=torch.randint(-6,7,(pad,128)).bfloat16().npu()
    g=torch.randn(6,32).bfloat16().float().npu()
    dots=torch.empty(pad//64,192,64,device="npu")
    y=q.new_empty(6,pad)
    spec.bind("index_score6",[q,k,g,dots,y],pad)()
    actual=y.cpu()
    ref=(q.cpu().float()@k.cpu().float().T).view(6,32,pad)
    torch.testing.assert_close(dots.cpu().transpose(0,1).reshape_as(ref),ref,rtol=0,atol=0)
    a=(ref.relu().bfloat16().float()*g.cpu()[:,:,None]).bfloat16().float()
    b=torch.zeros(6,pad)
    for j in range(32):
        b+=a[:,j]
    print(width,int((actual!=b.bfloat16()).sum()),flush=True)
    torch.testing.assert_close(actual,b.bfloat16(),rtol=0,atol=0)

def check_select(pos,ratio,tied):
    pad=((pos+6)//ratio+127)//128*128
    q=torch.randint(-6,7,(192,128)).bfloat16().npu()
    k=torch.randint(-6,7,(pad,128)).bfloat16().npu()
    g=torch.randn(6,32).bfloat16().float().npu()
    if tied: g.zero_()
    dots=torch.empty(pad//64,192,64,device="npu")
    y=q.new_empty(6,pad)
    mask=torch.zeros(6,pad//8,device="npu",dtype=torch.int16)
    picks=torch.empty(6,512,device="npu",dtype=torch.int32)
    from engine.a3_attention import index_picks6
    shared={}
    for mode in (0,1,2):
        if mode==2: q.neg_()
        spec.bind("index_pick6",[q,k,g,dots,y,mask,picks],pos,ratio,pad,mode)()
        real=picks.cpu()
        if (pos+6)//ratio>512:
            got=index_picks6(spec,shared,q.view(1,6,32,128),k[None,:(pos+6)//ratio],
                             g.bfloat16(),pos,ratio,mode)
            torch.testing.assert_close(got[0].cpu(),real.long().sort(-1).values,rtol=0,atol=0)
        scores=y.cpu().float()
        live=mask.cpu().bool()
        for i,row in enumerate(scores):
            n=(pos+i+1)//ratio
            row[n:]=-torch.inf
            if mode==1:
                best=row.view(-1,8).amax(-1)
                best[(n-1)//8]=torch.inf
                want=best.argsort(descending=True,stable=True)[:min((n+7)//8,2048)]
                assert torch.equal(want.sort().values,live[i].nonzero().flatten()),(pos,i)
            if mode==2:
                row[~live[i].repeat_interleave(8)]=-torch.inf
            want=row.argsort(descending=True,stable=True)[:min(512,n)].sort().values
            torch.testing.assert_close(real[i,:len(want)].long(),want,rtol=0,atol=0)
            assert (real[i,len(want):]==-1).all()
        print("picks",pos,ratio,tied,mode,flush=True)

for case in [(507,1,False),(1021,2,False),(3963,1,False),(8191,2,True),(16383,1,True),(17384,1,False),(17385,1,True),(65530,1,False)]:
    check_select(*case)

