"""Check the A5 verifier geometry against an independent CPU reference."""
import torch
from engine.a3_spec import SpecA3
from engine.ops_attn import quantize_e4m3_e8m0

torch.set_num_threads(8)
torch.manual_seed(41)
spec=SpecA3()
def rounded(x):
    bits,s=quantize_e4m3_e8m0(x)
    return (bits.view(torch.float8_e4m3fn).float().view(-1,160,32)*
            torch.exp2(s.float()-127).unsqueeze(-1)).reshape_as(x).bfloat16()

w=torch.randn(16160,5120).bfloat16()
mx=torch.cat([rounded(v) for v in w.split(512)])
wn,mn=w.npu(),mx.npu()
for case in range(5):
    x=torch.randn(6,5120)
    if case==1: x.zero_()
    if case==2: x[:]=w[[0,31,32,15359,15360,16159]]
    if case==3: x[:,::2]*=1.e-5
    q=torch.empty_like(x,dtype=torch.bfloat16).npu()
    scores=torch.empty(32,6,512).npu()
    cand=torch.empty(32,24).npu()
    out=torch.empty(6,4,8).npu()
    inp=x.npu()
    spec.bind('verify_rank6',[inp,wn,mn,q,scores,cand,out],7)()
    ref=rounded(x)
    assert torch.equal(q.cpu(),ref), (q.cpu()!=ref).sum()
    logits=(ref.double()@mx.double().T).float()
    got=scores.cpu().view(32,6,16,32).permute(1,2,0,3).reshape(6,-1)[:,:16160]
    print('max abs error vs FP64 dot', (got-logits).abs().max().item())
    torch.testing.assert_close(got,logits,rtol=1.e-5,atol=1.e-4)
    stripes=torch.nn.functional.pad(logits,(0,224),value=-torch.inf).view(6,16,32,32).transpose(1,2).reshape(6,32,512)
    local=stripes.argsort(dim=-1,descending=True,stable=True)[:,:,:2]
    ids=local//32*1024+torch.arange(32)[None,:,None]*32+local%32
    ids=ids.reshape(6,64).sort().values
    best=ids.gather(1,logits.gather(1,ids).argsort(dim=-1,descending=True,stable=True)[:,:4])
    actual=out.cpu().view(torch.int32)[:,:,1]-7*16160
    assert torch.equal(actual,best),(actual,best)
    exact=(x[:,None,:]*w[best].float()).sum(-1)
    torch.testing.assert_close(out.cpu()[:,:,0],exact,rtol=1.e-5,atol=2.e-4)
    print('MX exact, score and rescore close, candidate IDs exact',case,flush=True)
