import torch, torch_npu
from engine.a3_spec import SpecA3, Markov5
torch.set_num_threads(2)
torch.npu.set_device(0)
op=SpecA3()
def dev(a,dtype=torch.long):
    return torch.tensor(a,dtype=dtype,device='npu')
def i32(x):
    return dev([x],torch.int32)
block=dev([9,1,2,3,4,5])
target=dev([1,2,3,4,5,6])
cursor,keep,accepted=i32(0),i32(0),i32(0)
log=dev([0]*16,torch.int32)
token,words=dev([9]),dev([-1]*16)
decide=op.bind('spec_decide',[block,target,cursor,keep,accepted,log],6,120,136)
publish=op.bind('spec_publish',[target,cursor,keep,token,words,token,log],6,120,136)
for pos in [119,120,127,134,135,136]:
    for hit in range(6):
        cursor.fill_(pos)
        block.copy_(dev([9]+list(range(1,hit+1))+[0]*(5-hit)))
        words.fill_(-1)
        decide()
        publish()
        n=min(1+hit,136-pos) if 120<=pos<136 else 0
        assert (cursor.item(),keep.item(),accepted.item())==(pos+n,n,min(hit,n)),(pos,hit,cursor,keep,accepted)
        if n:
            assert token.item()==n and log[pos-120].item()==8*n+min(hit,n)
            assert words[pos-120:pos-120+n].tolist()==list(range(1,n+1))
print('commit 36 OK')
model=Markov5('/model')
torch.manual_seed(11)
logits=torch.randn(5,129280).npu()
token.fill_(234)
def step():
    model(token,logits,block)
step()
print('markov',block.tolist())
def bench(fn):
    s=torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(s):
        for _ in range(4): fn()
        g=torch.npu.NPUGraph()
        with torch.npu.graph(g,stream=s):
            for _ in range(10): fn()
        g.replay()
        a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(100): g.replay()
        b.record()
        s.synchronize()
        return a.elapsed_time(b)
print('Markov5 graph us',bench(step))
ref=[234]
head=model.head.cpu().float()
for row in logits.cpu():
    bias=head@model.embed[ref[-1]].cpu().float()
    ref.append(int((row+bias).argmax()))
print('cpu fp32',ref)
assert block.tolist()==ref
cap=256
def buf(n):
    return torch.randint(1,30000,(n,),dtype=torch.int16).npu()
ring=buf(40*128*512)
bank=buf(5*cap//2*640)
journal=buf(6*(40*512+4*640))
hist,saved,table=dev([9,8,7]),dev([0]*3),dev(list(range(16,272)))
ids=dev([11,12,13,14,15,16])
rope=torch.randn(cap,64).npu()
window=torch.empty_like(rope[:5])
xs=[buf(6*5120) for _ in range(3)]
tails=buf(3*5120)
backup,restore=[op.bind('graph_journal',[ring,bank,journal,hist,saved,table,ids,cursor,keep,rope,window,*xs,tails],6,cap,120,136,r) for r in (0,1)]
for pos in [126,127]:
    for n in range(7):
        cursor.fill_(pos)
        keep.fill_(n)
        hist.copy_(dev([9,8,7]))
        original=ring.cpu()
        base=bank.cpu()
        backup()
        assert torch.equal(window.cpu(),rope[pos:pos+5].cpu())
        ring.zero_()
        bank.zero_()
        hist.zero_()
        restore()
        assert hist.tolist()==([9,8,7]+[27+i for i in range(n)])[-3:]
        expected=torch.zeros_like(original).view(40,128,512)
        for i in range(n,6):
            j=(pos+i)%128
            expected[:,j]=original.view_as(expected)[:,j]
        assert torch.equal(ring.cpu(),expected.flatten())
        expected=torch.zeros_like(base)
        for l,r in enumerate((2,2,2,1)):
            for j in range((pos+n)//r,(pos+6)//r):
                off=l*(cap//2)*640
                for a,w in [(off+j*512,512),(off+cap//r*512+j*128,128)]:
                    expected[a:a+w]=base[a:a+w]
        assert torch.equal(bank.cpu(),expected)
        if n and (pos+n)%2:
            assert torch.equal(tails.cpu(),torch.cat([x.cpu().view(6,-1)[n-1] for x in xs]))
        ring.copy_(original)
        bank.copy_(base)
print('journal 14 OK')
keep.fill_(2)
print('backup restore graph us',bench(lambda:(backup(),restore())))
from engine.backbone import HashState
from engine.checkpoint import load_config
from tokenizers import Tokenizer
state=HashState(load_config('/model'),Tokenizer.from_file('/model/tokenizer.json'),torch.device('cpu'))
for length in [1,2,6,65]:
    input_ids=torch.randint(0,120000,(1,length))
    previous=state.history.clone()
    expected=state.compute_prefill(input_ids,state.position)
    args=[x.npu() for x in [input_ids,state.table,previous,previous.clone(),state.limbs,state.moduli,state.origins,torch.empty_like(expected)]]
    compute=op.bind('engram_hash4',args,1,length)
    compute()
    assert torch.equal(args[7].cpu(),expected)
    assert torch.equal(args[3].cpu(),state.history)
print('Engram hash and history OK')

from engine.a3_stream import unpack
# All 256 packed bytes, three consecutive scale groups per row pattern.
packed=torch.arange(256,dtype=torch.uint8).repeat(3,1)
scale=torch.tensor([124,127,132],dtype=torch.uint8).repeat_interleave(16)
dst=torch.empty(3,512,dtype=torch.bfloat16)
unpack(packed.data_ptr(),scale.data_ptr(),dst.data_ptr(),scale.numel())
levels=torch.tensor([0,.5,1,1.5,2,3,4,6])
levels=torch.cat([levels,-levels])
indexes=torch.stack([packed%16,packed>>4],-1).long().flatten(1)
expected=levels[indexes]*torch.tensor([.125,1,32])[:,None]
assert torch.equal(dst.float(),expected)
print('MXFP4 nibble order and E8M0 scales OK')

from engine.a3_stream import project
# Distinct matrices per route, two projections sharing each input.
gen=torch.Generator().manual_seed(7)
for k in (32,2304,5120):
    codes=torch.randint(256,(4,16,k//2),dtype=torch.uint8,generator=gen)
    scales=torch.randint(119,131,(4,16,k//32),dtype=torch.uint8,generator=gen)
    refs=[a.data_ptr() for pair in zip(codes,scales) for a in pair]
    x=torch.randn(2,k,generator=gen).bfloat16()
    raw=torch.stack((codes%16,codes>>4),-1).long().flatten(2)
    w=levels[raw]*(2.**(scales.float()-127)).repeat_interleave(32,dim=2)
    ref=(w*x.repeat_interleave(2,dim=0)[:,None].float()).sum(-1)
    got=project(refs,x,16,2,4).float()
    torch.testing.assert_close(got,ref,rtol=.0041,atol=.002)
print('Packed BF16 projections OK')

# Reuse a single graph with changed weights and aliased pre across layers.
from engine.a3_stream import Stream, HC
stream=Stream.__new__(Stream)
stream.graphs={}
stream.graph_enabled=True
cfg=load_config('/model',512)
for t in (1,5,6):
    pre=torch.rand(1,t,4).npu()
    for _ in range(3):
        h=torch.randn(1,t,4,cfg.dim).bfloat16().npu()
        hc=HC(cfg,{'hc_attn_fn':torch.randn(24,4*cfg.dim).npu()*.01,
                   'hc_attn_base':torch.randn(24).npu(),
                   'hc_attn_scale':torch.rand(3).npu(),
                   'attn_norm.weight':torch.rand(cfg.dim).npu()},'attn')
        expected=hc.prepare_ref(h,pre)
        actual=stream.prepare(hc,h,pre)
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a.cpu(),b.cpu(),rtol=0,atol=0)
        pre=actual[1]
print('HC graph matches eager for 1/5/6 positions OK')

from engine.a3_resident import expand,linear
for k in (2304,5120):
    codes=torch.randint(256,(256,k//2),dtype=torch.uint8,generator=gen)
    scales=torch.randint(117,122,(256,k//32),dtype=torch.uint8,generator=gen)
    w=torch.empty(256,k,dtype=torch.int8)
    s=torch.empty_like(scales,dtype=torch.bfloat16)
    expand(codes.data_ptr(),scales.data_ptr(),w.data_ptr(),s.data_ptr(),s.numel())
    ref=torch.empty_like(w,dtype=torch.bfloat16)
    unpack(codes.data_ptr(),scales.data_ptr(),ref.data_ptr(),s.numel())
    assert torch.equal(w.float()*s.float().repeat_interleave(32,1),ref.float())
    x=torch.randn(1,k,generator=gen).bfloat16()
    got=linear(x.npu(),(w.npu(),s.npu())).cpu().float()
    torch.testing.assert_close(got,x.float()@ref.float().T,rtol=.01,atol=.002)
print('Resident W8A16 projections OK')
