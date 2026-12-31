import torch
import torch_npu
from engine.a3_spec import SpecA3
from engine.backbone import _collapse, _sinkhorn

def test_bridges():
    torch.manual_seed(41)
    spec = SpecA3()
    for r,name in [(7,"draft_bridge7"),(8,"target_bridge8")]:
        def rand(*shape):
            return torch.randn(1,r,*shape,device="npu")
        logits=rand(4,4)
        c=torch.empty_like(logits)
        spec.bind(f"balance{r}",[logits.softmax(-1)+1e-6,c])()
        torch.testing.assert_close(c.cpu(),_sinkhorn(logits,20,1e-6).cpu(),atol=1e-6,rtol=0)
        mixed,ff,post,pre=rand(4,5120),rand(5120).bfloat16(),rand(4),rand(4)
        dst,raw=torch.empty_like(mixed,dtype=ff.dtype),torch.empty_like(ff)
        spec.bind(name,[mixed,ff,post,pre,dst,raw])()
        ref=(mixed+post.unsqueeze(-1)*ff.float().unsqueeze(-2)).bfloat16()
        assert torch.equal(dst.cpu(),ref.cpu())
        assert torch.equal(raw.cpu(),_collapse(ref,pre).cpu())
        print(name,"PASS")

def test_commit8():
    from types import SimpleNamespace
    from engine.a3_target40 import Target40
    steps=torch.arange(8,device="npu")
    rings=torch.zeros(40,1,128,512,dtype=torch.bfloat16,device="npu")
    saved=steps[None,:3].clone()
    state=SimpleNamespace(table=steps*9,history=saved.clone())
    model=SimpleNamespace(mix40=False,nativepv=False,loop40=False,hash=state,
                          verify_offsets=steps,rings=rings,saved=saved)
    plan=Target40(model)
    from engine.a3_stream import Stream
    m=Stream.__new__(Stream)
    m.spec=SpecA3()
    m.hash,m.saved,m.rings=state,saved,rings
    m.cfg=SimpleNamespace(dspark_noise_token_id=3)
    m.embed_npu=torch.randn(8,5120).bfloat16().npu()
    for mismatch in range(1,9):
        for limit in (1,4,8):
            slots=(steps+125)%128
            rings.fill_(1)
            pred=(steps+1)%8
            pred[mismatch-1]=0
            n=min(limit,mismatch)
            old=torch.zeros_like(rings.index_select(2,slots))
            packet=plan.commit8(steps,pred,slots,old,limit)
            assert packet.cpu().tolist()==[n]+pred.cpu().tolist()
            assert state.history.cpu().tolist()==[([0,1,2]+[9*j for j in range(n)])[-3:]]
            got=rings.index_select(2,slots).cpu()
            assert (got[:,:,:n]==1).all() and (got[:,:,n:]==0).all()
            expected=state.history.cpu().clone()
            rings.fill_(1)
            state.history.zero_()
            native=m.commit_native8(steps,pred,125,old,limit)
            assert torch.equal(native.cpu(),packet.cpu())
            assert torch.equal(expected,state.history.cpu())
            assert torch.equal(got,rings.index_select(2,slots).cpu())
            h,pre=m.next_draft8
            ids=[pred[n-1].item()]+[3]*6
            assert torch.equal(h.cpu(),m.embed_npu.cpu()[ids][None,:,None].expand_as(h))
            assert torch.equal(pre.cpu(),torch.eye(4)[0].expand_as(pre))
    plan.close()
    print("commit8 PASS")

def test_journal8():
    from types import SimpleNamespace
    from engine.a3_stream import Stream
    m=Stream.__new__(Stream)
    m.spec=SpecA3()
    m.rings=torch.randn(40,1,128,512).bfloat16().npu()
    m.embed_npu=torch.randn(64,5120).bfloat16().npu()
    m.hash=SimpleNamespace(table=torch.randperm(64).npu(),
        limbs=torch.randint(0,2**21,(64,24),dtype=torch.int32).npu(),
        moduli=torch.randint(1000,2000,(2,24)).npu(),
        origins=torch.arange(48).view(2,24).npu())
    for pos in (0,121,124,127,128,65408):
        prev=torch.randint(0,64,(1,3)).npu()
        m.hash.history=prev.clone()
        m.saved=torch.zeros_like(prev)
        block=torch.randperm(64)[:8].npu()
        old,(h,pre,hashes)=m.journal8(block,pos)
        assert torch.equal(m.saved.cpu(),prev.cpu())
        assert torch.equal(m.hash.history.cpu(),prev.cpu())
        assert torch.equal(old.cpu(),m.rings.cpu()[:,:,(pos+torch.arange(8))%128])
        assert torch.equal(h.cpu(),m.embed_npu.cpu()[block.cpu()][None,:,None].expand_as(h))
        assert torch.equal(pre.cpu(),torch.eye(4)[0].expand_as(pre))
        assert torch.equal(hashes,m.hashes(block.view(1,8)))
    print("journal8 PASS")

if __name__=="__main__":
    test_journal8()
    test_bridges()
    test_commit8()
