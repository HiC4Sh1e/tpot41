"""Compare resident embedding, Engram indices and journal with separate operators."""
import torch
from engine.a3_stream import Stream

@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.npu.set_device(0)
    torch.manual_seed(123)
    m=Stream('/model',1)
    m.enable_journal_embed()
    s=m.hash
    rope=torch.randn(512,64).npu()
    m.rings.normal_()
    m.bank.normal_()
    for pos in [0,1,125,126,127,128,129,506]:
        block=torch.tensor([0,1,42,127,50,m.embed_npu.size(0)-1]).roll(pos%6)
        m.hashes(torch.tensor([[3,4,pos]]))
        hist=s.history.clone()
        cursor=torch.tensor([pos],dtype=torch.int32,device='npu')
        window=torch.zeros_like(rope[:5])
        buffers=[m.rings,m.bank,m.journal,s.history,m.saved,s.table,block.npu(),
                 cursor,cursor.clone(),rope,window,*m.inputs.unbind(),m.tails]
        m.journal.zero_()
        m.spec.bind('graph_journal',buffers,6,512,pos,pos+6,0)()
        ref=[x.clone() for x in (m.journal,m.saved,window)]
        hashes=m.hashes(block[None])
        s.history.copy_(hist)
        for x in (m.journal,m.saved,window):
            x.zero_()
        dh,dp,dw,_=m.draft_start(block[0].item(),pos,rope)
        draft_ids=[block[0].item()]+[m.cfg.dspark_noise_token_id]*4
        torch.testing.assert_close(dh.cpu(),m.top['embed.weight'][draft_ids][None,:,None].expand_as(dh),atol=0,rtol=0)
        torch.testing.assert_close(dp.cpu(),torch.eye(4)[0].expand_as(dp),atol=0,rtol=0)
        torch.testing.assert_close(dw.cpu(),rope[pos:pos+5].cpu(),atol=0,rtol=0)
        window.copy_(dw)
        h,pre,indices=m.journal_embed(buffers,pos,pos+6,backed_up=True)
        expected=m.top['embed.weight'][block][None,:,None].expand_as(h)
        for name,a,b in zip(('journal','saved','rope','history','hidden','pre','hash'),
                (m.journal,m.saved,window,s.history,h,pre,indices),
                (*ref,hist,expected,torch.eye(4)[0].expand_as(pre),hashes)):
            torch.testing.assert_close(a.cpu(),b.cpu(),atol=0,rtol=0,msg=lambda e:f'{pos} {name}: {e}')
        # Ties within and across partitions must resolve to the first index.
        partial=pre.new_empty(32,8)
        for winners in ([0,63,4032],[4031,4032],[124991,129279],[129279],[]):
            logits=torch.randn(129280)
            bias=torch.randn(129280).bfloat16()
            if winners:
                logits[winners]=100
                bias[winners]=0
            m.spec.bind('markov_part',[logits.npu(),bias.npu(),partial])()
            expected_id=(logits+bias).argmax().item()
            buffers[6][-1]=-1
            mh,mp,mi=m.journal_embed(buffers,pos,pos+6,partial,backed_up=True)
            block[-1]=expected_id
            assert torch.equal(buffers[6].cpu(),block)
            torch.testing.assert_close(mh.cpu(),m.top['embed.weight'][block][None,:,None].expand_as(h),atol=0,rtol=0)
            torch.testing.assert_close(mp,pre,atol=0,rtol=0)
            assert torch.equal(mi,m.hashes(block[None]))
            s.history.copy_(hist)
        print('exact Markov ties, journal, history, rope, embedding, pre and hashes',pos)

if __name__=='__main__':
    main()
