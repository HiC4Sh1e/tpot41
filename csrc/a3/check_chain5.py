"""A3 mixed chain against FP32 reference using actual Flash Markov weights."""
import torch
from engine.a3_stream import Stream
from engine.a3_spec import Markov5

@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.npu.set_device(0)
    torch.manual_seed(321)
    m=Stream('/model',1)
    m.enable_journal_embed()
    m.markov=Markov5('/model')
    m.hashes(torch.tensor([[77,11,5]]))
    hist=m.hash.history.clone()
    head=m.markov.head.cpu().float()
    embed=m.markov.embed.cpu().float()
    block=torch.empty(6,dtype=torch.long,device='npu')
    for i in range(20):
        anchor=(i*47003)%129280
        logits=torch.randn(5,129280)
        if i==16:
            head.zero_()
            m.markov.head.zero_()
        if i>=16:
            logits[:,[4095,4096,122880,129279]]=100
            if i==17: logits[:,[4096,129279]]=float('nan')
            if i==18: logits[:,129279]=101
            if i==19: logits.zero_()
        ref=[anchor]
        for row in logits:
            ref.append(int((row+head.mv(embed[ref[-1]])).argmax()))
        h,p,hashes=m.chain5_input(anchor,logits.npu(),block)
        print(i,block.tolist(),ref,flush=True)
        assert block.tolist()==ref
        torch.testing.assert_close(h.cpu(),m.top['embed.weight'][ref][None,:,None].expand_as(h),atol=0,rtol=0)
        torch.testing.assert_close(p.cpu(),torch.eye(4)[0].expand_as(p),atol=0,rtol=0)
        assert torch.equal(hist,m.hash.history)
        assert torch.equal(hashes,m.hashes(torch.tensor([ref])))
        m.hash.history.copy_(hist)
    print('exact chain5, embedding, pre, history and hash')
if __name__=='__main__':
    main()
