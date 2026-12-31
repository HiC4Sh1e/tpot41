"""Compare every logit and proposal against CPU FP32 with A5-rounded weights."""
import torch
from engine.a3_stream import Stream, _quant
from engine.a3_spec import Markov5

@torch.inference_mode()
def main():
    torch.set_num_threads(12)
    torch.npu.set_device(0)
    torch.manual_seed(782)
    m=Stream('/model',1)
    m.enable_journal_embed()
    m.enable_draft_head()
    m.markov=Markov5('/model')
    head=m.markov.head.cpu().float()
    embed=m.markov.embed.cpu().float()
    w=m.draft_head_mx.cpu().float()
    block=torch.empty(6,dtype=torch.long,device='npu')
    tile=torch.empty(16,5,8192,device='npu')
    from engine.ops_attn import quantize_e4m3_e8m0
    for i in range(10):
        x=_quant(torch.randn(5,5120)).bfloat16()
        if i>=5:
            h=torch.randn(1,5,4,5120).bfloat16()
            pre=torch.randn(1,5,4)
            norm=torch.randn(5120)
            if i==9: h.zero_()
            ff=torch.randn(1,5,5120).bfloat16()
            post=torch.randn(1,5,4)
            comb=torch.randn(1,5,4,4)
            if i==9: ff.zero_()
            z=0
            for j in range(4):
                a,b,c,d=(h.float()*comb[...,j,None]).unbind(2)
                mix=(a+b)+(c+d)+post[...,j,None]*ff.float()
                z=z+mix.bfloat16().float()*pre[...,j,None]
            z=z.view(5,5120).bfloat16().float()
            # Follow the A5 head epilogue reduction across 64 shards.
            sq=z.square().reshape(5,64,80)
            sq[:,:,:16]+=sq[:,:,64:]
            parts=sq[:,:,:64].contiguous().reshape(5,64,8,8)
            def sum8(v):
                for width in (4,2,1):
                    v=v[..., :width]+v[..., width:]
                return v.squeeze(-1)
            shards=sum8(sum8(parts)).reshape(5,8,8)
            ss=sum8(sum(shards.unbind(1))).unsqueeze(-1)
            z=z*(1/torch.sqrt(ss*(1/5120)+1.e-20))*norm
            raw,sc=quantize_e4m3_e8m0(z.bfloat16())
            x=(raw.view(torch.float8_e4m3fn).float().view(5,160,32)*torch.exp2(sc.float()-127).unsqueeze(-1)).view(5,5120).bfloat16()
        ref=x.float()@w.T
        ids=[i*24671%129280]
        for row in ref:
            ids.append(int((row+head.mv(embed[ids[-1]])).argmax()))
        if i<5:
            hx=x.npu()
            m.chain5_input(ids[0],tile,block,hx)
        else:
            hx=torch.empty_like(x,device='npu')
            m.chain5_input(ids[0],tile,block,hx,(h.npu(),pre.npu(),norm.npu(),ff.npu(),post.npu(),comb.npu()))
            print('head input mismatches',int((hx.cpu()!=x).sum()))
            torch.testing.assert_close(hx.cpu(),x,atol=0,rtol=0)
        actual=tile.cpu().transpose(0,1).reshape(5,-1)[:,:129280]
        print(i,'max abs',float((actual-ref).abs().max()),block.tolist(),ids)
        torch.testing.assert_close(actual,ref,atol=2e-5,rtol=2e-5)
        assert block.tolist()==ids
    print('verified all head scores and five proposals per case')
if __name__=='__main__':
    main()
