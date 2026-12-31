"""Reuse a single 16-device load across greedy and speculative comparisons."""
from argparse import Namespace
import torch
from engine.a3_stream import Stream, generate
from engine.a3_resident import Resident


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.npu.set_device(0)
    m=Stream('/model',24)
    m.graph_enabled=True
    m.resident=Resident(m,True)

    def run(prompt,n,graph=False,draft=False):
        print('case',prompt,n,'graph',graph,'draft',draft,flush=True)
        m.hash.history.fill_(m.hash.pad)
        m.rings.zero_()
        m.bank.zero_()
        for i,(ring,kv,_) in m.state.items():
            m.state[i]=(ring,kv,None)
        args=Namespace(model='/model',profile=True,dspark=draft,tokens=n,decode_graph=graph)
        ids=m.tok.encode('<｜begin▁of▁sentence｜>'+prompt).ids
        return generate(m,args,ids)

    try:
        a=run('1+1=',16,True)
        b=run('The capital of France is',12,True)
        cn=run('中国的首都是',32,True)
        from engine.a3_moe import ExpertGraphs
        from engine.backbone import _sinkhorn
        print('baseline expert graph')
        experts=m.resident.experts=ExpertGraphs(m.resident)
        assert run('1+1=',16,True)==a
        assert run('The capital of France is',12,True)==b
        assert run('中国的首都是',32,True)==cn
        experts.close()
        m.resident.experts=None
        print('fused MoE expert graph')
        experts=m.resident.experts=ExpertGraphs(m.resident,fused=True)
        from engine.backbone import _quant
        peaks=torch.arange(32640).short().view(torch.bfloat16)[:,None]
        x=(peaks.float()*torch.linspace(-1,1,32)).bfloat16().npu()
        torch.testing.assert_close(experts.quant(x),_quant(x),atol=0,rtol=0,equal_nan=True)
        print('Matched 32640 MX groups')
        for scale in (0,1,3,10,25,50):
            x=torch.randn(1,1,4,4,device='npu')*scale
            torch.testing.assert_close(experts.balance(x,20,1e-6),_sinkhorn(x,20,1e-6),
                                       atol=2e-6,rtol=1e-5)
        for i in (0,15,39,0):
            ids=torch.randperm(384)[:6].view(1,6).npu()
            x=torch.randn(1,5120,device='npu',dtype=torch.bfloat16)
            weights=torch.rand(1,6,device='npu')
            y=torch.zeros_like(x,dtype=torch.float32)
            ref=m.resident.run(i,x,ids,weights,y)
            for part in experts.run(i,x,ids,weights):
                y=y+part.float()
            torch.testing.assert_close(y,ref,rtol=0,atol=0)
        print('Matched dynamic experts and 6 Sinkhorn cases')
        for _ in range(2):
            assert run('1+1=',16,True)==a
            assert run('The capital of France is',12,True)==b
            print('Matched 28 greedy IDs')
        assert run('中国的首都是',32,True)==cn
        print('Matched 32 Chinese IDs')
        experts.approx_sinkhorn=True
        assert run('1+1=',16,True)==a
        assert run('The capital of France is',12,True)==b
        print('Matched 28 approximate mode IDs on short prompts')
        experts.close()
        m.resident.experts=None
        c=run('1+1=',16,draft=True)
        d=run('1+1=',16)
        m.resident.enable_mx()
        assert run('1+1=',16,draft=True)==c
        print('Matched 16 fast draft IDs')
    finally:
        m.resident.close()
    assert a[:8]==[20,201,20,13,20,31,22,201],a
    assert b==[11111,16,660,270,3584,294,3980,14,270,7213,6102,769],b
    assert a==d==c,(a,d,c)
    print('Matched both single-device prefixes and 16 multi-device IDs')


if __name__=='__main__':
    main()
