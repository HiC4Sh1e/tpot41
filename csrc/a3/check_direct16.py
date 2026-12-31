"""Compare fused expert graphs using a single 16-device weight load."""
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
    m.resident=Resident(m,False)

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

    from engine.a3_moe import ExpertGraphs
    cases=[('1+1=',16),('The capital of France is',12),('中国的首都是',32)]
    baseline=[]
    try:
        for direct,hc in ((False,False),(False,True),(True,False),(True,True)):
            print('direct',direct,'hc',hc)
            m.resident.experts=ExpertGraphs(m.resident,fused=True,direct_mv=direct,exact_hc=hc)
            for rep in range(2):
                for j,(prompt,n) in enumerate(cases):
                    out=run(prompt,n,True)
                    if not direct and not hc and rep==0:
                        baseline.append(out)
                    else:
                        ref=baseline[j]
                        diff=next((k for k,(a,b) in enumerate(zip(out,ref)) if a!=b),
                                  min(len(ref),len(out)) if len(ref)!=len(out) else None)
                        print('match',out==ref,'first_diff',diff)
                        if not direct and out!=ref:
                            raise AssertionError((prompt,diff))
            m.resident.experts.close()
            m.resident.experts=None
    finally:
        m.resident.close()


if __name__=='__main__':
    main()
