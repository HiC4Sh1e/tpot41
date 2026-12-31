"""Compare attention graphs on a spare A3 with Arm experts, or with RESIDENT16=1."""
import os
from engine.a3_attention import configure
from argparse import Namespace
import torch
from engine.a3_stream import Stream, generate
from engine.a3_resident import Resident


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    resident=os.getenv('RESIDENT16')=='1'
    torch.npu.set_device(0 if resident else int(os.getenv('TEST_DEVICE','8')))
    m=Stream('/model',24)
    m.graph_enabled=True
    if resident:
        m.resident=Resident(m,False)
    else:
        m.threads=16

    def run(prompt,n,graph=False,draft=False):
        print('case',prompt,n,'graph',graph,'draft',draft,flush=True)
        m.hash.history.fill_(m.hash.pad)
        m.rings.zero_()
        m.bank.zero_()
        for i,(ring,kv,_) in m.state.items():
            m.state[i]=(ring,kv,None)
        args=Namespace(model='/model',profile=False,dspark=draft,tokens=n,decode_graph=graph)
        ids=m.tok.encode('<｜begin▁of▁sentence｜>'+prompt).ids
        return generate(m,args,ids)

    from engine.a3_moe import ExpertGraphs
    cases=[('1+1=',8),('中国的首都是',16)]
    baseline=[]
    try:
        if resident:
            m.resident.experts=ExpertGraphs(m.resident,fused=True,exact_hc=True)
        for mode in ('base','front','indexed','split'):
            print('mode',mode,'resident',resident)
            if mode!='base':
                configure(m,mode!='front',mode=='split')
            for j,(prompt,n) in enumerate(cases):
                out=run(prompt,n,True)
                if mode=='base':
                    baseline.append(out)
                else:
                    ref=baseline[j]
                    diff=next((k for k,(a,b) in enumerate(zip(out,ref)) if a!=b),
                              min(len(ref),len(out)) if len(ref)!=len(out) else None)
                    print('match',out==ref,'first_diff',diff)
    finally:
        if resident:
            m.resident.close()


if __name__=='__main__':
    main()
