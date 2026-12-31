"""Teacher-force both draft widths on identical greedy prefixes."""
import time
import torch
from engine.a3_stream import Stream, Markov5
from engine.a3_resident import Resident
from engine.a3_moe import ExpertGraphs


def paired(m,prompt):
    m.hash.history.fill_(m.hash.pad)
    m.rings.zero_()
    m.bank.zero_()
    for i,(r,kv,_) in m.state.items():
        m.state[i]=(r,kv,None)
    m.start=time.monotonic()
    ids=m.tok.encode('<｜begin▁of▁sentence｜>'+prompt).ids
    pos=0
    ref=[]
    taps=[]
    drafts={5:[],7:[]}
    for j in range(24):
        anchor=m.forward(torch.tensor([ids]),pos)[0,-1].item()
        pos+=len(ids)
        ids=[anchor]
        ref.append(anchor)
        taps.append(m.taps.clone())
        if j<23:
            for k in drafts:
                m.draft_width=k
                block=m.draft(anchor,pos,torch.cat(taps,1)).tolist()
                assert block[0]==anchor
                drafts[k].append(block[1:])
    print('greedy',repr(prompt),ref)
    for k,rows in drafts.items():
        matches=[]
        for j,row in enumerate(rows):
            n=0
            for a,b in zip(row,ref[j+1:]):
                if a!=b:
                    break
                n+=1
            matches.append(n)
            print('prefix',k,j,row,n)
        commits=[]
        j=0
        while j<23:
            n=min(matches[j]+1,23-j)
            commits.append(n)
            j+=n
        print('paired',k,'first17',sum(n>0 for n in matches[:17]),'accepted17',sum(matches[:17]),
              'tau_sim',23/len(commits),'commits',commits)
    print('changed_first17',sum(a[0]!=b[0] for a,b in zip(drafts[5][:17],drafts[7])))


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.npu.set_device(0)
    m=Stream('/model',24)
    m.graph_enabled=True
    m.markov=Markov5('/model')
    r=m.resident=Resident(m,True,True)
    try:
        r.experts=ExpertGraphs(r,fused=True)
        r.enable_mx()
        for prompt in ('中国的首都是','The capital of France is','def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return'):
            paired(m,prompt)
    finally:
        r.close()


if __name__=='__main__':
    main()
