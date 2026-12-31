"""Run on a free A3 with /model mounted. Covers real projections and selected KV rows."""
import os
from types import SimpleNamespace
import torch
from engine.a3_stream import Stream
from engine.a3_attention import NativeAttention,project,index_scores
from engine.a3_mx import calibrate,quant8
from engine.backbone import Attention,_rotate,_rmsnorm,_attend


def compare(name,a,b):
    a,b=a.float().cpu(),b.float().cpu()
    error=(a-b).norm()/b.norm().clamp_min(1e-10)
    print(name,'rel_l2',error.item(),'max',(a-b).abs().max().item(),'different',(a!=b).sum().item())
    assert error<0.01


@torch.inference_mode()
def main():
    torch.npu.set_device(int(os.getenv('TEST_DEVICE','8')))
    torch.set_num_threads(8)
    torch.manual_seed(41)
    m=Stream('/model',2)
    slots=torch.arange(512,device='npu')
    lut=calibrate().npu()
    quant=lambda x:quant8(m.spec,lut,x)
    rand=lambda *shape:torch.randn(*shape).bfloat16().npu()
    a=Attention(m.cfg,2,m.dense(2),m.shared,tp=1)
    x=quant(rand(1,1,5120))
    table=a.table[135:136]
    down=quant(rand(1,1,a.w['wo_b.weight'].size(1)))
    h=rand(1,1,4,5120)
    post,comb=rand(1,1,4).float(),rand(1,1,4,4).float()
    print('layer 2',a.qkv.shape,a.w['wo_b.weight'].shape,a.r,table.dtype,lut.numel())
    for split in (False,True):
        e=SimpleNamespace(spec=m.spec,luts={x.device:lut},indexed=True,split_k=split)
        f=NativeAttention(a,e,slots)
        qr,kv=f.front(x,table)
        q0,k0=project(x,a.qkv).split((1280,512),-1)
        compare('Q '+str(split),qr,quant(_rmsnorm(q0,a.w['q_norm.weight'],1e-20)))
        compare('KV '+str(split),kv,quant(_rotate(_rmsnorm(k0,a.w['kv_norm.weight'],1e-20),table)))
        mixed=comb.transpose(-1,-2)@h.float()
        ref=(mixed+post.unsqueeze(-1)*project(down,a.w['wo_b.weight']).float().unsqueeze(-2)).bfloat16()
        compare('out '+str(split),f.finish(h,project(down,f.out),post,comb),ref)
    q,ring,bank=rand(1,1,64,512),rand(1,128,512),rand(1,512,512)
    for length,r,idx in [(1,0,[]),(7,2,[0,1,2]),(31,1,[24,3,9,11]),(136,2,[67,42,16]),(512,1,list(range(512)))]:
        pos=slots[length-1:length]
        ids=torch.tensor(idx or [0],dtype=torch.int32,device='npu')
        out=f.attend(q,ring,bank,r,pos,table,ids)
        keys=ring[:,:length]
        if r:
            keys=torch.cat((keys,bank.index_select(1,ids.long())),1)
        y=_attend(_rotate(q,table),keys[:,None],None,f.sink)
        compare('indexed '+str(length),out,quant(_rotate(y,table,True)))


    iq,keys,gain=rand(1,1,32,128),rand(1,1024,128),rand(1,1,32)
    scores=index_scores(m.spec,iq,keys,gain)
    ref=(torch.bmm(iq[:,0],keys.transpose(1,2)).relu()*gain[:,0,:,None]).sum(1,keepdim=True)
    compare('index scores',scores,ref)
    picks=scores.topk(512).indices.sort().values.flatten()
    print('top512 overlap',len(set(picks.tolist()) & set(ref.topk(512).indices.flatten().tolist())))
    # Exercise the selector above the short-context graph limit with synthetic weights.
    a.w['indexer.weights_proj.weight']=rand(32,5120)
    reference=a._select(x,iq,135,keys)
    m.shared['a3_index_spec']=m.spec
    actual=a._select(x,iq,135,keys)
    print('selector identical',torch.equal(actual,reference))
    assert torch.equal(actual,reference)
    latent=rand(1,1024,512)
    out=f.attend(q,ring,latent,1,torch.tensor([1023],device='npu'),table,picks.int())
    visible=torch.cat([ring,latent.index_select(1,picks)],1)
    y=_attend(_rotate(q,table),visible[:,None],None,f.sink)
    compare('selected 512 of 1024',out,quant(_rotate(y,table,True)))


if __name__=='__main__':
    main()
