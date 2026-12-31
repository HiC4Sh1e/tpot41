"""Compare the six Draft input projection boundaries on all MTP layers."""
import torch
import torch.nn.functional as F
from engine.a3_stream import Stream
from engine.a3_draft import draft_project5,draft_qkv5
from engine.a3_mx import calibrate,quant8
from engine.backbone import _rmsnorm,_rotate,_rope_table


@torch.inference_mode()
def check():
    torch.manual_seed(41)
    torch.set_num_threads(8)
    m=Stream('/model',4)
    lut=calibrate().npu()
    table=_rope_table(m.cfg,False,lut.device)
    print('epsilon',m.cfg.norm_eps)
    def quant(x):
        return quant8(m.spec,lut,x)
    failures=0
    for j in range(3):
        w=m.dense(('mtp',j))
        weight=torch.cat((w['attn.wq_a.weight'],w['attn.wkv.weight']))
        wb=w['attn.wq_b.weight']
        norm=torch.cat((w['attn.q_norm.weight'],w['attn.kv_norm.weight'])).float()
        for pos in (0,1,6,124,128,256):
            angles=table[pos:pos+5]
            x=torch.randn((1,5,5120),device=lut.device).bfloat16()
            qx=quant(x)
            joint=F.linear(qx,weight)
            qr,kv=joint.split((1280,512),-1)
            qr=quant(_rmsnorm(qr,norm[:1280],m.cfg.norm_eps))
            kv=quant(_rotate(_rmsnorm(kv,norm[1280:],m.cfg.norm_eps),angles))
            q=F.linear(qr,wb).view(1,5,64,512)
            expect=(qx,joint,qr,kv,q,_rotate(q,angles))
            assert torch.equal(joint,draft_qkv5(m.spec,lut,x,weight))
            got=draft_project5(m.spec,lut,x,weight,norm,angles,wb,True)
            diff=[int((a!=b).sum()) for a,b in zip(expect,got)]
            live=min(128,pos+1)
            bank=torch.randn((1,live,3,512),device=lut.device).bfloat16()
            rot,full=draft_project5(m.spec,lut,x,weight,norm,angles,wb,history=bank,stage=j)
            diff.extend([int((rot!=expect[-1].float()).sum()),int((full!=torch.cat((bank[:,:,j],kv),1).float()).sum())])
            failures+=sum(diff)
            print(j,pos,diff)
    assert not failures,failures


if __name__=='__main__':
    check()
