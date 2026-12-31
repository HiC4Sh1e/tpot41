"""Check native index projections, rotary and FP4 against Flash layer weights."""
import torch
import torch.nn.functional as F
from engine.a3_stream import Stream
from engine.backbone import _rmsnorm,_rotate,_rope_table,_quant

torch.manual_seed(41)
torch.set_num_threads(4)
m=Stream('/model',4)
dev=m.head.device
rope=_rope_table(m.cfg,True,dev)
peak=torch.arange(32768).short().view(torch.bfloat16).float().to(dev)
lut=2.**(peak.clamp_min(6.*2.**-126)/6.).log2().ceil()
for layer,ratio in [(2,2),(20,1)]:
    w=m.dense(layer)
    wq,wk,wg,norm=[w['attn.indexer.'+k+'.weight'].contiguous() for k in ['wq_b','wk','weights_proj','k_norm']]
    norm=norm.float()
    rows=6//ratio
    print(layer,[(v.shape,v.dtype) for v in (wq,wk,wg,norm)])
    assert all(v.dtype==torch.bfloat16 for v in [wq,wk,wg])
    for pos in range(300,506):
        qr=_quant(torch.randn(6,1280,device=dev).bfloat16())
        latent=torch.randn(rows,512,device=dev).bfloat16()
        x=_quant(torch.randn(6,5120,device=dev).bfloat16())
        tmp=torch.empty(25536,device=dev)
        q=x.new_empty(1,6,32,128)
        key=x.new_empty(1,rows,128)
        gain=tmp.new_empty(6,32)
        table=rope[pos//ratio*ratio:][:6]
        angles=rope[pos:pos+6]
        m.spec.bind("index_project6",[qr,latent,x,wq,wk,wg,norm,angles,table,lut,tmp,q,key,gain],rows,ratio)()
        fq=F.linear(qr,wq).view_as(q)
        fk=F.linear(latent,wk).view_as(key)
        fg=F.linear(x,wg)
        for label,y,z in [('q',tmp[:24576].view_as(q).bfloat16(),fq),
                ('k',tmp[24576:24576+128*rows].view_as(key).bfloat16(),fk),
                ('gain',gain,fg.float()/64),
                ('key',key,_quant(_rotate(_rmsnorm(fk,norm,m.cfg.norm_eps),table[::ratio]),4,32)),
                ('query',q,_quant(_rotate(fq,angles),4,32))]:
            if not torch.equal(y,z):
                print(layer,pos,label,(y!=z).sum().item())
                torch.testing.assert_close(y,z,atol=0,rtol=0)
    print(layer,'passed 206 positions')
