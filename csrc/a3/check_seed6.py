'''Check accepted-prefix equivalence of the six-row Seed kernel on MTP weights.'''
import torch
import torch.nn.functional as F
from engine.a3_stream import Stream
from engine.a3_mx import calibrate,quant8
from engine.backbone import _rmsnorm,_rotate,_rope_table


@torch.inference_mode()
def check():
    torch.manual_seed(41)
    torch.set_num_threads(4)
    m=Stream('/model',4)
    dev=m.head.device
    lut=calibrate().to(dev)
    def quant(x):
        return quant8(m.spec,lut,x)
    layers=[m.dense(('mtp',j)) for j in range(3)]
    w=layers[0]['main_proj.weight']
    scale=layers[0]['main_norm.weight'].float()
    wkv=torch.cat([s['attn.wkv.weight'] for s in layers])
    norm=torch.stack([s['attn.kv_norm.weight'].float() for s in layers])
    rope=_rope_table(m.cfg,False,dev)
    raw=w.new_empty(6,5120,dtype=torch.float32)
    main=w.new_empty(6,5120)
    dst=w.new_empty(1,6,3,512)
    buffers=[w,raw,scale,main,wkv,w.new_empty(6,1536,dtype=torch.float32),norm,dst]
    desc=torch.tensor([x.data_ptr() for x in buffers],device=dev,dtype=torch.int64)
    errors=[0,0,0,0]
    for j in range(24):
        seed=torch.randn(1,6,15360,device=dev).bfloat16()
        if j%2:
            seed=quant(seed)
        angles=rope[j:j+6]
        m.spec.bind("seed_all6",[seed,desc,angles,lut],lut.numel(),6)()
        for n in range(1,7):
            y=F.linear(seed[:,:n],w)
            q=quant(_rmsnorm(y,scale,m.cfg.norm_eps))
            z=F.linear(q,wkv).unflatten(-1,(3,512))
            expected=quant(_rotate(_rmsnorm(z,norm,m.cfg.norm_eps),angles[:n]))
            for i,(a,b) in enumerate([(raw[:n].bfloat16(),y[0]),(main[:n],q[0]),
                                      (buffers[5][:n].bfloat16(),z[0].flatten(-2)),(dst[:,:n],expected)]):
                errors[i]+=int((a!=b).sum())
        if j in (0,1,23):
            print("sample",j,"projection/norm/wkv/kv errors",errors,flush=True)
    assert not any(errors)


if __name__=="__main__":
    check()
