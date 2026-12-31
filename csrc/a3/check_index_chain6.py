"""Check fused index production and a consumer using the saved picks."""
import torch
from engine.a3_spec import SpecA3
torch.manual_seed(41)
torch.set_num_threads(4)
spec=SpecA3()
def bf(*s): return torch.randn(*s,dtype=torch.bfloat16,device='npu')
def floats(*s): return torch.empty(*s,dtype=torch.float32,device='npu')
peak=torch.arange(32768).short().view(torch.bfloat16).float().npu()
lut=2.**(peak.clamp_min(6.*2.**-126)/6.).log2().ceil()
for pos,r in [(509,1),(1023,2),(16383,1),(65530,1)]:
    pad=((pos+6)//r+127)//128*128
    qr,x=bf(6,1280),bf(6,5120)
    latent=bf(6//r,512)
    wq,wk,wg=bf(4096,1280),bf(128,512),bf(32,5120)
    norm,rope=bf(128).float(),bf(pos+6,64).float()
    tmp,q,keys,gain=floats(25536),bf(192,128),bf(pad,128),floats(6,32)
    scratch,scores=floats(pad,192),bf(6,pad)
    blocks=torch.zeros(6,pad//8,dtype=torch.int16,device='npu')
    ids=torch.empty(6,512,dtype=torch.int32,device='npu')
    ring,kv,mem=bf(128,512),bf(6,512),bf(pad,512)
    bank=floats(6,640,512)
    mode=int(pad>16384)
    bufs=[latent,wq,wk,wg,norm,rope,lut,tmp,q,keys,gain,scratch,scores,blocks,ids]
    for produce in [True,False]:
        old=ring.clone()
        ptr=[v.data_ptr() for v in bufs]+[mode]
        if not produce: ptr[1]=0
        desc=torch.tensor(ptr,dtype=torch.long,device='npu')
        spec.bind("index_chain6",[desc,qr,x,ring,kv,mem,bank],pos,r)()
        ref=bank.clone()
        if produce:
            saved=[v.clone() for v in [q,keys,gain,scores,blocks,ids]]
            spec.bind("index_project6",[qr,latent,x,wq,wk,wg,norm,rope[pos:],rope[pos//r*r:],lut,tmp,q,keys[pos//r:],gain],6//r,r)()
            spec.bind("index_pick6",[q,keys,gain,scratch,scores,blocks,ids],pos,r,pad,mode)()
            for v,z in zip(saved,[q,keys,gain,scores,blocks,ids]):
                torch.testing.assert_close(v,z,rtol=0,atol=0)
        spec.bind("index_bank6",[old,kv,mem,ids,bank],pos,r)()
        torch.testing.assert_close(ref,bank,rtol=0,atol=0)
        torch.testing.assert_close(old,ring,rtol=0,atol=0)
        print('chain',pos,r,produce)
