"""Check DSpark attention at tile boundaries and beyond the target window."""
import os
import torch
import torch_npu
from engine.a3_spec import SpecA3
from engine.a3_attention import NativeAttention,draft_attention,draft_tail
from engine.a3_mx import calibrate,quant8
from engine.backbone import _rotate,_attend
from csrc.a3.check_direct import bench


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.npu.set_device(int(os.getenv('TEST_DEVICE','15')))
    torch.manual_seed(41)
    f=NativeAttention.__new__(NativeAttention)
    f.spec,f.lut,f.sink=SpecA3(),calibrate().npu(),torch.randn(64).npu()
    q=torch.randn(1,5,64,512).bfloat16().npu()
    angle=torch.randn(5,32)
    table=torch.stack([angle.cos(),angle.sin()],1).npu()
    for n in (5,6,7,31,32,33,64,80,96,112,127,128,129,133):
        kv=torch.randn(1,n,512).bfloat16().npu()
        def ref():
            y=_attend(_rotate(q,table),kv[:,None],None,f.sink)
            return quant8(f.spec,f.lut,_rotate(y,table,True))
        def fused():
            return draft_attention(f.spec,f.lut,q,kv,f.sink,table)
        def tail():
            y=_attend(_rotate(q,table),kv[:,None],None,f.sink)
            return draft_tail(f.spec,f.lut,y,table)
        a,b=ref().cpu().float(),fused().cpu().float()
        assert torch.equal(a,tail().cpu().float())
        err=float((a-b).norm()/a.norm())
        print('length',n,'relative L2',err,'different',int((a!=b).sum()))
        assert err<0.001
        if n<=128:
            ring=q.new_zeros(1,128,512)
            ring[:,:n].copy_(kv)
            pos=torch.tensor([n-1]).npu()
            ids=torch.zeros(1,dtype=torch.int32).npu()
            old=torch.cat([f.attend(q[:,i:i+1],ring,ring,0,pos,table[i:i+1],ids)
                           for i in range(5)],1)
            assert torch.equal(old.cpu().float(),b)
        if n in (6,33,64,80,96,112,133):
            print('graph us ref/fused/tail',[(bench(ref),bench(fused),bench(tail)) for _ in range(3)])


if __name__=='__main__':
    main()
