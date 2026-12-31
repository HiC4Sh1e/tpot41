"""Compare indexed attention against the previous A3 shared library."""
import os
import torch,torch_npu,ctypes
from engine.a3_spec import SpecA3
from engine.a3_attention import NativeAttention
from engine.a3_mx import calibrate
from csrc.a3.check_direct import bench

@torch.inference_mode()
def main():
    torch.npu.set_device(int(os.getenv('TEST_DEVICE','0')))
    torch.manual_seed(41)
    torch.set_num_threads(8)
    old=SpecA3()
    old.lib=ctypes.CDLL(os.environ['REFERENCE_SO'])
    new=SpecA3()
    rand=lambda *shape:torch.randn(*shape).bfloat16().npu()
    q,ring,bank=rand(1,1,64,512),rand(1,128,512),rand(1,1024,512)
    f=NativeAttention.__new__(NativeAttention)
    f.lut=calibrate().npu()
    f.sink=torch.randn(64).npu()
    table=torch.randn(1,64).npu()
    def launch(spec):
        f.spec=spec
        return f.attend(q,ring,bank,r,pos,table,ids)
    for length in (1,2,3,4,7,8,17,22,24,31,32,33,127,128,129,136,512,1024):
        for r in (0,1,2):
            pos=torch.tensor([length-1]).npu()
            ids=torch.arange(512,dtype=torch.int32).npu()
            if length in (17,127,1024): ids=ids.flip(0)
            a,b=launch(old).cpu(),launch(new).cpu()
            assert torch.equal(a,b),(length,r,(a!=b).sum())
            if length in (8,24,32,128,512):
                print('us',length,r,bench(lambda:launch(old)),bench(lambda:launch(new)))
    print('54 cases exact')

if __name__=='__main__':
    main()
