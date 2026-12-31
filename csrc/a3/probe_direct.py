"""Check CANN accumulation order using sparse cancellation at BF16 projection shapes."""
import os
import torch
from engine.a3_resident import linear


@torch.inference_mode()
def main():
    torch.npu.set_device(int(os.getenv('TEST_DEVICE','0')))
    torch.set_num_threads(6)
    torch.manual_seed(41)
    for n,k in [(5120,2304),(4608,5120)]:
        w=torch.zeros(n,k,dtype=torch.int8)
        s=torch.ones(n,k//32,dtype=torch.bfloat16)
        rows=torch.arange(n)
        a,b,c=torch.rand(n,64).argsort()[:,:3].T
        w[rows,2*a]=1
        w[rows,2*b]=-1
        w[rows,2*c+1]=1
        pair=w.npu(),s.npu()
        for e in [23,24,25,30]:
            x=torch.ones(1,k,dtype=torch.bfloat16)
            x[:,1::2]=2.**-e
            target=linear(x.npu(),pair).cpu().flatten()
            errors={}
            for width in [2,4,8,16,32,64]:
                # Form each partial in FP64, round the accumulator to FP32.
                acc=torch.zeros(n)
                for i in range(128//width):
                    partial=((2*a//width==i).double()-(2*b//width==i).double()
                             +((2*c+1)//width==i).double()*2.**-e)
                    acc+=partial
                errors[width]=int((acc.bfloat16()!=target).sum())
            print('N',n,'K',k,'epsilon exponent',-e,'mismatches by width',errors)
            assert errors[16]==0


if __name__=='__main__':
    main()
