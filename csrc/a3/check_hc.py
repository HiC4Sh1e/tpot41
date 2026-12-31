"""Compare single-token HC normalization to eager A3 on the same device."""
import torch
import torch_npu
from engine.a3_spec import SpecA3
from engine.backbone import _sinkhorn


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    torch.manual_seed(99)
    torch.set_num_threads(1)
    spec=SpecA3()
    inputs=[torch.randn(1,1,4,4).mul_(scale).npu()
            for scale in (0,0.01,1,4,16,64) for _ in range(32)]
    ref=torch.cat([_sinkhorn(x,20,1e-6) for x in inputs])
    for name in ('balance','balance_exact'):
        outputs=[]
        for x in inputs:
            src=x.softmax(-1)+1e-6
            dst=torch.empty_like(src)
            spec.bind(name,[src,dst])()
            outputs.append(dst)
        actual=torch.cat(outputs)
        print(name,'mismatches',int((ref!=actual).sum()),'of',ref.numel(),
              'max abs',float((ref-actual).abs().max()))
    torch.testing.assert_close(actual,ref,atol=0,rtol=0)


if __name__=='__main__':
    main()
