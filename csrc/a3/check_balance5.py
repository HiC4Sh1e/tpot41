"""Compare each 5-row MTP HC matrix with the original batched reduction."""
import torch
from engine.a3_spec import SpecA3
from engine.backbone import _sinkhorn

torch.manual_seed(41)
spec=SpecA3()
for scale in (0.1,1,4,16):
    scores=torch.randn(128,5,4,4,device='npu')*scale
    inputs=scores.softmax(-1)+1e-6
    out=torch.empty_like(inputs)
    for i in range(len(scores)):
        spec.bind('balance5',[inputs[i],out[i]])()
    ref=torch.cat([_sinkhorn(x,20,1e-6) for x in scores.split(1)])
    print(scale,int((out!=ref).sum()),float((out-ref).abs().max()))
    assert torch.equal(out,ref)
