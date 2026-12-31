"""Compare native kernels to eager formulas and time graph replay on A3."""
import torch
import torch_npu
import torch.nn.functional as F
from engine.a3_spec import SpecA3
from engine.a3_fused import activation_table,gated,finish
from engine.a3_mx import calibrate,quant8


def bench(fn):
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph,stream=s):
        for _ in range(32):
            out=fn()
    torch.npu.synchronize()
    for _ in range(30):
        graph.replay()
    a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(500):
        graph.replay()
    b.record()
    torch.npu.synchronize()
    us=a.elapsed_time(b)/16
    graph.reset()
    return round(us,2)


@torch.inference_mode()
def main():
    torch.manual_seed(41)
    torch.npu.set_device(0)
    spec=SpecA3()
    lut,act=calibrate().npu(),activation_table().npu()
    for n in (1,6):
        def ref():
            a,b=pair.float().chunk(2,-1) if n==6 else (g.float(),u.float())
            v=F.silu(a.clamp_max(10))*b.clamp(-10,10)
            return quant8(spec,lut,(v*p.T if n==6 else v).bfloat16())
        def fused():
            return gated(spec,lut,act,pair,pair,p) if n==6 else gated(spec,lut,act,g,u)
        for scale in (0,0.000001,1,6,100,1000):
            pair=(torch.randn(n,4608,device='npu')*scale).bfloat16()
            g,u=pair.chunk(2,-1)
            p=torch.rand(1,n,device='npu')
            torch.testing.assert_close(ref(),fused(),atol=0,rtol=0)
        print('gated rows',n,'reference/fused us',bench(ref),bench(fused))
    def ref():
        v=y.float()
        for part in parts.unbind():
            v=v+part.float()
        return (mixed+post.unsqueeze(-1)*v.bfloat16().float()).bfloat16()
    def fused():
        return finish(spec,y,parts,mixed,post)
    for _ in range(20):
        y,parts=torch.randn(7,5120,device='npu').bfloat16().split([1,6])
        mixed=torch.randn(1,1,4,5120,device='npu')
        post=torch.rand(1,1,4,device='npu')
        torch.testing.assert_close(ref(),fused(),atol=0,rtol=0)
    print('end reference/fused us',bench(ref),bench(fused))


if __name__=='__main__':
    main()
