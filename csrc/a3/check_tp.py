"""Fixed top-6, one real layer. Measure sharded projections plus reduction only."""
import time
import torch
import torch.nn.functional as F
from engine.a3_resident import linear
from engine.backbone import _quant


@torch.inference_mode()
def bench(resident,tp):
    # Layer 15 is resident on rank 0.
    dev,table=resident.tables[15]
    assert dev.index==0 and 1<=tp<=72
    groups=[72//tp+int(i<72%tp) for i in range(tp)]
    torch.manual_seed(123)
    x=torch.randn(1,5120,dtype=torch.bfloat16)
    graphs=[]
    for rank in range(tp):
        with torch.npu.device(rank):
            z=x.npu()
            pairs=[]
            for ab,cd in table[:6]:
                def split(t,up):
                    if up:
                        return t.view(2,2304,-1).split([n*32 for n in groups],1)[rank].reshape(-1,t.size(1))
                    return t.split([n*(t.size(1)//72) for n in groups],1)[rank].contiguous()
                pairs.append([tuple(split(t,j==0).to(z.device) for t in pair)
                              for j,pair in enumerate((ab,cd))])
            def body():
                gate,up=torch.cat([linear(z,a) for a,b in pairs]).float().chunk(2,-1)
                v=_quant((F.silu(gate.clamp_max(10))*up.clamp(-10,10)/6).bfloat16())
                return torch.cat([linear(v[j:j+1],b) for j,(a,b) in enumerate(pairs)]).float().sum(0)
            body()
            stream=torch.npu.Stream()
            graph=torch.npu.NPUGraph()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.graph(graph,stream=stream):
                out=body()
            torch.npu.synchronize()
            graphs.append((graph,out,stream,pairs,z))
    def step():
        for rank,(graph,*_) in enumerate(graphs):
            with torch.npu.device(rank):
                graph.replay()
        return torch.stack([v.to(dev,non_blocking=True) for _,v,*_ in graphs]).sum(0)
    for _ in range(5):
        step()
    torch.npu.synchronize()
    start=time.perf_counter()
    for _ in range(100):
        result=step()
    torch.npu.synchronize()
    print('TP',tp,'us',round((time.perf_counter()-start)*1e4,1))
    result=result.cpu()
    for rank,(graph,*_) in enumerate(graphs):
        with torch.npu.device(rank):
            graph.reset()
    return result


def compare(resident):
    ref=bench(resident,1)
    for tp in (8,16):
        val=bench(resident,tp)
        cosine=F.cosine_similarity(ref,val,dim=0).item()
        print('TP',tp,'cosine',cosine,'relative L2',((ref-val).norm()/ref.norm()).item())
        assert cosine>0.999


if __name__=='__main__':
    from engine.a3_stream import Stream
    from engine.a3_resident import Resident
    with torch.inference_mode():
        torch.set_num_threads(8)
        torch.npu.set_device(0)
        compare(Resident(Stream('/model',24),False))
