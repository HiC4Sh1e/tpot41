"""Isolate layer 2 attention replay. No CPU experts or inter-device traffic."""
import os
import time
import torch
from engine.a3_stream import Stream
from engine.a3_attention import NativeAttention,configure
from engine.a3_decode import attention
from engine.a3_mx import quant8
from engine.backbone import Attention,HC


@torch.inference_mode()
def main():
    torch.npu.set_device(int(os.getenv('TEST_DEVICE','9')))
    torch.set_num_threads(8)
    torch.manual_seed(41)
    m=Stream('/model',2)
    w=m.dense(2)
    a=Attention(m.cfg,2,w,m.shared,tp=1)
    a.ring,cache,_=m.state[2]
    hc=HC(m.cfg,w,'attn')
    slots=torch.arange(512,device='npu')
    configure(m,False,False)
    e=m.native_attention
    lut=e.luts[a.ring.device]
    quant=lambda x:quant8(m.spec,lut,x)
    h=torch.randn(1,1,4,5120).bfloat16().npu()
    x,_,post,comb=hc.prepare_ref(h,torch.eye(4)[0].view(1,1,4).npu())
    a.tail=x.clone()
    a.ring.normal_()
    cache.normal_()
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for length in (8,128,512):
            pos=slots[length-1:length]
            for mode in ('base','front','indexed','split'):
                e.indexed=mode in ('indexed','split')
                e.split_k=mode=='split'
                a.native=None if mode=='base' else NativeAttention(a,e,slots)
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=stream):
                    y=attention(a,x,pos,cache,slots,quant)
                    out=a.native.finish(h,y,post,comb) if a.native else hc.finish_ref(h,y,post,comb)
                for _ in range(10):
                    graph.replay()
                stream.synchronize()
                samples=[]
                for _ in range(3):
                    start=time.perf_counter()
                    for _ in range(100):
                        graph.replay()
                    stream.synchronize()
                    samples.append((time.perf_counter()-start)*1e4)
                if mode=='base':
                    ref=out.float().cpu()
                err=(out.float().cpu()-ref).norm()/ref.norm()
                print('length',length,mode,'median_us',round(sorted(samples)[1],2),'relative_l2',err.item())
                assert err<0.02


if __name__=='__main__':
    main()
