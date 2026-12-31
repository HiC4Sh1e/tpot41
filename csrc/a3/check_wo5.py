"""Check the five-row Draft projection and HC at every rounding boundary."""
import os
import statistics
import time
import torch
import torch.nn.functional as F
from engine.a3_stream import Stream
from engine.a3_draft import DraftChain,wo5
from engine.a3_attention import draft_tail
from engine.a3_mx import calibrate,quant8


def compare_graphs(base,fused):
    stream=torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        graphs=[]
        results=[]
        for op in (base,fused):
            op()
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):
                results.append(op())
            graphs.append(graph)
            for _ in range(10):
                graph.replay()
        stream.synchronize()
        for a,b in zip(*results):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        samples=[[],[]]
        for i in range(10):
            for k in (i%2,1-i%2):
                stream.synchronize()
                start=time.perf_counter()
                for _ in range(100):
                    graphs[k].replay()
                stream.synchronize()
                samples[k].append((time.perf_counter()-start)*1e4)
        print('graph replay median us, original and fused',*[round(statistics.median(x),2) for x in samples])


@torch.inference_mode()
def check():
    torch.manual_seed(41)
    torch.set_num_threads(8)
    m=Stream('/model',4)
    lut=calibrate().npu()
    chain=DraftChain.__new__(DraftChain)
    chain.m=m
    from engine.a3_draft import wo_mix_buffers
    mix=wo_mix_buffers('npu:0') if os.getenv('DRAFT_WO_MIX')=='1' else None
    def rnd(*shape):
        return torch.randn(*shape,device='npu')
    for j in range(3):
        w=m.dense(('mtp',j))
        wa=w['attn.wo_a.weight'].view(8,1024,4096)
        for rep in range(6):
            o=rnd(1,5,64,512).bfloat16()
            rope=rnd(5,2,32)
            h=rnd(1,5,4,5120).bfloat16()
            post,comb,pre=rnd(1,5,4),rnd(1,5,4,4),rnd(1,5,4)
            inp=draft_tail(m.spec,lut,o,rope).view(1,5,8,4096)
            down=torch.cat([F.linear(inp[:,:,g],wa[g]) for g in range(8)],-1)
            x=quant8(m.spec,lut,down)
            out=F.linear(x,w['attn.wo_b.weight'])
            ref=(inp,down,x,out,*chain.bridge(h,out,post,comb,pre))
            got=wo5(m.spec,lut,o,rope,w,h,post,comb,pre,True,mix)
            for label,v,r in zip(('rope','wa','mx','wb','hidden','raw'),got,ref):
                torch.testing.assert_close(v.bfloat16(),r,atol=0,rtol=0,msg=lambda s:label+' '+s)
        print('exact stage',j,'six trials')
        if os.getenv('BENCH_WO5')=='1':
            def base():
                v=draft_tail(m.spec,lut,o,rope).view(1,5,8,4096)
                y=torch.cat([F.linear(v[:,:,g],wa[g]) for g in range(8)],-1)
                z=F.linear(quant8(m.spec,lut,y),w['attn.wo_b.weight'])
                return chain.bridge(h,z,post,comb,pre)
            if mix is not None:
                def base():
                    return wo5(m.spec,lut,o,rope,w,h,post,comb,pre)
            compare_graphs(base,lambda:wo5(m.spec,lut,o,rope,w,h,post,comb,pre,mix=mix))


if __name__=='__main__':
    check()
