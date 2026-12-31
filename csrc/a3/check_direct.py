"""Exercise both direct projection kernels against CANN on real Flash rows."""
import os
import torch
import torch_npu
from engine.a3_stream import Stream
from engine.a3_resident import expand,linear
from engine.a3_spec import SpecA3
from engine.a3_fused import activation_table,direct,gated
from engine.a3_mx import calibrate,quant8


def bench(fn):
    s=torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph,stream=s):
        for _ in range(4):
            out=fn()
    torch.npu.synchronize()
    for _ in range(4):
        graph.replay()
    a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(30):
        graph.replay()
    b.record()
    torch.npu.synchronize()
    us=a.elapsed_time(b)*1000/120
    graph.reset()
    return round(us,2)


@torch.inference_mode()
def main():
    torch.manual_seed(41)
    torch.set_num_threads(8)
    torch.npu.set_device(int(os.getenv('TEST_DEVICE','0')))
    spec=SpecA3()
    lut,act=calibrate().npu(),activation_table().npu()
    m=Stream('/model',1)
    rows=[]
    for e in (17,26,38,191,256,383):
        ptr=m.route(15,e)[0]
        row=[]
        for j,n,k in [(0,4608,5120),(4,5120,2304)]:
            w=torch.empty(n,k,dtype=torch.int8)
            s=torch.empty(n,k//32,dtype=torch.bfloat16)
            for a in range(2 if not j else 1):
                expand(ptr[j+2*a],ptr[j+2*a+1],w[a*2304].data_ptr(),
                       s[a*2304].data_ptr(),2304*160)
            row.append((w.npu(),s.npu()))
        rows.append(row)
    table=torch.zeros(384,4,dtype=torch.long)
    table[:6]=torch.tensor([[t.data_ptr() for pair in row for t in pair] for row in rows])
    table=table.npu()
    def ref_up():
        pair=torch.cat([linear(x,rows[j][0]) for j in order])
        return gated(spec,lut,act,pair,pair,p)
    def ref_down():
        return torch.cat([linear(v[i:i+1],rows[j][1]) for i,j in enumerate(order)])
    def up():
        return direct(spec,ids,table,x,p,lut,act,False)
    def down():
        return direct(spec,ids,table,v,p,lut,act,True)
    for _ in range(32):
        order=torch.randperm(6).tolist()
        ids=torch.tensor(order).npu()
        x=quant8(spec,lut,torch.randn(1,5120).bfloat16().npu())
        p=torch.rand(1,6).npu()
        v=ref_up()
        for name,a,b in [('up',v,up()),('down',ref_down(),down())]:
            aa,bb=a.cpu().float().flatten(),b.cpu().float().flatten()
            print(name,'diff',int((aa!=bb).sum()),'cos',torch.cosine_similarity(aa,bb,0).item(),
                  'max',float((aa-bb).abs().max()),aa[:4],bb[:4])
            assert torch.equal(aa,bb), name
    print('us CANN up/direct up/CANN down/direct down',*[bench(f) for f in (ref_up,up,ref_down,down)])


if __name__=='__main__':
    main()
