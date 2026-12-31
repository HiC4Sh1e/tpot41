from types import SimpleNamespace
from engine.a3_moe import ExpertGraphs
import os
import torch
import torch_npu
from check_direct import bench,Stream,SpecA3,calibrate,activation_table,linear,expand,gated,quant8
from engine.a3_fp4 import packed_pair,fp4_lookup,fp4

@torch.inference_mode()
def main():
    torch.manual_seed(41)
    torch.set_num_threads(4)
    torch.npu.set_device(int(os.environ["TEST_DEVICE"]))
    spec=SpecA3()

    lut,act=calibrate().npu(),activation_table().npu()
    lookup=fp4_lookup().npu()
    m=Stream("/model",1)
    rows,raw=[],[]
    table=torch.zeros(384,4,dtype=torch.long)
    experts=[17,26,38,191,256,383]
    for e in experts:
        ptr=m.route(int(os.getenv("LAYER","15")),e)[0]
        row=[]
        for j,n,k in [(0,4608,5120),(4,5120,2304)]:
            raw.extend(t.npu() for t in packed_pair(ptr,j,n,k))
            w=torch.empty(n,k,dtype=torch.int8)
            s=torch.empty(n,k//32,dtype=torch.bfloat16)
            for a in range(2 if not j else 1):
                expand(ptr[j+2*a],ptr[j+2*a+1],w[a*2304].data_ptr(),
                       s[a*2304].data_ptr(),2304*160)
            row.append((w.npu(),s.npu()))
        rows.append(row)
        table[e]=torch.tensor([v.data_ptr() for v in raw[-4:]])
    table=table.npu()
    def up():
        return fp4(spec,ids,table,x,lookup,False)
    def fused():
        return fp4(spec,ids,table,x,lookup,False,(p,lut,act))
    def down():
        return fp4(spec,ids,table,v,lookup,True)
    def ref_up():
        return torch.cat([linear(x,rows[j][0]) for j in order])
    def ref_down():
        return torch.cat([linear(v[i:i+1],rows[j][1]) for i,j in enumerate(order)])
    entries=[((raw[0],raw[1]),(raw[2],raw[3]))]*384
    for j,e in enumerate(experts):
        entries[e]=((raw[4*j],raw[4*j+1]),(raw[4*j+2],raw[4*j+3]))
    graphs=ExpertGraphs(SimpleNamespace(tables={0:(table.device,entries)},fp4=True))
    errors=0
    print("weights ready")
    for rep in range(int(os.getenv("ROUNDS","32"))):
        order=torch.randperm(6).tolist()
        ids=torch.tensor([experts[i] for i in order]).npu()
        x=quant8(spec,lut,torch.randn(1,5120).bfloat16().npu())
        p=torch.rand(1,6).npu()
        a,b=ref_up(),up()
        v=gated(spec,lut,act,a,a,p)
        ref=ref_down()
        actual=graphs.dispatch(0,x,ids.view(1,6),p)
        for name,u,w in [("replay",ref,actual),("up",a,b),("gate",v,fused()),("down",ref,down())]:
            aa,bb=u.float().cpu(),w.float().cpu()
            print(rep,name,"diff",int((aa!=bb).sum()),"max",float((aa-bb).abs().max()))
            if not torch.equal(aa,bb):
                errors+=1
                print(aa[0,:8],bb[0,:8],(aa!=bb).nonzero()[:4])
    expanded=[rows[0]]*384
    for j,e in enumerate(experts):
        expanded[e]=rows[j]
    baseline=ExpertGraphs(SimpleNamespace(tables={0:(table.device,expanded)}),fused=True)
    def time_replay(obj):
        got=obj.dispatch(0,x,ids.view(1,6),p)
        assert torch.equal(got.cpu(),ref.cpu())
        graph=obj.graphs[table.device][0]
        a,b=[torch.npu.Event(enable_timing=True) for _ in range(2)]
        for _ in range(5):
            graph.replay()
        a.record()
        for _ in range(100):
            graph.replay()
        b.record()
        torch.npu.synchronize()
        return round(a.elapsed_time(b)*10,2)
    for _ in range(3):
        print("expert graph us W8 gather+gate / packed FP4",time_replay(baseline),time_replay(graphs))
    baseline.close()
    graphs.close()
    assert not errors,errors
    print("us CANN up/mixed up/fused up/CANN down/mixed down",*[bench(f) for f in (ref_up,up,fused,ref_down,down)])

if __name__=="__main__":
    main()
