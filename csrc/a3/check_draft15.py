"""Compare all 15 BF16 expert outputs against the A3 W8 reference."""
import torch
import torch.nn.functional as F
from engine.a3_stream import Stream
from engine.a3_resident import expand,linear
from engine.a3_fp4 import draft15,packed_pair,fp4_lookup
from engine.a3_fused import activation_table
from engine.a3_mx import calibrate,quant8
from engine.a3_spec import SpecA3

@torch.inference_mode()
def check():
    torch.manual_seed(41)
    m=Stream('/model',2)
    spec=SpecA3()
    lut,act,lookup=calibrate().npu(),activation_table().npu(),fp4_lookup().npu()
    for stage in range(3):
        ids=torch.tensor([[0,127,12],[1,5,7],[12,0,5],[9,13,6],[127,2,10]])
        ptr=torch.zeros(128,4,dtype=torch.long)
        ref,packed={},[]
        for e in ids.unique().tolist():
            src,h=m.route(('mtp',stage),e)
            ref[e]=[]
            for j,n,k in [(0,2*h,5120),(4,5120,h)]:
                ab=[t.npu() for t in packed_pair(src,j,n,k)]
                packed.extend(ab)
                ptr[e,j//2:j//2+2]=torch.tensor([t.data_ptr() for t in ab])
                w=torch.empty(n,k,dtype=torch.int8)
                s=torch.empty(n,k//32,dtype=torch.bfloat16)
                for a in range(1 if j else 2):
                    expand(src[j+2*a],src[j+2*a+1],w[a*h].data_ptr(),s[a*h].data_ptr(),h*5120//32)
                ref[e].append((w.npu(),s.npu()))
        for rep in range(3):
            x=quant8(spec,lut,torch.randn(5,5120).bfloat16().npu())
            p=torch.rand(5,3).npu()
            got=draft15(spec,ids.npu(),ptr.npu(),x,lookup,p,lut,act)
            routes=ids.flatten().tolist()
            pair=torch.cat([linear(x[r//3:r//3+1],ref[e][0]) for r,e in enumerate(routes)])
            g,u=pair.float().chunk(2,-1)
            z=quant8(spec,lut,(F.silu(g.clamp_max(10))*u.clamp(-10,10)*p.reshape(-1,1)).bfloat16())
            expect=torch.cat([linear(z[r:r+1],ref[e][1]) for r,e in enumerate(routes)]).view_as(got)
            print(stage,rep,'unequal',int((got!=expect).sum()),'max',float((got-expect).abs().max()))
            torch.testing.assert_close(got.cpu(),expect.cpu(),atol=0,rtol=0)
            shared=torch.randn(5,5120).bfloat16().npu().float()
            merged=draft15(spec,ids.npu(),ptr.npu(),x,lookup,p,lut,act,shared)
            total=shared
            for part in expect.unbind(1):
                total=total+part.float()
            assert torch.equal(merged,total.bfloat16())
            mixed=torch.randn(5,4,5120,device=x.device)
            post,pre=torch.rand(2,5,4,device=x.device).unbind()
            hidden=mixed.bfloat16()
            raw=torch.empty_like(x)
            spec.bind("draft_bridge",[mixed,merged,post,pre,hidden,raw])()
            pair=(mixed,post,pre,torch.empty_like(hidden),torch.empty_like(raw))
            out,collapsed=draft15(spec,ids.npu(),ptr.npu(),x,lookup,p,lut,act,shared,pair)
            for a,b in ((out,hidden),(collapsed,raw)):
                torch.testing.assert_close(a.cpu(),b.cpu(),atol=0,rtol=0)
            print("bridge exact",stage,rep)
if __name__=='__main__':
    check()
