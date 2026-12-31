"""Layer-wise placement of routed experts on 16 local A3 devices."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import os

import torch
import torch_npu
import torch.nn.functional as F
from .backbone import _quant

expand=C.CDLL(str(Path(__file__).resolve().parents[1]/'csrc/a3/build/packed.so')).expand_i8
expand.argtypes=[C.c_void_p]*4+[C.c_long]
expand.restype=None


def linear(x,pair):
    # Both views must be transposes. CANN uses the weight layout for scales.
    w,s=pair
    return torch_npu.npu_weight_quant_batchmatmul(x,w.T,s.T,antiquant_group_size=32)


class Resident:
    def __init__(self,model,draft,fp4=False,shared16=False):
        self.fp4=fp4
        primary=torch.npu.current_device()
        if shared16 and (not fp4 or primary!=8 or torch.npu.device_count()!=16):
            raise ValueError("shared16 needs FP4 and device 8 as primary")
        count_devices=torch.npu.device_count()
        if getattr(model,'engram_tp8',False):
            assert count_devices in (8,16) and primary==0 and model.target_tp8
            count_devices=8
        if fp4 and (count_devices not in (8,16) or (draft and (count_devices!=8 or shared16))):
            raise ValueError('packed target requires 8 or 16 devices, draft requires 8')
        if not fp4 and count_devices!=16:
            raise ValueError('resident mode requires 16 visible devices')
        start=time.monotonic()
        cfg=model.cfg
        plans=[[] for _ in range(count_devices)]
        self.tp=None
        if getattr(model,'target_tp8',False):
            from .a3_tp8 import TargetTP
            self.tp=TargetTP(model.symmetric_tp8,model.peer_tp8,model.kernel_tp8,model.kernel_tp8_input)
            self.tp.pure=getattr(model,'pure_tp8',False)
        self.draft_sharded=os.getenv("DRAFT_SHARD_LOAD")=="1"
        if self.draft_sharded and not (draft and self.tp and fp4 and model.draft_chain
                and os.getenv("FUSION_VARIANTS")!="1" and all(os.getenv(k)=="1" for k in
                    ("DRAFT_ROUTED_TP8","DRAFT_SHARED_TP8","DRAFT_OUTPUT_TP8","DRAFT_QUERY_TP8","DRAFT_LIVE5"))):
            raise ValueError("DRAFT_SHARD_LOAD requires fixed native TP8 Draft")
        layers=list(range(40))
        if draft:
            layers.extend(('mtp',i) for i in range(cfg.n_mtp_layers))
        for idx,i in enumerate(layers):
            count=cfg.n_routed_experts if idx<40 else cfg.dspark_n_routed_experts
            rows=[model.route(i,e) for e in range(count)]
            width=rows[0][1]
            assert all(r[1]==width for r in rows)
            # Leave room for attention and the graph cache on the first device.
            d=1+idx%7 if count_devices==8 else (idx+1)%16
            if count_devices==8 and 38<=idx<40:
                d=0
            if shared16:
                d=idx//5 if idx%5==0 else 8+idx%8
            if isinstance(i,tuple) and getattr(model,"draft_chain",False):
                d=primary
            for dest in (range(8) if self.tp and (idx<40 or self.draft_sharded) else [d]):
                plans[dest].append((i,[r[0] for r in rows],width))
        # On 16 devices Engram lives on ranks 8..15. Restoring ten
        # leader shards costs ~8.4 GiB on rank zero for Flash.
        local_weights=os.getenv("TARGET_LOCAL_WEIGHTS","0")=="1"
        self.tables={}
        self.activations={}
        self.experts=None
        self.mx=None
        @torch.inference_mode()
        def load(d):
            torch.npu.set_device(d)
            device=torch.device('npu',d)
            for i,rows,h in plans[d]:
                if self.tp and (isinstance(i,int) or self.draft_sharded):
                    assert h==2304
                    # Reserve graph runtime space on rank zero. Keep the logical
                    # TP partition and table on rank zero, only place immutable
                    # weight bytes in peer HBM. P2P is enabled before inference.
                    storage=None
                    if d==0 and isinstance(i,int) and getattr(model,'chain_storage',False) and i%4==0 and not local_weights:
                        storage=torch.device('npu',1+(i//4)%7)
                    self.tp.load(d,i,rows,storage)
                    if d==0: print('TP loaded',i,round(time.monotonic()-start,2),flush=True)
                    continue
                table=[]
                dim=cfg.dim
                for off in range(0,len(rows),8):
                    chunk=rows[off:off+8]
                    parts=[]
                    for j,n,k in [(0,2*h,dim),(4,dim,h)]:
                        if fp4 and (isinstance(i,int) or getattr(model,"draft_chain",False)):
                            from .a3_fp4 import packed_pair
                            assert h==2304 and dim==5120
                            parts.append([tuple(t.to(device) for t in packed_pair(p,j,n,k)) for p in chunk])
                            continue
                        w=torch.empty(len(chunk),n,k,dtype=torch.int8)
                        s=torch.empty(len(chunk),n,k//32,dtype=torch.bfloat16)
                        for r,p in enumerate(chunk):
                            for a in range(2 if not j else 1):
                                expand(p[j+2*a],p[j+2*a+1],w[r,a*h].data_ptr(),
                                       s[r,a*h].data_ptr(),(h*dim)//32)
                        parts.append(list(zip(w.to(device).unbind(),s.to(device).unbind())))
                    table.extend(zip(*parts))
                self.tables[i]=(device,table)
                print('resident',d,i,len(table),round(torch.npu.memory_allocated(d)/2**30,2),
                      round(time.monotonic()-start,2),flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(load,range(count_devices)))
        torch.npu.set_device(primary)

    def enable_mx(self):
        from .a3_mx import calibrate
        from .a3_spec import SpecA3
        lut=calibrate()
        self.mx=SpecA3()
        self.luts={dev:lut.to(dev) for dev in {d for d,_ in self.tables.values()} | {torch.device("npu",torch.npu.current_device())}}

    def quant(self,x):
        if self.mx is None or x.dtype!=torch.bfloat16 or not 0<x.numel()<=48000*32 or x.shape[-1]%32:
            return _quant(x)
        from .a3_mx import quant8
        return quant8(self.mx,self.luts[x.device],x)

    def run(self,i,x,ids,weight,y,six=False):
        if self.tp and isinstance(i,int):
            return self.tp.run(self.experts,i,x,ids,weight,y)
        device,table=self.tables[i]
        routes=ids.size(1)
        if self.fp4 and isinstance(i,int):
            assert routes==6 and self.experts is not None
            # The decode graph owns a reusable output. Consume before replay.
            if x.size(0)>8 and x.size(0)%8==0 and os.getenv("K7_BATCH_PREFILL")=="1":
                # Copy out of the graph-owned buffer before the next replay.
                return torch.cat([self.run(i,a,b,c,d,True).clone()
                                  for a,b,c,d in zip(*(t.split(8) for t in (x,ids,weight,y)))])
            if six and x.size(0) in (6,8):
                packet=torch.cat([t.contiguous().view(torch.int16).flatten()
                                  for t in (x,ids,weight,y.bfloat16())])
                out=self.experts.dispatch(i,x,ids,weight,packet)
                with torch.npu.device(out.device):
                    return out.to(x.device,non_blocking=True)
            result=[]
            for r in range(x.size(0)):
                parts=self.experts.run(i,x[r:r+1],ids[r:r+1],weight[r:r+1])
                row=y[r:r+1]
                for part in parts.unbind(0):
                    row=row+part.float()
                result.append(row)
            return torch.cat(result)
        chosen=[table[e] for e in ids.flatten().tolist()]
        z=x.to(device,non_blocking=True)
        p=weight.to(device,non_blocking=True).reshape(-1,1)
        with torch.npu.device(device):
            pair=torch.cat([linear(z[r//routes:r//routes+1],a) for r,(a,_) in enumerate(chosen)])
            def activate(pair,p):
                gate,up=pair.float().chunk(2,-1)
                mid=F.silu(gate.clamp_max(10))*up.clamp(-10,10)*p
                return self.quant(mid.bfloat16())
            if x.size(0)==1 or (self.mx and x.size(0) in (5,6,7,8)):
                key=(device,pair.shape,self.mx is not None)
                if key not in self.activations:
                    stream=torch.npu.Stream()
                    graph=torch.npu.NPUGraph()
                    buf,scale=torch.empty_like(pair),torch.empty_like(p)
                    stream.wait_stream(torch.npu.current_stream())
                    with torch.npu.graph(graph,stream=stream):
                        v=activate(buf,scale)
                    torch.npu.current_stream().wait_stream(stream)
                    self.activations[key]=(graph,buf,scale,v,stream)
                graph,buf,scale,v,_=self.activations[key]
                buf.copy_(pair)
                scale.copy_(p)
                graph.replay()
            else:
                v=activate(pair,p)
            out=torch.cat([linear(v[r:r+1],b) for r,(_,b) in enumerate(chosen)])
        parts=out.view(-1,routes,x.size(-1)).to(y.device,non_blocking=True)
        for part in parts.unbind(1):
            y=y+part.float()
        return y

    def close(self):
        if self.experts is not None:
            self.experts.close()
        # CANN must destroy each graph in the device context that captured it.
        for key in list(self.activations):
            with torch.npu.device(key[0]):
                torch.npu.synchronize()
                self.activations.pop(key)[0].reset()
