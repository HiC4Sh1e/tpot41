"""Static W8A16 decode graphs with device-side selection of dynamic experts."""
import torch
import torch.nn.functional as F
from .a3_mx import calibrate,quant8
from .a3_resident import linear
from .a3_fused import activation_table,gated,direct
from .a3_spec import SpecA3


class ExpertGraphs:
    def __init__(self,resident,approx_sinkhorn=False,fused=False,direct_mv=False,exact_hc=False):
        self.fp4=getattr(resident,'fp4',False)
        self.lookup={}
        self.pack_routes=direct_mv or self.fp4
        self.fast=None
        self.direct_from=40
        self.direct_mv=direct_mv
        self.exact_hc=exact_hc
        fused=fused or direct_mv or self.fp4
        self.fused=fused
        self.act={}
        act=activation_table() if fused else None
        self.approx_sinkhorn=approx_sinkhorn
        self.spec=SpecA3()
        lut=calibrate()
        self.luts={}
        self.ptr={}
        self.graphs={}
        self.six_graphs={}
        self.eight_graphs={}
        if getattr(resident,'tp',None):
            from .a3_fp4 import fp4_lookup
            for dev in resident.tp.devices:
                with torch.npu.device(dev):
                    self.lookup[dev]=fp4_lookup().to(dev)
                    self.luts[dev]=lut.to(dev)
                    self.act[dev]=act.to(dev)
        for i,(dev,table) in resident.tables.items():
            if isinstance(i,int):
                assert len(table)==384
                ratio=2 if self.fp4 else 1
                assert [t.shape for pair in table[0] for t in pair]==[
                    (4608,5120//ratio),(4608,160),(5120,2304//ratio),(5120,72)]
                self.ptr[i]=torch.tensor([[t.data_ptr() for pair in row for t in pair]
                                          for row in table],device=dev,dtype=torch.long)
                if dev not in self.graphs:
                    with torch.npu.device(dev):
                        if self.fp4:
                            from .a3_fp4 import fp4_lookup
                            self.lookup[dev]=fp4_lookup().to(dev)
                        self.luts[dev]=lut.to(dev)
                        if fused:
                            self.act[dev]=act.to(dev)
                        self.graphs[dev]=self.capture(dev)

    def quant(self,x):
        return quant8(self.spec,self.luts[x.device],x)

    def balance(self,scores,rounds,eps):
        assert scores.shape==(1,1,4,4) and scores.dtype==torch.float32
        assert rounds==20 and eps==1e-6
        src=(scores.softmax(-1)+eps).contiguous()
        dst=torch.empty_like(src)
        self.spec.bind('balance_exact' if self.exact_hc else 'balance',[src,dst])()
        return dst

    def capture(self,dev,rows=1):
        def buf(*shape,dtype=torch.bfloat16):
            return torch.empty(shape,device=dev,dtype=dtype)
        # Reinterpret the payload without rounding IDs or FP32 weights.
        packet=buf(1,5120+24+12,dtype=torch.int16)
        x=packet[:,:5120].view(torch.bfloat16)
        ids=packet[:,5120:5144].view(torch.long)
        p=packet[:,5144:].view(torch.float32)
        shared=None
        if rows in (6,8):
            packet=buf(rows*(5120*2+36),dtype=torch.int16)
            a,b,c,d=packet.split([rows*5120,rows*24,rows*12,rows*5120])
            x=a.view(torch.bfloat16).view(rows,5120)
            ids=b.view(torch.long).view(rows,6)
            p=c.view(torch.float32).view(rows,6)
            shared=d.view(torch.bfloat16).view(rows,5120)
        table=buf(384,4,dtype=torch.long)
        gather=None
        if not self.direct_mv and not self.fp4:
            a,b=buf(6,4608,5120,dtype=torch.int8),buf(6,4608,160)
            c,d=buf(6,5120,2304,dtype=torch.int8),buf(6,5120,72)
            gather=self.spec.bind('gather6',[ids,table,a,b,c,d])
        stream=torch.npu.Stream()
        graph=torch.npu.NPUGraph()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.graph(graph,stream=stream):
            if self.fp4:
                from .a3_fp4 import fp4
                out=fp4(self.spec,ids,table,x,self.lookup[dev],False,(p,self.luts[dev],self.act[dev]),combined=True,shared=shared)
            elif self.direct_mv:
                lut,act=self.luts[dev],self.act[dev]
                v=direct(self.spec,ids,table,x,p,lut,act,False)
                out=direct(self.spec,ids,table,v,p,lut,act,True)
            else:
                gather()
                pair=torch.cat([linear(x,(a[j],b[j])) for j in range(6)])
                if self.fused:
                    v=gated(self.spec,self.luts[dev],self.act[dev],pair,pair,p)
                else:
                    gate,up=pair.float().chunk(2,-1)
                    mid=F.silu(gate.clamp_max(10))*up.clamp(-10,10)*p.T
                    v=self.quant(mid.bfloat16())
                out=torch.cat([linear(v[j:j+1],(c[j],d[j])) for j in range(6)])
        torch.npu.current_stream().wait_stream(stream)
        return graph,x,ids,p,table,out,gather,stream,packet

    def enable_direct_tail(self,resident,start=20):
        if self.fast is not None or self.direct_mv or not self.fused or not 0<=start<40:
            raise ValueError('requires fused gather graphs and a layer in 0..39')
        fast=ExpertGraphs(resident,fused=True,exact_hc=self.exact_hc,direct_mv=True)
        fast.ptr=self.ptr
        self.fast=fast
        self.direct_from=start
        self.pack_routes=start==0

    @staticmethod
    def route_packet(x,ids,weights):
        # One P2P copy per layer. Preserve the native bits of all fields.
        return torch.cat([t.view(torch.int16) for t in (x,ids,weights)],dim=1)

    def dispatch_packet(self,i,packet):
        assert self.fp4 and packet.dtype==torch.int16 and packet.numel()==6*(10240+36)
        return self._dispatch_local(i,self.six_graphs,packet)

    def dispatch(self,i,x,ids,weights,packet=None):
        if self.fast is not None and i>=self.direct_from:
            return self.fast.dispatch(i,x,ids,weights,packet)
        if x.size(0)==8 and packet is not None:
            assert self.fp4 and packet.dtype==torch.int16 and packet.numel()==8*(10240+36)
            return self._dispatch_local(i,self.eight_graphs,packet)
        if x.size(0)==6:
            return self.dispatch_packet(i,packet)
        return self._dispatch_local(i,self.graphs,packet,x,ids,weights)

    def _dispatch_local(self,i,graphs,packet,x=None,ids=None,weights=None):
        dev=self.ptr[i].device
        with torch.npu.device(dev):
            if dev not in graphs:
                graphs[dev]=self.capture(dev,8 if graphs is self.eight_graphs else 6)
            graph,z,idx,p,table,out,_,_,payload=graphs[dev]
            if packet is not None:
                payload.copy_(packet,non_blocking=True)
            else:
                z.copy_(x,non_blocking=True)
                idx.copy_(ids,non_blocking=True)
                p.copy_(weights,non_blocking=True)
            table.copy_(self.ptr[i])
            graph.replay()
            return out

    def run(self,i,x,ids,weights,dest=None):
        out=self.dispatch(i,x,ids,weights)
        with torch.npu.device(out.device):
            if dest is not None:
                return dest.copy_(out,non_blocking=True)
            return out.to(x.device,non_blocking=True)

    def close(self):
        if self.fast is not None:
            self.fast.close()
            self.fast=None
        for dev in list(self.graphs):
            with torch.npu.device(dev):
                torch.npu.synchronize()
                self.graphs.pop(dev)[0].reset()
                if dev in self.eight_graphs:
                    self.eight_graphs.pop(dev)[0].reset()
                if dev in self.six_graphs:
                    self.six_graphs.pop(dev)[0].reset()
