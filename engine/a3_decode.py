"""Fixed-shape one-token A3 attention and routing graphs. Prefill seeds the KV state."""
import torch
import torch.nn.functional as F
from .a3_attention import NativeAttention,project
from .a3_fused import gated,finish
from .backbone import Attention, HC, Engram, _attend, _rotate, _rmsnorm, _quant, _collapse


def attention(a,x,pos,cache,slots,quant):
    c,w=a.c,a.w
    table=a.table.index_select(0,pos)
    native=getattr(a,'native',None)
    indexed=native and native.indexed
    if native:
        qr,kv=native.front(quant(x),table)
    else:
        qr,kv=F.linear(quant(x),a.qkv).split((c.q_lora_rank,c.head_dim),-1)
        qr=quant(_rmsnorm(qr,w['q_norm.weight'],c.norm_eps))
        kv=quant(_rotate(_rmsnorm(kv,w['kv_norm.weight'],c.norm_eps),table))
    q=F.linear(qr,w['wq_b.weight']).view(1,1,a.h,c.head_dim)
    a.ring.index_copy_(1,pos%c.window_size,kv)
    bank=a.ring
    if not indexed:
        invalid=slots[:c.window_size]>pos
    if a.r:
        r=a.r
        if a.produce:
            left=pos//r
            if r==1:
                pooled=F.linear(x,w['compressor.wkv.weight'].to(x.dtype))
            else:
                raw=torch.cat((a.tail,x),1)
                vals,gate=F.linear(raw.float(),a.pool).chunk(2,-1)
                pooled=(vals*gate.softmax(1)).sum(1,keepdim=True).to(x.dtype)
                a.tail.copy_(x)
            latent=_rmsnorm(pooled,w['compressor.norm.weight'],c.norm_eps)
            item=_quant(_rotate(latent,a.table.index_select(0,left*r)),4,16)
            # An incomplete pair is masked until overwritten by its second token.
            cache.index_copy_(1,left,item)
    if indexed:
        inp=native.attend(q,a.ring,cache,a.r,pos,table).view(1,1,a.g,-1)
    else:
        if a.r:
            bank=torch.cat((bank,cache),1)
            invalid=torch.cat((invalid,slots[:cache.size(1)]>=(pos+1)//r))
        mixed=_attend(_rotate(q,table),bank[:,None],invalid.view(1,1,-1),w['attn_sink'])
        inp=quant(_rotate(mixed,table,True).view(1,1,a.g,-1))
    down=native.down(inp) if indexed else torch.cat([F.linear(inp[:,:,j],a.wo[j]) for j in range(a.g)],-1)
    return project(quant(down),native.out if native else w['wo_b.weight'])


class Decode:
    def __init__(self,m):
        self.m=m
        self.layers=[]
        self.experts=getattr(m.resident,'experts',None)
        self.ends=[]
        fused=self.experts and self.experts.fused
        quant=self.experts.quant if self.experts else _quant
        if not self.experts and getattr(m,'native_attention',None):
            from .a3_mx import quant8
            lut=m.native_attention.luts[m.rings.device]
            quant=lambda x:quant8(m.spec,lut,x)
        opts={'balance':self.experts.balance} if self.experts and (self.experts.approx_sinkhorn or self.experts.exact_hc) else {}
        c=m.cfg
        self.slots=torch.arange(c.max_seq_len,device='npu')
        self.pos=torch.zeros(1,dtype=torch.long,device='npu')
        self.h=m.rings.new_empty(1,1,4,c.dim)
        self.pre=torch.empty(1,1,4,device='npu')
        self.stream=torch.npu.Stream()
        cache=None
        for i in range(c.n_layers):
            w=m.dense(i)
            a=Attention(c,i,w,m.shared,tp=1)
            if getattr(m,'native_attention',None):
                a.native=NativeAttention(a,m.native_attention,self.slots)
            a.ring,a.kv,a.tail=m.state[i]
            if a.produce:
                cache=a.kv
                if a.r==2:
                    a.tail=a.tail.clone() if a.tail is not None else self.h.new_zeros(1,1,c.dim)
            eng=None
            if i in c.engram_layer_ids:
                eng=Engram(c,i,w,0,1)
                eng.wkv,eng.weight=eng.wkv.npu(),eng.weight.npu()
            att,ff=HC(c,w,'attn'),HC(c,w,'ffn')
            def body():
                x,p,post,comb=att.prepare_ref(self.h,self.pre,**opts)
                y=attention(a,x,self.pos,cache,self.slots,quant)
                z=a.native.finish(self.h,y,post,comb) if hasattr(a,'native') else att.finish_ref(self.h,y,post,comb)
                x,p,post,comb=ff.prepare_ref(z,p,**opts)
                flat=x.flatten(0,1)
                score=F.softplus(F.linear(flat.float(),w['ffn.gate.weight'].float())).sqrt()
                ids=(score+w['ffn.gate.bias'].float()).topk(c.n_activated_experts).indices
                weights=score.gather(1,ids)
                weights=weights*c.route_scale/(weights.sum(-1,keepdim=True)+1e-20)
                inp=quant(flat)
                packet=None
                if self.experts and self.experts.pack_routes:
                    packet=self.experts.route_packet(inp,ids,weights)
                return z,p,post,comb,inp,ids,weights,packet
            def shared(inp):
                gate=F.linear(inp,w['ffn.shared_experts.w1.weight'])
                up=F.linear(inp,w['ffn.shared_experts.w3.weight'])
                if fused:
                    e=self.experts
                    mid=gated(e.spec,e.luts[inp.device],e.act[inp.device],gate,up)
                    return F.linear(mid,w['ffn.shared_experts.w2.weight'])
                mid=F.silu(gate.float().clamp_max(10))*up.float().clamp(-10,10)
                return F.linear(quant(mid.bfloat16()),w['ffn.shared_experts.w2.weight']).float()
            self.stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(self.stream):
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=self.stream):
                    out=body()
                    if not self.experts:
                        out=(*out,shared(out[4]))
                if self.experts:
                    z,_,post,comb,inp,_,_,_=out
                    parallel=torch.npu.NPUGraph()
                    with torch.npu.graph(parallel,stream=self.stream):
                        y=shared(inp)
                        mixed=torch.matmul(comb.transpose(-1,-2),z.float()) if fused else None
                    parts=inp.new_empty(6,c.dim)
                    end=torch.npu.NPUGraph()
                    with torch.npu.graph(end,stream=self.stream):
                        if fused:
                            hidden=finish(self.experts.spec,y,parts,mixed,post)
                        else:
                            for part in parts.unbind():
                                y=y+part.float()
                            hidden=ff.finish_ref(z,y.view(1,1,-1).bfloat16(),post,comb)
                    self.ends.append((parallel,end,parts,hidden,y,mixed))
            torch.npu.current_stream().wait_stream(self.stream)
            self.layers.append((graph,out,ff,eng,a,att,w))

    def run(self,ids,pos):
        m=self.m
        hashes=m.hashes(ids)
        self.pos.fill_(pos)
        h=F.embedding(ids,m.top['embed.weight']).npu().unsqueeze(2).expand_as(self.h)
        pre=torch.eye(4)[0].view(1,1,4).npu()
        for i,(graph,out,ff,eng,*_) in enumerate(self.layers):
            if eng:
                emb=eng.local_lookup(hashes[...,m.cfg.engram_layer_ids.index(i),:])
                h=eng.inject_ref(h,emb.npu())
            self.h.copy_(h)
            self.pre.copy_(pre)
            graph.replay()
            z,pre,post,comb,x,idx,weight=out[:7]
            if self.experts:
                parallel,end,parts,h,*_=self.ends[i]
                routed=self.experts.dispatch(i,x,idx,weight,out[7])
                parallel.replay()
                with torch.npu.device(routed.device):
                    parts.copy_(routed,non_blocking=True)
                end.replay()
            else:
                y=(m.resident.run if m.resident else m.routed)(i,x,idx,weight,out[8])
                h=ff.finish_ref(z,y.view(1,1,-1).bfloat16(),post,comb)
        raw=_collapse(h,pre).float()
        z=raw*torch.rsqrt(raw.square().mean(-1,keepdim=True)+m.cfg.norm_eps)*m.norm
        return F.linear(z.bfloat16(),m.head).float().argmax(-1).cpu()
