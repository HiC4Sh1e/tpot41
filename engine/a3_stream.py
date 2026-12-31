"""Single-device and 16-device TPOT41 target path. Run with python -m engine.a3_stream."""
import argparse,os
from collections import Counter
import ctypes as C
from pathlib import Path
import time
import torch
import torch_npu
import torch.nn.functional as F
from tokenizers import Tokenizer
from .backbone import Attention, HC, HashState, Engram, _quant, _collapse
from .backbone import _rotate, _rmsnorm, _attend
from .a3_spec import Markov5, SpecA3
from .checkpoint import Checkpoint, load_config, dequant_fp8

stats=Counter()

def tick(key,start):
    stats[key]+=time.perf_counter()-start

unpack=C.CDLL(str(Path(__file__).resolve().parents[1]/'csrc/a3/build/unpack.so')).unpack
unpack.argtypes=[C.c_void_p]*3+[C.c_long]
unpack.restype=None

packed_mv=C.CDLL(str(Path(__file__).resolve().parents[1]/'csrc/a3/build/packed.so')).packed_mv
packed_mv.argtypes=[C.c_void_p]*3+[C.c_int]*5
packed_mv.restype=None

def project(ptr,x,n,repeat,threads):
    assert x.is_contiguous() and x.device.type=='cpu' and x.dtype==torch.bfloat16
    k=x.size(-1)
    routes=len(ptr)//2
    assert k%32==0 and routes==x.numel()//k*repeat
    addresses=(C.c_void_p*len(ptr))(*ptr)
    y=torch.empty(routes,n,dtype=torch.float32)
    packed_mv(addresses,x.data_ptr(),y.data_ptr(),routes,n,k,repeat,threads)
    return y.bfloat16()

class Stream:
    def __init__(self,path,cache_gib):
        self.resident=None
        self.budget=cache_gib*(1<<30)
        self.spec=SpecA3()
        self.cfg=c=load_config(path,int(os.getenv('A3_CONTEXT','512')))
        if not 512<=c.max_seq_len<=81920 or c.max_seq_len%256:
            raise ValueError("A3_CONTEXT requires a multiple of 256 in [512,81920]")
        self.cp=Checkpoint(path,c,0,1,'cpu')
        self.tok=Tokenizer.from_file(str(Path(path)/'tokenizer.json'))
        self.hash=HashState(c,self.tok,torch.device('npu'))
        self.top=self.cp.layer(-1)
        self.shared={}
        self.cache={}
        self.dual_weights={}
        self.addresses={}
        self.graphs={}
        self.target_moe6=False
        self.target_hc6=False
        self.target_dual6=False
        self.graph_enabled=False
        self.threads=0
        self.state={}
        cap=c.max_seq_len
        if (c.n_layers,c.window_size,c.head_dim,c.dim,c.rope_head_dim,c.dspark_block_size,c.kv_source_layers)!=(
                40,128,512,5120,64,5,[2,8,14,20]) or [c.compress_ratios[i] for i in c.kv_source_layers]!=[2,2,2,1]:
            raise ValueError("A3 journal requires the DeepSeek V4.1 Flash 40-layer layout")
        self.rings=torch.zeros(40,1,128,512,device='npu',dtype=torch.bfloat16)
        self.bank=self.rings.new_zeros(5*cap//2*640)
        self.journal=self.bank.new_empty(6*(40*512+4*640))
        self.saved=self.hash.history.clone()
        self.tails=self.bank.new_empty(3,1,1,c.dim)
        self.inputs=self.bank.new_empty(3,1,6,c.dim)
        self.index_keys={}
        offset=0
        for i,ring in enumerate(self.rings.unbind()):
            kv=None
            if i in c.kv_source_layers:
                n=cap//c.compress_ratios[i]
                kv=self.bank[offset:offset+n*512].view(1,n,512)
                self.index_keys[i]=self.bank[offset+n*512:offset+n*640].view(1,n,128)
                offset+=n*640
            self.state[i]=(ring,kv,None)
        self.head=self.top['head.weight'].npu()
        self.norm=self.top['norm.weight'].float().npu()

    def dense(self,i):
        start=time.perf_counter()
        if i not in self.cache:
            out={}
            for k in self.cp._entries(i):
                if k.startswith(('ffn.experts.', 'markov_head.', 'confidence_head.')) or k.endswith('.scale') and not k.startswith('engram.embed.'):
                    continue
                x,t=self.cp.tensor(i,k)
                if t=='F8_E4M3' and not k.startswith('engram.embed.'):
                    scale=self.cp.tensor(i,k[:-6]+'scale')[0]
                    if k=='engram.wkv.weight':
                        out['engram.wkv.raw'],out['engram.wkv.raw_scale']=x,scale
                    x=dequant_fp8(x,scale)
                if (k=='engram.wkv.weight' or not k.startswith('engram.')) and x.nbytes<=self.budget:
                    self.budget-=x.nbytes
                    x=x.npu()
                out[k]=x
            self.cache[i]=out
        result={k:x.npu() if not k.startswith('engram.') else x for k,x in self.cache[i].items()}

        tick('dense',start)
        return result

    def weight(self,i,e,j):
        start=time.perf_counter()
        k=f'ffn.experts.{e}.w{j}.'
        raw=self.cp.tensor(i,k+'weight')[0]
        sc=self.cp.tensor(i,k+'scale')[0]
        assert raw.numel()==sc.numel()*16 and raw.element_size()==sc.element_size()==1
        w=torch.empty((raw.shape[0],raw.shape[1]*2),dtype=torch.bfloat16)
        unpack(raw.data_ptr(),sc.data_ptr(),w.data_ptr(),sc.numel())
        tick('unpack',start)
        start=time.perf_counter()
        out=w.npu()
        tick('copy_wait',start)
        stats['expert_MiB']+=w.nbytes/2**20
        return out

    def route(self,i,e):
        key=(i,e)
        if key not in self.addresses:
            ptr=[]
            for j in (1,3,2):
                prefix=f'ffn.experts.{e}.w{j}.'
                raw=self.cp.tensor(i,prefix+'weight')[0]
                sc=self.cp.tensor(i,prefix+'scale')[0]
                n,k=raw.size(0),raw.size(1)*2
                if j==1:
                    hidden=n
                assert (n,k)==((self.cfg.dim,hidden) if j==2 else (hidden,self.cfg.dim))
                assert raw.is_contiguous() and sc.is_contiguous() and k%32==0
                assert raw.nbytes==n*k//2 and sc.nbytes==n*k//32
                # Checkpoint.files owns all mappings until the model is destroyed.
                ptr.extend((raw.data_ptr(),sc.data_ptr()))
            self.addresses[key]=(ptr,hidden)
        return self.addresses[key]

    def routed(self,i,inp,ids,weights,y):
        t=time.perf_counter()
        routes=ids.size(1)
        first,second=[],[]
        for e in ids.flatten().tolist():
            ptr,width=self.route(i,e)
            if first and width!=hidden:
                raise ValueError("inconsistent expert widths")
            hidden=width
            first.extend(ptr[:4])
            second.extend(ptr[4:])
        tick('routing_wait',t)
        t=time.perf_counter()
        pair=project(first,inp.cpu().contiguous(),hidden,2*routes,self.threads)
        gate,up=pair.view(-1,2,hidden).npu().float().unbind(1)
        tick('gate_up',t)
        t=time.perf_counter()
        mid=F.silu(gate.clamp_max(10))*up.clamp(-10,10)*weights.reshape(-1,1)
        z=_quant(mid.bfloat16()).cpu().contiguous()
        tick('activation',t)
        t=time.perf_counter()
        parts=project(second,z,self.cfg.dim,1,self.threads)
        tick('down',t)
        for part in parts.view(-1,routes,self.cfg.dim).npu().unbind(1):
            y=y+part.float()
        return y

    def quant(self,x):
        return self.resident.quant(x) if self.resident else _quant(x)

    def moe(self,i,x,w,packet_only=False,defer_w2=False,prepared=None,route_logits=None,draft_bridge=None,draft_shared=None,route_only=False,draft_logits=None):
        t=time.perf_counter()
        flat=x.flatten(0,1)
        draft=isinstance(i,tuple) and getattr(self,'draft_chain',False)
        picked=None
        if draft_shared is not None:
            assert draft and prepared is None and route_logits is None
            inp,logits,y,picked=draft_shared
        elif route_logits is not None:
            logits=route_logits
        elif draft:
            from .a3_draft import gate_up
            inp=self.quant(flat)
            if flat.size(0)==7:
                logits=draft_logits if draft_logits is not None else F.linear(flat.float(),w['ffn.gate.weight'].float())
                pair=tuple(F.linear(inp,w[f'ffn.shared_experts.w{j}.weight']).float() for j in (1,3))
            else:
                logits,pair=gate_up(self.spec,flat,inp,w)
        else:
            gate_w=w['ffn.gate.weight'].float()
            if getattr(self,'verify_six',False):
                logits=torch.cat([F.linear(row.float(),gate_w) for row in flat.split(1)])
            else:
                logits=F.linear(flat.float(),gate_w)
        if picked is not None:
            ids,weights=picked
        else:
            score=F.softplus(logits).sqrt()
            ids=(score+w['ffn.gate.bias'].float()).topk(self.cfg.dspark_n_activated_experts if isinstance(i,tuple) else self.cfg.n_activated_experts).indices
            weights=score.gather(1,ids)
            weights=weights*self.cfg.route_scale/(weights.sum(-1,keepdim=True)+1e-20)
        native_up=packet_only and getattr(self,'up40',False) and not draft
        if prepared is not None:
            assert native_up
            inp,result,mid,shared_out=prepared
            if mid is None:
                pair=result.bfloat16().float().unbind()
        elif native_up:
            lut=self.resident.luts[flat.device]
            matrices=[w[f'ffn.shared_experts.w{j}.weight'] for j in (1,3)]
            assert flat.shape==(8,5120) and flat.dtype==torch.bfloat16
            assert all(t.shape==(2304,5120) and t.dtype==flat.dtype for t in matrices)
            inp=torch.empty_like(flat)
            result=flat.new_empty(2,8,2304,dtype=torch.float32)
            self.spec.bind('target_up',[flat,lut,inp,*matrices,result],lut.numel())()
            pair=result.bfloat16().float().unbind()
        elif not draft:
            inp=self.quant(flat)
        def shared_down(mid,weight):
            if isinstance(i,tuple) or os.getenv("SHARED_K288")!="1":
                return F.linear(mid,weight).float()
            if not hasattr(self,"down_cache"):
                self.down_cache={}
            if i not in self.down_cache:
                self.down_cache[i]=[v.contiguous() for v in weight.split(288,1)]
            result=[]
            for chunk in mid.split(8):
                buf=F.pad(chunk,(0,0,0,8-len(chunk))).contiguous()
                outputs=torch.empty(8,8,5120,device=mid.device,dtype=torch.float32)
                for rank,part in enumerate(self.down_cache[i]):
                    self.spec.bind("down288",[buf,part,outputs[rank]],rank)()
                y=outputs[0]
                for part in outputs[1:].unbind():
                    y=y+part
                result.append(y[:len(chunk)])
            return torch.cat(result).bfloat16().float()
        def expert(z,get,p):
            gate,up=pair if draft or native_up else (F.linear(z,get(1)).float(),F.linear(z,get(3)).float())
            gate=gate.clamp_max(10)
            up=up.clamp(-10,10)
            mid=F.silu(gate)*up*p
            mid=self.quant(mid.bfloat16())
            if defer_w2:
                assert packet_only and not draft
                return mid
            return shared_down(mid,get(2))
        if prepared is not None and shared_out is not None and defer_w2:
            return torch.cat([t.contiguous().view(torch.int16).flatten()
                              for t in (inp,ids,weights)]),shared_out
        if draft_shared is not None:
            pass
        elif prepared is not None and mid is not None:
            y=mid if defer_w2 else shared_down(mid,w['ffn.shared_experts.w2.weight'])
        else:
            y=expert(inp,lambda j:w[f'ffn.shared_experts.w{j}.weight'],1)
        if defer_w2:
            return torch.cat([t.contiguous().view(torch.int16).flatten()
                              for t in (inp,ids,weights)]),(y,w['ffn.shared_experts.w2.weight'])
        if packet_only:
            return torch.cat([t.contiguous().view(torch.int16).flatten()
                              for t in (inp,ids,weights,y.bfloat16())])
        if route_only:
            return inp,ids,weights,y
        if self.resident:
            if draft:
                y=self.draft_runner.routed(i,inp,ids,weights,y,draft_bridge)
                if draft_bridge is not None: return y
            else:
                y=self.resident.run(i,inp,ids,weights,y,six=(self.target_moe6 or getattr(self,"target_moe8",False)) and self.verify_six)
            tick('moe',t)
            return y.view_as(x).bfloat16()
        if self.threads and flat.size(0)<=8:
            y=self.routed(i,inp,ids,weights,y)
            tick('moe',t)
            return y.view_as(x).bfloat16()
        groups={}
        for row,experts in enumerate(ids.tolist()):
            for col,e in enumerate(experts):
                groups.setdefault(e,[]).append((row,col))
        for e,pairs in groups.items():
            r,c=zip(*pairs)
            rows=torch.tensor(r,device='npu')
            cols=torch.tensor(c,device='npu')
            part=expert(inp.index_select(0,rows),lambda j:self.weight(i,e,j),weights[rows,cols,None])
            y.index_copy_(0,rows,y.index_select(0,rows)+part)
        tick("moe",t)
        return y.view_as(x).bfloat16()

    def prepare(self,hc,h,pre,raw=None,layer_key=None):
        # The caller consumes post/comb before the next prepare on this stream.
        # Copy pre first because it can alias the previous graph output.
        if h.size(1) in (6,8) and getattr(self,'verify_six',False):
            if self.target_dual6:
                from .ops_attn import pack_fn_dual
                assert layer_key is not None
                if layer_key not in self.dual_weights:
                    self.dual_weights[layer_key]=pack_fn_dual(hc.fn)
                hc.fn=self.dual_weights[layer_key]
            def compute(hc,h,pre,collapsed=None):
                if self.target_hc6:
                    from .a3_target import prepare6
                    return prepare6(self.spec,hc,h,pre,collapsed,self.target_dual6)
                parts=[hc.prepare_ref(h[:,j:j+1],pre[:,j:j+1]) for j in range(h.size(1))]
                return tuple(torch.cat(t,1) for t in zip(*parts))
        else:
            def compute(hc,h,pre,collapsed=None):
                return hc.prepare_ref(h,pre)
        if getattr(getattr(self,'plan40',None),'capturing',False) or not self.graph_enabled or h.size(1) not in (1,5,6,7,8):
            return compute(hc,h,pre,raw)
        key=(h.size(1),getattr(self,"verify_six",False),raw is not None)
        src=(pre,h,hc.fn,hc.base,hc.scale,hc.norm)+(() if raw is None else (raw,))
        if key not in self.graphs:
            import copy
            fixed=copy.copy(hc)
            buffers=tuple(x.contiguous().clone() for x in src)
            p,z,fixed.fn,fixed.base,fixed.scale,fixed.norm,*extra=buffers
            stream=torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(2):
                    compute(fixed,z,p,*extra)
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=stream):
                    out=compute(fixed,z,p,*extra)
            torch.npu.current_stream().wait_stream(stream)
            self.graphs[key]=(buffers,graph,out,stream)
        buffers,graph,out,_=self.graphs[key]
        for dst,x in zip(buffers,src):
            dst.copy_(x)
        graph.replay()
        return out

    def hashes(self,ids,*,history_only=False):
        s=self.hash
        result=s.table.new_empty(1,ids.size(1),*s.moduli.shape)
        previous=s.history.clone()
        self.spec.bind('engram_hash4',[ids.npu(),s.table,previous,s.history,s.limbs,s.moduli,s.origins,result],1,ids.size(1))()
        return None if history_only else result.cpu()

    def target_layers(self,ids,pos,h,pre,hashes,plan,embeddings=()):
        c=self.cfg
        native=self.verify_six and self.target_hc6
        if native: from .a3_target import finish6
        raw=None
        late_taps=bool(plan and self.loop40 and plan.capturing and not plan.warming)
        taps=[]
        next_inputs=None
        tap_out=None
        if plan: plan.engram_kv={}
        if late_taps and (self.cursor40 or pos+8<=128):
            assert tuple(c.dspark_target_layer_ids)==(37,38,39)
            tap_out=h.new_empty(1,8,15360)
            for j,layer in enumerate(c.engram_layer_ids):
                eng=plan.layer(layer)[4]
                if os.getenv("ENGRAM_WKV6")=="1":
                    plan.engram_kv[layer]=(embeddings[j],eng.weight,eng.wkv)
                else:
                    kv=torch.cat([torch.nn.functional.linear(x.to(eng.wkv.dtype),eng.wkv)
                                  for x in embeddings[j].split(1,1)],1)
                    plan.engram_kv[layer]=(kv,eng.weight)
            h,pre,next_inputs=plan.after_attention(-1,h,None,None,None,pre,pos)
        for i in range(c.n_layers):
            if plan:
                w,a,f,att,eng=plan.layer(i)
            else:
                w=self.dense(i)
                a=HC(c,w,'attn')
                f=HC(c,w,'ffn')
                att=Attention(c,i,w,self.shared,tp=1)
            if i in c.engram_layer_ids and next_inputs is None:
                raw=None
                if not plan: eng=Engram(c,i,w,0,1)
                idx=c.engram_layer_ids.index(i)
                emb=embeddings[idx] if embeddings else eng.local_lookup(hashes[...,idx,:])
                if not plan: eng.wkv,eng.weight=eng.wkv.npu(),eng.weight.npu()
                emb=emb.npu()
                if self.verify_six:
                    h=torch.cat([eng.inject_ref(z,v) for z,v in zip(h.split(1,1),emb.split(1,1))],1)
                else:
                    h=eng.inject_ref(h,emb)
            att.ring,att.kv,att.tail=self.state[i]
            att.keys=self.index_keys.get(i)
            if native and plan and ids.size(1)==8 and not plan.native8:
                if i in c.dspark_target_layer_ids:
                    taps.append(h.float().mean(2).bfloat16())
                att.verify_six=True
                h,pre,raw=plan.layer8(i,pos,h,pre,raw)
                continue
            projected=None
            if next_inputs is None:
                if native and plan and self.sink40:
                    from .a3_target import prepare6
                    x,pre,post,comb=prepare6(self.spec,a,h,pre,raw,defer_balance=True)
                else:
                    x,pre,post,comb=self.prepare(a,h,pre,raw,(i,'attn'))
            else:
                x,pre,post,comb,projected=next_inputs
            if i in c.dspark_target_layer_ids:
                if tap_out is not None:
                    plan.chain.rows[i][62]=tap_out.data_ptr()+(i-37)*5120*2
                else:
                    taps.append(h if late_taps else h.float().mean(2).bfloat16())
            if pos and ids.size(1)==self.inputs.size(2) and i in (2,8,14):
                if projected is None or len(projected)!=9: self.inputs[(2,8,14).index(i)].copy_(x)
            att.verify_six=self.verify_six
            if native and plan and plan.projections:
                out=plan.attention(i,x,pos,projected)
            else:
                out=att.forward_prefill(x,pos,quant=self.quant)
            self.state[i]=(att.ring,att.kv,att.tail)
            if native and plan and ids.size(1)==8 and plan.native8:
                h,pre,next_inputs=plan.after_attention(i,h,out,post,comb,pre,pos)
                raw=None
                continue
            if native:
                h,raw=finish6(self.spec,h,out,post,comb,pre)
            else:
                h=a.finish_ref(h,out,post,comb)
            x,pre,post,comb=self.prepare(f,h,pre,raw,(i,'ffn'))
            ff=self.moe(i,x,w)
            if native:
                h,raw=finish6(self.spec,h,ff,post,comb,pre)
            else:
                h=f.finish_ref(h,ff,post,comb)
            if i%5==0 and os.getenv("QUIET_DECODE")!="1":
                print('layer',i,'elapsed',round(time.monotonic()-self.start,2),flush=True)
        if late_taps: plan.engram_kv={}
        if tap_out is not None: return h,pre,tap_out
        if late_taps: taps=[z.float().mean(2).bfloat16() for z in taps]
        return h,pre,torch.cat(taps,-1)

    def forward(self,ids,pos,device_output=False,prepared=None,cursor=None,finish=None):
        c=self.cfg
        self.verify_six=bool(pos and ids.size(1)==getattr(self,"draft_width",5)+1)
        native=self.verify_six and self.target_hc6
        if prepared is None:
            hashes=self.hashes(ids)
            h=F.embedding(ids,self.top['embed.weight']).npu().unsqueeze(2).expand(-1,-1,4,-1).contiguous()
            pre=torch.eye(4)[0].expand(1,ids.size(1),4).contiguous().npu()
        else:
            h,pre,hashes=prepared
        plan=getattr(self,'plan40',None)
        if native and plan and plan.whole:
            h,pre,self.taps=(plan.run8 if ids.size(1)==8 else plan.run40)(ids,pos,h,pre,hashes,cursor)
        else:
            h,pre,self.taps=self.target_layers(ids,pos,h,pre,hashes,plan)
        self.verify_six=False
        if native and plan and ids.size(1)==8 and getattr(plan,'prefix_prediction',None) is not None:
            result,plan.prefix_prediction=plan.prefix_prediction,None
            return result if device_output else result.cpu()
        if native and plan and plan.whole and ids.size(1)==8 and device_output and finish is None:
            if not hasattr(self,'head8'):
                mode=os.getenv('K7_HEAD8')
                self.head8=None
                if mode:
                    from .k7_head8 import Head8
                    self.head8=Head8(self,mode)
            if self.head8 is not None:
                return self.head8(h,pre,device_output,finish,pos)
        return self._predict(h,pre,device_output,finish,pos)

    def _predict(self,h,pre,device_output,finish,pos):
        c=self.cfg
        if finish is not None and self.verifier_input:
            assert c.norm_eps==1e-20 and self.taps.shape==(1,6,15360) and self.taps.dtype==torch.bfloat16
            finish[0].insert(-2,self.taps)
            return self.vocab_tp.verify_peer6((h,pre,self.norm),self.spec,self.resident.tp,finish)
        raw=_collapse(h,pre).float()
        z=raw*torch.rsqrt(raw.square().mean(-1,keepdim=True)+c.norm_eps)*self.norm
        if getattr(self,'verifier_mx',False): z=z.bfloat16().float()
        if getattr(self,'vocab_tp',None) is not None:
            if device_output and self.vocab_seed:
                if getattr(self,'verifier_peer',False):
                    if finish is not None:
                        assert self.taps.shape==(1,6,15360) and self.taps.dtype==torch.bfloat16
                        finish[0].insert(-2,self.taps)
                    return self.vocab_tp.verify_peer6(z.contiguous(),self.spec,self.resident.tp,finish)
                if self.vocab_tp.mx is not None:
                    return self.vocab_tp.verify6(z.contiguous(),self.spec)
                return self.vocab_tp(z.bfloat16(),self.spec)
            if not device_output and getattr(self,'audit_head',None) is not None:
                return self.audit_head(z[:,-1:].contiguous(),pos+z.size(1)-1)
            scores=self.vocab_tp(z.bfloat16())
        else:
            scores=F.linear(z.bfloat16().to(self.head.device),self.head).to(z.device)
        if device_output and getattr(self,'vocab_seed',False):
            assert scores.shape==(1,6,129280) and scores.dtype==torch.bfloat16
            partial=scores.new_empty((6,32,8),dtype=torch.float32)
            self.spec.bind('vocab_part',[scores,partial])()
            return partial
        result=scores.float().argmax(-1)
        return result if device_output else result.cpu()


    def allocate_step(self,table):
        # Single sequence, one stream. The next Journal starts only after
        # verify() has consumed the previous keep record and all peer writes.
        w=self.embed_npu
        assert self.device_cursor and self.verifier_finish and self.verifier_input
        assert self.engram_chain and self.engram_tp8 and hasattr(self,"embed_owners")
        assert table.dtype==torch.float32 and w.dtype==torch.bfloat16
        return (w.new_empty(1,5,4,5120),table.new_empty(24),torch.empty_like(table[:5]),
                w.new_empty(5,5120),table.new_empty(16,5,8192),
                w.new_empty(6,dtype=torch.long),self.hash.table.new_empty(1,6,*self.hash.moduli.shape),
                table.new_empty(129280+5*256+16*128),w.new_empty(8,dtype=torch.int32),
                w.new_empty(1,6,15360))

    def draft_start(self,anchor,pos,table):
        w=self.embed_npu
        if getattr(self,"reuse_step",False):
            if not hasattr(self,"step_buffers"):
                self.step_buffers=self.allocate_step(table)
            h,pre,window=self.step_buffers[:3]
        else:
            h=w.new_empty(1,5,4,5120)
            # DMA writes a whole 32-byte line at the end.
            pre=w.new_empty(24,dtype=torch.float32)
            window=torch.empty_like(table[:5])
        if getattr(self,'device_cursor',False):
            # Journal and fused restore only read this word. Isolate each cache line.
            if not hasattr(self,'positions'):
                self.positions=torch.arange(self.cfg.max_seq_len,dtype=torch.int32)[:,None].expand(-1,16).contiguous().to(w.device)
            cursor=self.positions[pos,:1]
        else:
            cursor=torch.tensor([pos],dtype=torch.int32,device=w.device)
        assert table.dtype==torch.float32 and window.numel()==320 and pos+6<=len(table)
        extra=[]
        if hasattr(self,'embed_owners'):
            self.resident.tp.enable_peers()
            extra=[self.embed_owners]
        name='shard_start' if extra else 'draft_start'
        if os.getenv("DIRECT_CURSOR")=="1":
            assert extra and self.device_cursor and self.cursor40
            if not hasattr(self,"target_cursor"):
                self.target_cursor=cursor.new_empty(16)
            if os.getenv("DEVICE_STEP")=="1":
                cursor=self.target_cursor[8:]
                if not self.draft_banks:
                    cursor.copy_(torch.tensor([pos,anchor,0,0,0,0,0,0],dtype=torch.int32))
            extra.append(self.target_cursor)
            name='shard_cursor'
        launch=self.spec.bind(name,[self.rings,self.bank,self.journal,self.hash.history,
                       self.saved,cursor,table,window,w,h,pre]+extra,self.cfg.max_seq_len,
                       pos,anchor,self.cfg.dspark_noise_token_id,129280 if extra else len(w))
        launch()
        if name=="shard_cursor": self.start_op=launch
        return h,pre[:20].view(1,5,4),window,extra[-1][:1] if name=='shard_cursor' else cursor

    def draft(self,anchor,pos,hidden,start=None):
        c=self.cfg
        table=self.shared[("rope",False)]
        cached=getattr(self,'draft_cache',False)
        if cached:
            # Hidden contains only newly committed rows, including the initial prefill.
            if not self.draft_banks:
                self.draft_pos=pos-hidden.size(1)
            assert self.draft_pos+hidden.size(1)==pos
        k=getattr(self,"draft_width",c.dspark_block_size)
        if start is not None:
            h,pre,angles,_=start
        else:
            angles=table[pos:pos+k]
            ids=torch.tensor([[anchor]+[c.dspark_noise_token_id]*(k-1)])
            h=F.embedding(ids,self.top['embed.weight']).npu().unsqueeze(2).expand(-1,-1,4,-1).contiguous()
            pre=torch.eye(4)[0].expand(1,k,4).contiguous().npu()
        if getattr(self,'draft_chain',False):
            from .a3_draft import DraftChain
            assert start is not None or k==7
            if not hasattr(self,'draft_runner'):
                self.draft_runner=DraftChain(self)
            if k==7 and self.boundary7:
                # packet[0] holds the count, packet[1:n+1] the emitted tokens.
                next_id=start[3] if start is not None else None
                if next_id is None:
                    next_id=torch.tensor([anchor],device=h.device)
                block=self.draft_runner.run(h,pre,angles,table[self.draft_pos:pos],hidden,next_id)
                self.draft_pos=pos
                return block
            h,pre,ff,post,comb=self.draft_runner.run(h,pre,angles,table[self.draft_pos:pos],hidden)
            w=self.draft_runner.stages[-1]
            if k==7:
                h=self.draft_runner.hc[-1][1].finish_ref(h,ff,post,comb)
                def norm(z,key):
                    return _rmsnorm(z,w[key+'.weight'].float(),c.norm_eps)
        else:
            for stage in range(c.n_mtp_layers):
                i=('mtp',stage)
                w=self.dense(i)
                def norm(z,key):
                    return _rmsnorm(z,w[key+'.weight'].float(),c.norm_eps)
                def proj(z,key):
                    return F.linear(self.quant(z),w[key+'.weight'])
                if not stage:
                    seed=hidden if hasattr(self,'seed_lut') else self.quant(hidden)
                    main=norm(F.linear(seed,w['main_proj.weight']),'main_norm')
                a,f=HC(c,w,'attn'),HC(c,w,'ffn')
                x,pre,post,comb=self.prepare(a,h,pre)
                if cached:
                    if not stage:
                        if not hasattr(self,'draft_qkv'):
                            stages=[self.dense(('mtp',j)) for j in range(c.n_mtp_layers)]
                            self.draft_qkv=[torch.cat((d['attn.wq_a.weight'],d['attn.wkv.weight'])) for d in stages]
                            self.seed_wkv=torch.cat([d['attn.wkv.weight'] for d in stages])
                            self.seed_norm=torch.stack([d['attn.kv_norm.weight'].float() for d in stages])
                        # Like DSpark.seed_prefill, project all stages together.
                        seeds=F.linear(self.quant(main),self.seed_wkv).unflatten(-1,(c.n_mtp_layers,c.head_dim))
                        seeds=_rmsnorm(seeds,self.seed_norm,c.norm_eps)
                        seeds=self.quant(_rotate(seeds,table[self.draft_pos:pos]))
                    qr,kv=F.linear(self.quant(x),self.draft_qkv[stage]).split((c.q_lora_rank,c.head_dim),-1)
                    qr=norm(qr,'attn.q_norm')
                    kv=self.quant(_rotate(norm(kv,'attn.kv_norm'),angles))
                else:
                    qr=norm(proj(x,'attn.wq_a'),'attn.q_norm')
                    kv=norm(proj(torch.cat([main,x],1),'attn.wkv'),'attn.kv_norm')
                    kv=self.quant(_rotate(kv,table[pos-main.size(1):pos+k]))
                q=proj(qr,'attn.wq_b').view(1,k,c.n_heads,c.head_dim)
                if cached:
                    past=seeds[:,:,stage]
                    if stage<len(self.draft_banks):
                        past=torch.cat((self.draft_banks[stage],past),1)
                    else:
                        self.draft_banks.append(None)
                    # Only target-confirmed seed rows persist. Never cache the noise rows.
                    self.draft_banks[stage]=past[:,-c.window_size:].clone()
                    kv=torch.cat((self.draft_banks[stage],kv),1)
                if k==5 and getattr(self,'full_draft_attention',False) and kv.size(1)<=64:
                    from .a3_attention import draft_attention
                    o=draft_attention(self.spec,self.draft_lut,q,kv,w['attn.attn_sink'],angles)
                    o=o.view(1,k,c.o_groups,-1)
                else:
                    o=_attend(_rotate(q,angles),kv[:,None],None,w['attn.attn_sink'])
                    if k==5 and getattr(self,'draft_lut',None) is not None:
                        from .a3_attention import draft_tail
                        o=draft_tail(self.spec,self.draft_lut,o,angles).view(1,k,c.o_groups,-1)
                    else:
                        o=self.quant(_rotate(o,angles,True).view(1,k,c.o_groups,-1))
                wo=w['attn.wo_a.weight'].view(c.o_groups,c.o_lora_rank,-1)
                down=torch.cat([F.linear(o[:,:,g],wo[g]) for g in range(c.o_groups)],-1)
                h=a.finish_ref(h,proj(down,'attn.wo_b'),post,comb)
                x,pre,post,comb=self.prepare(f,h,pre)
                ff=self.moe(i,x,w)
                if stage+1==c.n_mtp_layers and start is not None and hasattr(self,'draft_head_mx'):
                    break
                h=f.finish_ref(h,ff,post,comb)
        if cached:
            self.draft_pos=pos
        if start is not None and hasattr(self,'draft_head_mx'):
            assert c.norm_eps==1e-20
            tail=(h.contiguous(),pre.float().contiguous(),w['norm.weight'].float().contiguous(),
                  ff.bfloat16().contiguous(),post.float().contiguous(),comb.float().contiguous())
            if getattr(self,"reuse_step",False):
                hx,logits,block=self.step_buffers[3:6]
            else:
                hx=h.new_empty(5,5120)
                logits=hx.new_empty(16,5,8192,dtype=torch.float32)
                block=torch.empty(6,dtype=torch.long,device='npu')
            return block,self.chain5_input(anchor,logits,block,hx,tail)
        logits=F.linear(norm(_collapse(h,pre),'norm').to(self.head.device),self.head)[0].to(h.device).float()
        block=torch.empty(k+1,dtype=torch.long,device='npu')
        if start is not None and getattr(self,'chain5',False):
            return block,self.chain5_input(anchor,logits,block)
        if getattr(self,'markov_input',False):
            partial=self.markov(torch.tensor([anchor],device='npu'),logits,block,self.spec)
            return block,partial
        self.markov(torch.tensor([anchor],device='npu'),logits,block)
        return block

    def enable_draft_head(self):
        from .ops_attn import quantize_e4m3_e8m0
        self.draft_head_mx=torch.empty_like(self.head)
        for src,dst in zip(self.top['head.weight'].split(1024),self.draft_head_mx.split(1024)):
            raw,scale=quantize_e4m3_e8m0(src)
            val=raw.view(torch.float8_e4m3fn).float().view(-1,160,32)
            dst.copy_((val * torch.exp2(scale.float()-127).unsqueeze(-1)).reshape_as(src).bfloat16())

    def bind_tp_tail(self,leader,size,anchor):
        # 18 contiguous tiles per rank. Keep every link and local shard
        # alive across graph capture, including the leader's activation.
        hx=leader[14]
        if not hasattr(self,"tail_storage"):
            from .a3_tp8 import bookend_devices
            self.tail_storage=[]
            for r,physical in enumerate(bookend_devices("tail")):
                with torch.npu.device(physical):
                    start=16128*r+(256 if r else 0)
                    stop=start+(16128 if r else 16384)
                    dev=torch.device("npu",physical)
                    def alloc(n,dtype=torch.float32):
                        return torch.empty(n,dtype=dtype,device=dev)
                    def local(w):
                        return w.to(dev,copy=True)
                    self.tail_storage.append((alloc(320),torch.zeros(160,dtype=torch.int32,device=dev),
                        alloc(129280+5*288+18*128),local(self.markov.head[start:stop]),
                        local(self.draft_head_mx[start:stop]),local(self.markov.embed),
                        alloc(18*4800),alloc(25600,torch.bfloat16),alloc(6,torch.long)))
        ptr=[v[0].data_ptr() for v in self.tail_storage]+[int(os.getenv("TAIL_SINGLE_REDUCE")=="1")]+[v[1].data_ptr() for v in self.tail_storage]
        ptr+=[hx.data_ptr(),self.target_cursor.data_ptr()]
        if os.getenv("TARGET_CLOCKS")=="1" and not hasattr(self,"tail_ticks"):
            self.tail_ticks=torch.zeros(9,dtype=torch.long,device=hx.device)
        ptr.append(self.tail_ticks.data_ptr() if hasattr(self,"tail_ticks") else 0)
        if getattr(self,"tail_ptr",None)!=ptr:
            self.tail_ptr=ptr
            self.tail_links=[torch.tensor(ptr,device=v[0].device,dtype=torch.long) for v in self.tail_storage]
        self.tail_workers={}
        for r,(_,_,buf,head,hw,embed,scores,x,ids) in enumerate(self.tail_storage):
            with torch.npu.device(buf.device):
                args=[buf]*len(leader) if r else leader.copy()
                args[0]=scores
                args[2:4]=[head,buf]
                args[15]=hw
                if r:
                    args[:2]=[scores,embed]
                    args[4]=ids
                    args[14]=x
                op=self.spec.bind("tp_chain5",args+[self.tail_links[r]],size,anchor,r)
                if r:
                    self.tail_workers[buf.device.index]=op
                else:
                    main=op
        for r,op in self.tail_workers.items():
            with torch.npu.device(r):
                op()
        return main

    def chain5_input(self,anchor,logits,block,hx=None,tail=None):
        s=self.hash
        w=self.embed_npu
        assert w.shape==((16160,5120) if hasattr(self,'embed_owners') else (129280,5120)) and logits.shape==((5,129280) if hx is None else (16,5,8192))
        if hx is not None:
            assert hx.numel()==5*5120 and hx.dtype==self.draft_head_mx.dtype==torch.bfloat16
        assert logits.dtype==torch.float32 and block.dtype==torch.int64 and block.numel()==6
        assert self.markov.head.dtype==self.markov.embed.dtype==torch.bfloat16
        direct=getattr(getattr(self,"plan40",None),"direct_inputs",None) if tail is not None else None
        if direct is not None:
            h,pre,rows=direct
        else:
            h=w.new_empty(1,6,4,5120)
            pre=logits.new_empty(1,6,4)
        if getattr(self,"reuse_step",False):
            hashes,scratch=self.step_buffers[6:8]
        else:
            hashes=s.table.new_empty(1,6,*s.moduli.shape)
            scratch=logits.new_empty(129280+5*256+16*128)
        args=[] if hx is None else [hx,self.draft_head_mx]
        name='chain5' if hx is None else 'head_chain5'
        if tail is not None:
            dh,dpre,norm,ff,post,comb=tail
            assert ff.numel()==25600 and ff.dtype==torch.bfloat16
            assert post.numel()==20 and comb.numel()==80 and post.dtype==comb.dtype==torch.float32
            assert all(v.is_contiguous() for v in tail)
            assert dh.shape==(1,5,4,5120) and dh.dtype==torch.bfloat16
            assert dpre.numel()==20 and norm.numel()==5120 and dpre.dtype==norm.dtype==torch.float32
            args.extend(tail)
            name='epilogue_chain5'
        extra=[]
        result=hashes
        if tail is not None and getattr(self,'engram_chain',False):
            tp=self.plan40.engram_tp
            if direct is None:
                rows=w.new_empty(2,1,6,6144)
            args.extend([tp.loc,tp.lut,self.seed_lut,rows])
            extra=[self.seed_lut.numel()]
            name='engram_chain5'
            if hasattr(self,'embed_owners'):
                name='shard_chain5'
                args.append(self.embed_owners)
                if os.getenv("DEVICE_STEP")=="1":
                    name="device_chain5"
                    args.append(self.target_cursor)
            result=rows
        buffers=[logits,self.markov.embed,self.markov.head,scratch,block,
                 s.history,s.table,w,h,pre,s.limbs,s.moduli,s.origins,hashes]+args
        if name=="device_chain5" and os.getenv("TAIL_TP8")=="1":
            launch=self.bind_tp_tail(buffers,*extra,anchor)
        else:
            launch=self.spec.bind(name,buffers,*extra,anchor)
        launch()
        if name=="device_chain5": self.tail_op=launch
        if result is not hashes and getattr(self,"inspect_step",False) and os.getenv("CHECK_ENGRAM")=="1":
            self.inspect_rows=(hashes,result)
        return h,pre,result if getattr(self,'engram_tp8',False) else hashes.cpu()

    def enable_journal_embed(self,shard=False):
        w=self.top['embed.weight']
        assert w.dtype==torch.bfloat16 and w.shape[1]==5120 and self.hash.moduli.numel()==48
        if shard:
            assert w.shape==(129280,5120)
            self.embed_shards=[part.contiguous().to(f'npu:{i}') for i,part in enumerate(w.chunk(8))]
            self.embed_npu=self.embed_shards[0]
            self.embed_owners=torch.tensor([t.data_ptr() for t in self.embed_shards],dtype=torch.long,device='npu:0')
        else:
            self.embed_npu=w.contiguous().npu()

    def journal_embed(self,buffers,pos,stop,partial=None,backed_up=False):
        s=self.hash
        h=self.embed_npu.new_empty(1,6,4,5120)
        pre=h.new_empty((1,6,4),dtype=torch.float32)
        hashes=s.table.new_empty(1,6,*s.moduli.shape)
        extra=[self.embed_npu,h,pre,s.limbs,s.moduli,s.origins,hashes]
        name='journal_embed'
        if partial is not None:
            name='markov_input'
            extra.append(partial)
        if backed_up:
            name="target_"+name
        self.spec.bind(name,buffers+extra,
                       6,self.cfg.max_seq_len,pos,stop,self.embed_npu.size(0))()
        return h,pre,hashes if getattr(self,'engram_tp8',False) else hashes.cpu()

    def journal8(self,block,pos):
        s=self.hash
        assert block.dtype==torch.int64 and block.numel()==8
        assert s.history.numel()==3 and s.moduli.numel()==48
        old=self.rings.new_empty(40,1,8,512)
        h=self.embed_npu.new_empty(1,8,4,5120)
        pre=h.new_empty(1,8,4,dtype=torch.float32)
        hashes=s.table.new_empty(1,8,*s.moduli.shape)
        owners=getattr(self,'embed_owners',None)
        extra=[] if owners is None else [owners]
        if extra:
            self.resident.tp.enable_peers()
        self.spec.bind('shard8' if extra else 'journal8',[block,s.table,s.history,self.saved,s.limbs,
            s.moduli,s.origins,hashes,self.rings,old,self.embed_npu,h,pre,*extra],
            pos,129280 if extra else self.embed_npu.size(0))()
        return old,(h,pre,hashes.cpu())

    def commit_native8(self,block,pred,pos,old,remaining):
        s=self.hash
        owners=getattr(self,"embed_owners",None)
        packet=block.new_empty(9)
        h=self.embed_npu.new_empty(1,7,4,5120)
        pre=h.new_empty((1,8,4),dtype=torch.float32)
        args=[block,pred.contiguous(),s.table,self.saved,s.history,packet,self.rings,
              old,self.embed_npu,owners if owners is not None else block,h,pre]
        name,params="commit8",[]
        if os.getenv("K7_VERIFY_SEED8")=="1":
            runner=self.draft_runner
            assert runner.seed_rows==8 and self.taps.shape==(1,8,15360)
            assert self.taps.is_contiguous() and self.taps.dtype==torch.bfloat16
            name="verify_seed8"
            lut=runner.seed_lut8
            args.extend([self.taps,torch.empty_like(self.taps),lut,runner.seed_desc,
                         self.shared[("rope",False)][pos:pos+8]])
            params.append(lut.numel())
            runner.pending_seed8=pos
        self.spec.bind(name,args,*params,pos,remaining,self.cfg.dspark_noise_token_id,int(owners is not None))()
        self.next_draft8=(h,pre[:,:7])
        return packet

    def verify_eight(self,block,pos,limit):
        """Verify a seed and seven candidates together, retaining the accepted prefix."""
        slots=(self.verify_offsets+pos)%self.rings.size(2)
        prepared=None
        if self.use_journal8:
            ids=block.reshape(1,8)
            old,prepared=self.journal8(block,pos)
        else:
            ids=block.cpu().reshape(1,8)
            self.saved.copy_(self.hash.history)
            old=self.rings.index_select(2,slots)
        if self.boundary7:
            plan=getattr(self,'plan40',None)
            mode=getattr(plan,'sweep_mode','full')
            # Native K7 verifies eight rows per launch, including in lazy mode.
            # Only the explicit six-token control experiment limits the prefix.
            cap=min(6 if mode=='single' else 8,limit-pos)
            if mode!='full':
                assert plan.native8 and plan.whole and self.use_journal8 and not getattr(self,'vocab_seed',False)
                plan.sweep_remaining=cap
            try:
                pred=self.forward(ids,pos,device_output=True,prepared=prepared)[0]
            finally:
                if mode!='full': plan.sweep_remaining=None
            if self.use_journal8 and os.getenv("K7_COMMIT8")=="1":
                packet=self.commit_native8(block,pred,pos,old,cap)
            else:
                packet=self.plan40.commit8(block,pred,slots,old,cap)
            n,*pred=packet.cpu().tolist()
            assert 1<=n<=cap
            self.next_anchor8=packet[n:n+1] if os.getenv("K7_ANCHOR7")=="1" else None
            if n<8:
                for j,i in enumerate((2,8,14)):
                    tail=self.inputs[j,:,n-1:n].clone() if (pos+n)%2 else None
                    self.state[i]=(*self.state[i][:2],tail)
            return pred[:n]
        pred=self.forward(ids,pos)[0].tolist()
        n=1
        while n<min(8,limit-pos) and ids[0,n].item()==pred[n-1]:
            n+=1
        if n<8:
            self.rings.index_copy_(2,slots[n:],old[:,:,n:].contiguous())
            self.hash.history.copy_(self.saved)
            self.hashes(ids[:,:n].contiguous(),history_only=True)
            # Compressed banks are append-only. Reads end at floor((pos+n)/r)
            # and every later entry is overwritten before becoming visible.
            for j,i in enumerate((2,8,14)):
                tail=self.inputs[j,:,n-1:n].clone() if (pos+n)%2 else None
                self.state[i]=(*self.state[i][:2],tail)
        if os.getenv('QUIET_DECODE')!='1':
            print('parallel7',ids[0].tolist(),'target',pred[:n],'accepted',n-1)
        return pred[:n]

    def verify_serial(self,block,pos,limit):
        """Precision control: same single-row forward as eager greedy, no rollback."""
        ids=block.cpu().tolist()
        emitted=[]
        taps=[]
        for j,token in enumerate(ids):
            pred=self.forward(torch.tensor([[token]]),pos+j)[0,-1].item()
            taps.append(self.taps)
            emitted.append(pred)
            if pos+j+1>=limit or j+1==len(ids) or ids[j+1]!=pred:
                break
        self.taps=torch.cat(taps,1)
        if os.getenv('QUIET_DECODE')!='1':
            print('serial',ids,'target',emitted,'accepted',len(emitted)-1)
        return emitted

    def verify(self,block,pos,limit,start=None):
        if block is None:
            step=self.replay_step
            assert step.limit==limit and pos+6<=self.cfg.max_seq_len and pos<limit
            packet=step.read(pos,getattr(self,"inspect_step",False) or os.getenv("CHECK_CURSOR")=="1")
            n=packet[0]
            assert 1<=n<=min(6,limit-pos),packet
            self.taps=self.step_buffers[9]
            self.draft_runner.pending_seed=(pos,n)
            if os.getenv("CHECK_CURSOR")=="1":
                state=self.target_cursor.tolist()
                assert state[:2]==[pos,self.step_buffers[5][0].item()]
                assert state[8:10]==[pos+n,packet[n+1]]
            for j,i in enumerate((2,8,14)):
                self.state[i]=(*self.state[i][:2],self.tails[j] if (pos+n)%2 else None)
            return packet[2:2+n]
        partial=None
        if isinstance(block,tuple):
            block,partial=block
        ids=block.cpu()[None] if partial is None else None
        cursor=start[3] if start is not None else torch.tensor([pos],dtype=torch.int32,device='npu')
        fused=getattr(self,'fused_verify',False)
        reuse=getattr(self,"reuse_step",False)
        if reuse:
            assert start is not None and fused and isinstance(partial,tuple)
        keep=self.step_buffers[8] if reuse else cursor.new_empty(8 if fused else 1)
        stop=min(pos+6,limit)
        rope=self.shared[("rope",False)]
        window=start[2] if start is not None else torch.empty_like(rope[:5])
        buffers=[self.rings,self.bank,self.journal,self.hash.history,self.saved,
                 self.hash.table,block,cursor,keep,rope,window,*self.inputs.unbind(),self.tails]
        prepared=None
        if isinstance(partial,tuple):
            assert start is not None
            prepared=partial
            ids=block[None] if getattr(self,'engram_tp8',False) else block.cpu()[None]
        elif hasattr(self,'embed_npu'):
            if ids is not None and (ids.min()<0 or ids.max()>=self.embed_npu.size(0)):
                raise ValueError('draft token outside embedding table')
            prepared=self.journal_embed(buffers,pos,stop,partial,backed_up=start is not None)
            if partial is not None:
                ids=block.cpu()[None]
        else:
            self.spec.bind('graph_journal',buffers,6,self.cfg.max_seq_len,pos,stop,0)()
        finish=None
        if getattr(self,'verifier_finish',False):
            assert fused and hasattr(self,'seed_lut')
            seed=self.step_buffers[9] if reuse else self.rings.new_empty(1,6,15360)
            finish=(buffers+[seed,self.seed_lut],(self.seed_lut.numel(),self.cfg.max_seq_len,pos,stop))
        runner=getattr(self,"draft_runner",None)
        project_seed=finish is not None and self.verifier_input and runner is not None and runner.verify_seed_all
        if project_seed:
            assert self.seed_lut.data_ptr()==self.draft_lut.data_ptr()
            if os.getenv("DEVICE_STEP")=="1":
                assert runner.seed_append and runner.peer_q and runner.native_live and reuse
                assert 0<pos<limit<=self.cfg.max_seq_len and runner.append_desc.shape[1]==8
                finish=(finish[0],(*finish[1][:2],0,limit|0x80000000),runner.append_desc)
            else:
                finish=(*finish,runner.append_desc[pos] if runner.seed_append else runner.seed_desc)
        target=self.forward(ids,pos,device_output=True,prepared=prepared,
                            cursor=cursor if getattr(self,'device_cursor',False) else None,finish=finish).flatten()
        if fused:
            if finish is not None:
                self.taps=seed
            elif hasattr(self,'seed_lut'):
                assert self.taps.shape==(1,6,15360) and self.taps.dtype==torch.bfloat16
                seed=torch.empty_like(self.taps)
                name='vocab_seed' if getattr(self,'vocab_seed',False) else 'verify_seed'
                if getattr(self,'verifier_peer',False):
                    assert target.numel()==384
                    name='peer_seed'
                self.spec.bind(name,buffers+[target,self.taps,seed,self.seed_lut],
                               self.seed_lut.numel(),6,self.cfg.max_seq_len,pos,stop)()
                self.taps=seed
            else:
                self.spec.bind('verify_restore',buffers+[target],6,self.cfg.max_seq_len,pos,stop)()
            n,credited,*predictions=keep.tolist()
            if project_seed:
                runner.pending_seed=(pos,n)
            emitted=predictions[:n]
            if os.getenv("CHECK_CURSOR")=="1" and os.getenv("DEVICE_STEP")=="1":
                state=self.target_cursor.tolist()
                assert state[:2]==[pos,block[0].item()] and state[8:10]==[pos+n,emitted[-1]],state
        else:
            accepted,log=torch.zeros_like(cursor),cursor.new_zeros(6)
            token,words=block[:1].clone(),torch.zeros_like(block)
            self.spec.bind('spec_decide',[block,target,cursor,keep,accepted,log],6,pos,stop)()
            self.spec.bind('graph_journal',buffers,6,self.cfg.max_seq_len,pos,stop,1)()
            self.spec.bind('spec_publish',[target,cursor,keep,token,words,token,log],6,pos,stop)()
            n,credited,predictions=keep.item(),accepted.item(),target.tolist()
            emitted=words[:n].tolist()
        assert 1<=n<=6
        for j,i in enumerate((2,8,14)):
            ring,kv,_=self.state[i]
            self.state[i]=(ring,kv,self.tails[j] if (pos+n)%2 else None)
        if not getattr(self,'device_cursor',False) or self.trace_draft:
            print('draft',ids.tolist(),'target',predictions,'accepted',credited)
        return emitted

@torch.inference_mode()
def main(run=None):
    p=argparse.ArgumentParser()
    p.add_argument('--target40-attention',action='store_true',help='Share exact six-row attention graphs by position and compression ratio')
    p.add_argument('--target40-prefetch',action='store_true',help='Warm next HC weights during TP8 merge (implies --target40-boundary)')
    p.add_argument('--target40-qkv',action='store_true',help='Overlap Q/KV L1 staging with MX8 activation quantization')
    p.add_argument('--target40-hcproj',action='store_true',help='Include FP32 HC projection inside WO kernel')
    p.add_argument('--target40-transition',action='store_true',help='Prefetch Q/KV in preceding TP8 merge and consume L1 in the same launch')
    p.add_argument('--target40-next',action='store_true',help='Keep Q/KV panels in L1 across the next HC projection')
    p.add_argument('--target40-pv',action='store_true',help='Fuse six-row probability times value for up to 32 keys per row')
    p.add_argument('--target40-cursor',action='store_true',help='Share the leader graph across positions including ring wrap')
    p.add_argument('--target40-loop',action='store_true',help='Run consecutive consumer layers in a persistent leader loop')
    p.add_argument('--target40-select',action='store_true',help='Select six experts and normalize route weights in the leader kernel')
    p.add_argument('--target40-router',action='store_true',help='Extend the leader span through 384-expert router projection')
    p.add_argument('--target40-span',action='store_true',help='Extend native PV through WO, FFN HC and the shared expert')
    p.add_argument('--target40-nativepv',action='store_true',help='Compute consumer PV inside the TP8 transition')
    p.add_argument('--target40-softmax',action='store_true',help='Normalize compact causal rows in the native kernel')
    p.add_argument('--target40-logits',action='store_true',help='Scale FP32 QK and append attention sink in native transition')
    p.add_argument('--target40-qk',action='store_true',help='Continue through six causal FP32 score matrices')
    p.add_argument('--target40-bank',action='store_true',help='Prepare causal FP32 banks on Vector during WQ_B')
    p.add_argument('--target40-ring',action='store_true',help='Write KV directly into the unwrapped verification ring')
    p.add_argument('--target40-rotq',action='store_true',help='Rotate query heads in the native transition')
    p.add_argument('--target40-project',action='store_true',help='Extend TP8 transition through Q/KV norm, KV RoPE, MX8 and WQ_B')
    p.add_argument('--target40-gates',action='store_true',help='Finish HC gates and 4-way softmax in the projection kernel')
    p.add_argument('--target40-hcrms',action='store_true',help='Reduce HC mean square alongside Cube projection')
    p.add_argument('--target40-sink',action='store_true',help='Balance both HC matrices inside their mixed kernels')
    p.add_argument('--target40-mix2',action='store_true',help='Fuse both HC mixes into output and TP8 kernels')
    p.add_argument('--target40-mix',action='store_true',help='Compute HC mixing on Cube inside the output projection kernel')
    p.add_argument('--target40-inverse',action='store_true',help='Include attention inverse RoPE and input MX8 in full shared launch')
    p.add_argument('--target40-shared',action='store_true',help='Include full shared expert through W2 in grouped output kernel')
    p.add_argument('--target40-swiglu',action='store_true',help='Include shared activation and MX8 in grouped output kernel')
    p.add_argument('--target40-group',action='store_true',help='Include all eight WO_A groups and MX8 in the folded kernel')
    p.add_argument('--target40-fold',action='store_true',help='Same launch for WO_B, HC, RMS, MX8 and shared W1/W3')
    p.add_argument('--target40-up',action='store_true',help='Combine shared W1 and W3 with MX8')
    p.add_argument('--target40-w2',action='store_true',help='Run shared expert down projection inside TP8 boundary')
    p.add_argument('--target40-wo',action='store_true',help='A3 mixed WO_B + HC residual for six rows')
    p.add_argument('--target40-boundary',action='store_true',help='Fuse routed TP8 output and next HC residual in the leader')
    p.add_argument('--target40-whole',action='store_true',help='One graph replay for all 40 Target layers (peer MoE)')
    p.add_argument('--target40-peer',action='store_true',help='Read resident FP4 experts inside each Target graph')
    p.add_argument('--target40-projections',action='store_true',help='Include QKV and output projections in resident graphs')
    p.add_argument('--resident-target40',action='store_true',help='Resident segmented six-row Target graphs')
    p.add_argument('--kernel-tp8-input',action='store_true',help='Read rank zero inputs in the TP8 kernel')
    p.add_argument('--kernel-tp8',action='store_true',help='Fuse TP8 gate and down with device barriers')
    p.add_argument('--peer-tp8',action='store_true',help='Cube peer reads of gate slices and direct FP32 stores')
    p.add_argument('--query-tp8',action='store_true',help='Shard Target WQ_B by eight heads per rank')
    p.add_argument('--pure-tp8',action='store_true',help='Experimental local K288 W2 and FP32 rank-order reduction')
    p.add_argument('--symmetric-tp8',action='store_true',help='Symmetric expert storage with ordered full-K peer reads')
    p.add_argument('--verifier-peer',action='store_true',help='Publish six final pairs per rank directly to leader')
    p.add_argument('--verifier-mx',action='store_true',help='Six-row A5 MX shortlist and FP32 rescore on eight ranks')
    p.add_argument('--vocab-tp8',action='store_true',help='Shard target vocabulary and reduce four candidates per rank and row')
    p.add_argument('--target-tp8',action='store_true',help='Eight-way routed expert TP with full down reduction length')
    p.add_argument('--target-moe6',action='store_true')
    p.add_argument('--target-dual6',action='store_true',help='Experimental dual BF16 HC projection, known greedy mismatch')
    p.add_argument('--target-hc6',action='store_true')
    p.add_argument('--model',default='/model')
    prompt=p.add_mutually_exclusive_group()
    prompt.add_argument('--prompt',default='1+1=')
    prompt.add_argument('--prompt-ids',help='JSON token list including BOS, without re-tokenization')
    p.add_argument('--ignore-eos',action='store_true',help='fixed length benchmark')
    p.add_argument('--tokens',type=int,default=2)
    p.add_argument('--dspark',action='store_true')
    p.add_argument('--cache-gib',type=int,default=4,help='NPU dense weight cache budget')
    p.add_argument('--packed-threads',type=int,default=0,
                   help='Arm BF16 packed expert GEMV threads, 0 for original NPU path')
    p.add_argument('--hc-graph',action='store_true')
    p.add_argument('--embed-tp8',action='store_true',help='Read Draft and Target embeddings from eight vocabulary owners')
    p.add_argument('--verifier-input',action='store_true',help='Fuse HC collapse and BF16-rounded RMSNorm into the leader verifier')
    p.add_argument('--verifier-finish',action='store_true',help='Fuse acceptance, KV restore and MX8 seed into rank zero verifier')
    p.add_argument('--device-cursor',action='store_true',help='Reuse device positions for K5 journal, Target and restore. Use --profile for draft traces.')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--engram-chain',action='store_true',help='fuse Engram peer lookup and MX rounding into K5 epilogue')
    p.add_argument('--engram-tp8',action='store_true',help='store Engram row shards on NPUs 8-15 for TP8 decode')
    p.add_argument('--resident16',action='store_true')
    p.add_argument('--decode-graph',action='store_true')
    p.add_argument('--fused-attention',action='store_true',help='experimental AIV Q/KV norms, KV rotation, MX8 and output HC')
    p.add_argument('--indexed-attention',action='store_true',help='also fuse indexed attention, sink and inverse rotation')
    p.add_argument('--split-k',action='store_true',help='experimental 4-way attention projections with FP32 partials')
    p.add_argument('--hybrid-moe',action='store_true',help='experimental direct MoE only for layers 20..39')
    p.add_argument('--fp4-moe',action='store_true',help='packed FP4 mixed AIC/AIV target, 8 or 16 visible devices')
    p.add_argument("--shared16",action="store_true",help="FP4 only: one layer on each of 0-7, four on each of 8-15, primary device 8")
    p.add_argument('--direct-moe',action='store_true',help='experimental direct AIV projection, implies fused MoE, ordered FP32 accumulation')
    p.add_argument('--fused-moe',action='store_true',help='A3 gated MX8 and expert reduction + HC kernels')
    p.add_argument('--expert-graph',action='store_true',help='device-side top-6 dispatch in greedy decode')
    p.add_argument('--fused-hc',action='store_true',help='single-kernel A3 HC Sinkhorn normalization after softmax')
    p.add_argument('--approx-sinkhorn',action='store_true',help='faster approximate HC, can change tokens')
    p.add_argument('--serial-verify',action='store_true',help='diagnostic single-row greedy verification')
    p.add_argument('--draft-width',type=int,choices=(5,7),default=5,help='7 uses eight-row verification unless --serial-verify is set')
    p.add_argument('--draft-cache',action='store_true',help='reuse three DSpark KV banks across verified blocks')
    p.add_argument('--fast-draft',action='store_true')
    draft_group=p.add_mutually_exclusive_group()
    draft_group.add_argument('--fused-draft-attention',action='store_true',
                             help='experimental, may change proposals. Uses tail only above 64 KV rows')
    draft_group.add_argument('--fused-draft-tail',action='store_true',help='inverse RoPE and MX8 only')
    p.add_argument('--draft-chain',action='store_true',help='Capture all three K=5 draft layers with local FP4 routing')
    p.add_argument('--head-chain5',action='store_true',help='Include MX8-rounded vocabulary projection in --chain5')
    p.add_argument('--chain5',action='store_true',help='A3 Cube FP32 Markov chain and target input')
    p.add_argument('--fused-markov-input',action='store_true',help='includes journal and embedding')
    p.add_argument('--fused-journal-embed',action='store_true')
    p.add_argument('--fused-vocab-seed',action='store_true',help='includes verify and seed MX8')
    p.add_argument('--fused-verify-seed',action='store_true')
    p.add_argument('--fused-verify',action='store_true')
    args=p.parse_args()
    if args.query_tp8 and not (args.target40_cursor and args.target40_whole and args.kernel_tp8_input
                               and (args.target_tp8 or args.symmetric_tp8)):
        p.error('--query-tp8 requires the persistent TP8 Target40 cursor path')
    if os.getenv("SHARED_K288")=="1":
        if not args.pure_tp8 or any(os.getenv(k)!="1" for k in ("SHARED_GATE_TP8","SHARED_W2_TP8")) or os.getenv("FUSION_VARIANTS")=="1":
            p.error("SHARED_K288 requires Pure TP8, shared gate and W2 sharding, and fixed descriptors")
    if os.getenv("DEVICE_STEP")=="1" and not all(os.getenv(k)=="1" for k in
        ("DIRECT_CURSOR","SEED_APPEND6","VERIFY_SEED_ALL6","DRAFT_QUERY_TP8","DRAFT_LIVE5","REUSE_STEP")):
        p.error("DEVICE_STEP requires direct cursor, live TP Draft and reusable append verifier")
    if os.getenv("DIRECT_LEADER")=="1" and not (args.target40_cursor and args.target40_whole and os.getenv("ENGRAM_WKV6")=="1"):
        p.error("DIRECT_LEADER requires Target40 cursor, whole loop and ENGRAM_WKV6")
    if args.pure_tp8:
        if not (args.target40_whole and args.kernel_tp8_input and args.symmetric_tp8):
            p.error('--pure-tp8 requires --target40-whole --kernel-tp8-input --symmetric-tp8')
    args.target_hc6 |= args.target_dual6
    native8=args.draft_width==7 and args.target40_whole
    if native8 and (not all((args.target_hc6,args.target_tp8,args.kernel_tp8_input,
                             args.target40_cursor,args.query_tp8,args.resident_target40))
                    or any((args.target_dual6,args.target_moe6,args.symmetric_tp8,args.engram_tp8))
                    or any(os.getenv(k)!="1" for k in ("DIRECT_LEADER","ENGRAM_WKV6","K7_BOUNDARY_GRAPH"))):
        p.error("K7 whole Target requires native TP8 cursor, HC6, direct leader and Engram WKV6")
    if (args.target_hc6 or args.target_moe6) and not (args.dspark and (args.draft_width==5 or native8) and not args.serial_verify):
        p.error('six-row target fusion requires parallel DSpark K=5')
    if args.target_moe6 and not (args.fp4_moe and args.resident16):
        p.error('--target-moe6 requires --fp4-moe --resident16')
    if args.target40_whole and args.kernel_tp8_input and (args.target_tp8 or args.symmetric_tp8):
        # The chain supplies the six-row routed backend itself.
        args.target_moe6=False
    if sum((args.target_moe6,args.target_tp8,args.symmetric_tp8))>1:
        p.error('choose one routed expert backend')
    if args.draft_chain and args.draft_width==7:
        if not (args.dspark and args.fast_draft and args.draft_cache and args.fp4_moe and
                args.resident16 and args.expert_graph and not args.shared16):
            p.error("K7 draft chain needs cached fast DSpark, FP4 resident experts and graph")
    elif args.draft_chain and not (args.head_chain5 and args.fast_draft and args.draft_cache and
                                 args.fused_draft_tail and args.fp4_moe and args.resident16 and
                                 not args.serial_verify and not args.fused_draft_attention):
        p.error('--draft-chain needs parallel --head-chain5 --fast-draft --draft-cache --fused-draft-tail --fp4-moe --resident16 without --fused-draft-attention')
    args.chain5 |= args.head_chain5
    if args.chain5 and args.draft_width!=5:
        p.error("--chain5 requires K=5")
    args.fused_journal_embed |= args.fused_markov_input or args.chain5
    args.fused_verify_seed |= args.fused_vocab_seed
    args.fused_verify |= args.fused_verify_seed
    if (args.fused_journal_embed or args.fused_verify) and not args.dspark:
        p.error('journal fusion requires --dspark')
    if (args.fused_draft_attention or args.fused_draft_tail) and not args.dspark:
        p.error('draft fusion requires --dspark')
    if (args.fused_attention or args.indexed_attention or args.split_k) and not args.decode_graph:
        p.error('native attention requires --decode-graph')
    if args.fp4_moe:
        if args.direct_moe or args.hybrid_moe:
            p.error('--fp4-moe is incompatible with expanded weight paths')
        args.fused_moe=True
    if args.direct_moe and args.hybrid_moe:
        p.error('choose either --direct-moe or --hybrid-moe')
    if args.direct_moe or args.hybrid_moe:
        args.fused_moe=True
    if args.fused_moe and not args.expert_graph:
        p.error("--fused-moe requires --expert-graph")
    if args.fused_hc and (not args.expert_graph or args.approx_sinkhorn):
        p.error('--fused-hc requires --expert-graph and excludes --approx-sinkhorn')
    if args.approx_sinkhorn and not args.expert_graph:
        p.error('--approx-sinkhorn requires --expert-graph')
    if args.fast_draft and not (args.resident16 and args.dspark):
        p.error('--fast-draft requires --resident16 --dspark')
    if args.draft_width==7 and (not args.dspark or args.fused_verify or args.fused_journal_embed
                                or args.fused_draft_attention or args.fused_draft_tail
                                or args.vocab_tp8 or os.getenv("STEP_GRAPH")=="1"):
        p.error('width 7 requires --dspark without K5 draft fusion, K5 verification, vocab TP8 or step graph')
    if args.serial_verify and (not args.dspark or args.fused_verify or args.fused_journal_embed):
        p.error('--serial-verify requires --dspark without six-row verification or input fusion')
    if args.draft_cache and not args.dspark:
        p.error('--draft-cache requires --dspark')
    if args.embed_tp8 and not (args.engram_chain and args.verifier_input and args.draft_chain):
        p.error('--embed-tp8 requires --engram-chain --verifier-input --draft-chain')
    if args.verifier_input and not args.verifier_finish:
        p.error('--verifier-input requires --verifier-finish')
    if args.verifier_finish and not (args.verifier_peer and args.target40_whole and args.fused_vocab_seed):
        p.error('--verifier-finish requires peer verifier, whole Target40 and fused vocab seed')
    if args.device_cursor and not (args.target40_cursor and args.fused_vocab_seed and args.draft_chain and args.target40_whole):
        p.error('--device-cursor requires K5 Draft chain, fused vocab seed and whole Target40 cursor')
    if args.verifier_peer and not (args.verifier_mx and args.kernel_tp8_input and (args.target_tp8 or args.symmetric_tp8)):
        p.error('--verifier-peer needs --verifier-mx --kernel-tp8-input')
    if args.verifier_mx and not (args.vocab_tp8 and args.head_chain5 and args.fused_vocab_seed):
        p.error('--verifier-mx needs --vocab-tp8 --head-chain5 --fused-vocab-seed')
    if args.engram_chain and not (args.engram_tp8 and args.fused_vocab_seed and args.head_chain5):
        p.error('--engram-chain requires --engram-tp8 --fused-vocab-seed --head-chain5')
    mapped=os.getenv("ENGRAM_MAPPED")=="1"
    if mapped and not args.engram_tp8:
        p.error("ENGRAM_MAPPED requires Engram TP8")
    devices=16 if args.engram_tp8 and not mapped else 8
    if args.engram_tp8 and not (args.target40_whole and args.kernel_tp8_input and
                                (args.target_tp8 or args.symmetric_tp8) and args.draft_chain and
                                args.target_hc6 and not args.shared16 and torch.npu.device_count()==devices):
        p.error('--engram-tp8 needs 16 devices (8 with ENGRAM_MAPPED), TP8 whole Target, kernel input and K5 Draft chain')
    if args.fp4_moe and args.dspark and (torch.npu.device_count()!=devices or args.fused_hc or args.approx_sinkhorn):
        p.error('FP4 DSpark requires 8 devices and reference HC')
    if args.expert_graph and not (args.resident16 and (args.decode_graph or (args.dspark and args.fp4_moe))):
        p.error('--expert-graph requires --resident16 --decode-graph')
    if args.decode_graph and (args.dspark or not (args.resident16 or args.packed_threads) or args.cache_gib<24):
        p.error('decode graph needs greedy (--resident16 or --packed-threads N) --cache-gib 24 or higher')
    if args.resident16 and args.packed_threads:
        p.error('select either resident or Arm packed experts')
    if not 0<=args.packed_threads<=64:
        p.error('packed threads must be 0..64')
    if args.packed_threads and 'bf16' not in Path('/proc/cpuinfo').read_text().split():
        p.error('packed projections require the AArch64 BF16 extension')
    torch.set_num_threads(8)
    if args.shared16 and (not args.fp4_moe or torch.npu.device_count()!=16):
        p.error("--shared16 requires --fp4-moe and sixteen visible devices")
    torch.npu.set_device(8 if args.shared16 else 0)
    model=Stream(args.model,args.cache_gib)
    if args.fused_attention or args.indexed_attention or args.split_k:
        from .a3_attention import configure
        configure(model,args.indexed_attention,args.split_k)
    model.draft_width=args.draft_width
    if args.draft_width==7:
        model.inputs=model.inputs.new_empty(3,1,8,model.cfg.dim)
        model.verify_offsets=torch.arange(8,device=model.rings.device)
    model.draft_cache=args.draft_cache
    model.full_draft_attention=args.fused_draft_attention
    if args.fused_draft_attention or args.fused_draft_tail:
        from .a3_mx import calibrate
        model.draft_lut=calibrate().npu()
    if args.fused_verify_seed:
        from .a3_mx import calibrate
        model.seed_lut=model.draft_lut if hasattr(model,'draft_lut') else calibrate().npu()
    model.verifier_mx=args.verifier_mx
    model.verifier_input=args.verifier_input
    model.verifier_finish=args.verifier_finish
    model.device_cursor=args.device_cursor
    model.trace_draft=args.profile
    model.verifier_peer=args.verifier_peer
    model.vocab_seed=args.fused_vocab_seed
    model.draft_chain=args.draft_chain
    model.chain5=args.chain5
    if args.head_chain5: model.enable_draft_head()
    model.markov_input=args.fused_markov_input
    model.fused_verify=args.fused_verify
    if args.fused_journal_embed:
        model.enable_journal_embed(args.embed_tp8)
    model.threads=args.packed_threads
    model.engram_tp8=args.engram_tp8
    model.engram_chain=args.engram_chain
    model.target_tp8=args.target_tp8 or args.symmetric_tp8
    model.symmetric_tp8=args.symmetric_tp8
    model.pure_tp8=args.pure_tp8
    model.fuse_draft_bridge=os.getenv("DRAFT_MOE_HC")=="1"
    model.draft_wo5=os.getenv("DRAFT_WO5")=="1"
    model.query_tp8=args.query_tp8
    model.chain_storage=(args.target40_whole or (args.draft_width==7 and args.kernel_tp8_input)) and model.target_tp8
    model.kernel_tp8_input=args.kernel_tp8_input
    args.kernel_tp8 |= args.kernel_tp8_input
    model.kernel_tp8=args.kernel_tp8
    model.peer_tp8=args.peer_tp8 or args.kernel_tp8
    if model.peer_tp8 and not model.target_tp8:
        p.error('--peer-tp8 requires --target-tp8 or --symmetric-tp8')
    if model.target_tp8 and not (args.draft_chain and args.expert_graph and torch.npu.device_count()==devices):
        p.error('--target-tp8 needs --draft-chain --expert-graph and eight devices')
    if args.vocab_tp8:
        if not (args.draft_chain and torch.npu.device_count()==devices):
            p.error('--vocab-tp8 requires --draft-chain and eight devices')
        from .a3_tp8 import VocabTP
        model.vocab_tp=VocabTP(model.head,model.draft_head_mx if args.verifier_mx else None)
    model.boundary7=args.draft_width==7 and os.getenv("K7_BOUNDARY_GRAPH")=="1"
    model.use_journal8=model.boundary7 and os.getenv("K7_JOURNAL8")=="1"
    if model.use_journal8:
        model.enable_journal_embed(shard=os.getenv("K7_SHARD8")=="1")
    if model.boundary7 and not (args.resident_target40 and args.draft_chain):
        p.error("K7_BOUNDARY_GRAPH requires --resident-target40 --draft-chain")
    if (model.target_tp8 or args.vocab_tp8) and not model.boundary7:
        model.head=model.head.to("npu:1")
        torch.npu.empty_cache()
    model.prefetch40=args.target40_prefetch
    model.cursor40=args.target40_cursor
    model.loop40=args.target40_loop or model.cursor40
    model.select40=args.target40_select or model.loop40
    model.router40=args.target40_router or model.select40
    model.span40=args.target40_span or model.router40
    model.nativepv=args.target40_nativepv or model.span40
    model.sm40=args.target40_softmax or model.nativepv
    model.logits40=args.target40_logits or model.sm40
    model.qk40=args.target40_qk or model.logits40
    model.bank40=args.target40_bank or model.qk40
    model.ring40=args.target40_ring or model.bank40
    model.rotq40=args.target40_rotq or model.ring40
    model.project40=args.target40_project or model.rotq40
    model.transition40=args.target40_transition or model.project40
    model.next40=args.target40_next or model.transition40
    model.qkv40=args.target40_qkv or model.next40
    if model.qkv40 and not args.target40_whole:
        p.error('--target40-qkv requires --target40-whole')
    model.pv40=args.target40_pv
    model.gates40=args.target40_gates or model.project40
    model.hcrms40=args.target40_hcrms or model.gates40
    model.sink40=args.target40_sink or model.hcrms40
    model.mix240=args.target40_mix2 or model.sink40
    model.mix40=args.target40_mix or model.mix240
    if model.mix40 and model.pv40:
        p.error('target40-mix and target40-pv use separate kernel entries')
    model.inverse40=args.target40_inverse or model.pv40 or model.mix40
    model.shared40=args.target40_shared or model.inverse40
    model.swiglu40=args.target40_swiglu or model.shared40
    model.group40=args.target40_group or model.swiglu40
    model.fold40=args.target40_fold or model.group40
    model.up40=args.target40_up or model.fold40
    model.w240=args.target40_w2 or model.shared40
    model.hcproj40=args.target40_hcproj or model.fold40
    model.wo40=args.target40_wo or model.hcproj40
    model.boundary40=args.target40_boundary or model.prefetch40 or model.wo40 or model.w240 or model.next40 or model.up40
    if model.boundary40 and not (args.target40_whole and model.target_tp8 and args.kernel_tp8_input):
        p.error('--target40-boundary requires --target40-whole, TP8 and --kernel-tp8-input')
    resident8=(args.draft_width==7 and args.resident_target40 and args.fp4_moe and not any((args.target40_whole,args.target40_peer,args.target40_projections,args.target40_attention)))
    if args.target40_whole:
        if model.target_tp8 and not args.kernel_tp8_input:
            p.error('TP8 whole graph requires --kernel-tp8-input for persistent remote ranks')
        if args.target40_attention:
            p.error('whole graph already includes attention')
        args.target40_projections=True
        args.target40_peer=not model.target_tp8
    elif model.target_tp8 and not resident8 and (args.resident_target40 or args.target40_projections or args.target40_peer or args.target40_attention):
        p.error('TP8 Target40 requires --target40-whole')
    if args.resident_target40 or args.target40_projections or args.target40_peer or args.target40_attention:
        if not ((resident8 or (args.target_hc6 and (args.target_moe6 or model.target_tp8))) and not args.target_dual6 and args.draft_chain and args.cache_gib>=24):
            p.error('--resident-target40 requires --target-hc6 --target-moe6 --draft-chain --cache-gib 24 without dual6')
        if not args.expert_graph:
            p.error('Target40 requires --expert-graph')
    model.target_moe6=args.target_moe6
    model.target_moe8=args.fp4_moe and args.draft_width==7 and not args.serial_verify
    model.target_dual6=args.target_dual6
    model.target_hc6=args.target_hc6 or resident8
    model.graph_enabled=args.hc_graph
    if args.prompt_ids:
        import json
        ids=json.loads(Path(args.prompt_ids).read_text())
        if not isinstance(ids,list) or not ids or any(type(x)!=int or not 0<=x<model.top['embed.weight'].size(0) for x in ids):
            p.error('--prompt-ids requires a nonempty list of valid token IDs')
    else:
        ids=model.tok.encode('<｜begin▁of▁sentence｜>'+args.prompt).ids
    if not 0<args.tokens<=int(os.getenv('A3_CONTEXT','512'))-len(ids):
        p.error('prompt including BOS plus output must fit A3_CONTEXT')
    if args.resident16:
        from .a3_resident import Resident
        model.resident=Resident(model,args.dspark,args.fp4_moe,args.shared16)
        if args.expert_graph:
            from .a3_moe import ExpertGraphs
            model.resident.experts=ExpertGraphs(model.resident,args.approx_sinkhorn,args.fused_moe,args.direct_moe,args.fused_hc)
            if args.hybrid_moe:
                model.resident.experts.enable_direct_tail(model.resident)
        if args.fast_draft:
            model.resident.enable_mx()
    try:
        if args.resident_target40 or args.target40_projections or args.target40_peer or args.target40_attention:
            from .a3_target40 import Target40
            model.plan40=Target40(model,args.target40_projections,args.target40_peer,args.target40_attention,args.target40_whole)
        (run or generate)(model,args,ids)
        if args.kernel_tp8: model.resident.tp.assert_healthy()
    finally:
        if hasattr(model,'plan40'):
            model.plan40.close()
        if model.resident:
            model.resident.close()


def prefill_chunks(model,ids,chunk):
    """Stream prefix KV and hashes. Draft only consumes the final window."""
    win=model.cfg.window_size
    if chunk<2*win or chunk%win:
        raise ValueError("A3_PREFILL_CHUNK must be a multiple of 128 and at least 256")
    pos=0
    while pos<len(ids):
        count=min(chunk,len(ids)-pos)
        # Keep a complete seed window in the final chunk. Six or eight rows at
        # nonzero positions are reserved for speculative verification.
        if 0<len(ids)-pos-count<win:
            count-=win
        result=model.forward(torch.tensor([ids[pos:pos+count]]),pos)
        pos+=count
    return result[0,-1].item()

def generate(model,args,ids,*,seed=None,metrics=None):
    prompt_ids=ids
    decoder=None
    if not hasattr(model,"reuse_step"):
        model.reuse_step=os.getenv("REUSE_STEP")=="1"
    pos=0
    generated=[]
    model.start=time.monotonic()
    if args.dspark:
        if not hasattr(model,"markov"):
            model.markov=Markov5(args.model)
        model.draft_banks=[]
    limit=len(ids)+args.tokens-1
    hidden=None
    commits=[]
    arrivals=[]
    if seed is not None:
        pos=len(ids)
        anchor,hidden=seed
        generated=[anchor]
        ids=[anchor]
        first=time.monotonic()
    serial=getattr(args,"serial_verify",False)
    width=getattr(model,"draft_width",5)
    if os.getenv("STEP_ASYNC")=="1" and os.getenv("STEP_GRAPH")!="1":
        raise ValueError("STEP_ASYNC requires STEP_GRAPH")
    replay=args.dspark and not serial and os.getenv("STEP_GRAPH")=="1"
    if replay:
        from .a3_step import Step
        assert width==5 and all(os.getenv(k)=="1" for k in
            ("DIRECT_LEADER","DEVICE_STEP","DIRECT_TARGET_INPUT","REUSE_STEP"))
        if getattr(getattr(model,"replay_step",None),"limit",None)!=limit:
            model.replay_step=None
    eos=-1 if getattr(args,'ignore_eos',False) else model.tok.token_to_id('<｜end▁of▁sentence｜>')
    while len(generated)<args.tokens:
        if args.dspark and pos and pos+width+1<=model.cfg.max_seq_len:
            start=None
            if replay and commits and model.replay_step is not None:
                emitted=model.verify(None,pos,limit)
            else:
                if width==5 and not serial and hasattr(model,'embed_npu'):
                    start=model.draft_start(generated[-1],pos,model.shared[("rope",False)])
                if width==7 and not serial and commits and model.use_journal8 and os.getenv("K7_COMMIT8")=="1":
                    start=(*model.next_draft8,model.shared[("rope",False)][pos:pos+7],model.next_anchor8)
                block=model.draft(generated[-1],pos,hidden,start)
                if width==7 and getattr(model,"proposal",None):
                    block=model.proposal(prompt_ids,generated,block)
                if width==7 and len(commits)<8 and os.getenv("K7_TRACE")=="1":
                    import hashlib
                    def digest(t):
                        return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
                    print("K7 trace",pos,block.tolist(),digest(hidden),digest(model.draft_banks[0]),flush=True)
                if serial:
                    emitted=model.verify_serial(block,pos,limit)
                elif width==7:
                    emitted=model.verify_eight(block,pos,limit)
                else:
                    emitted=model.verify(block,pos,limit,start)
                # First step imports the prefill seed. The second binds the steady-state buffers.
                if replay and commits:
                    model.replay_step=Step(model,limit)
            consumed=len(emitted)
            commits.append(consumed)
            arrivals.append(time.monotonic())
        else:
            step=decoder.run if decoder else model.forward
            chunk=int(os.getenv("A3_PREFILL_CHUNK","512"))
            if not pos and chunk and len(ids)>chunk:
                emitted=[prefill_chunks(model,ids,chunk)]
            else:
                emitted=[step(torch.tensor([ids]),pos)[0,-1].item()]
            consumed=len(ids)
        pos+=consumed
        if args.dspark:
            taps=model.taps[:,:consumed]
            if hasattr(model,'seed_lut') and (hidden is None or pos-consumed+6>model.cfg.max_seq_len):
                taps=model.quant(taps)
            runner=getattr(model,"draft_runner",None)
            if runner and runner.seed_append and runner.pending_seed==(pos-consumed,consumed) and model.draft_banks:
                # Only shape metadata is needed when the verifier has already appended KV.
                hidden=taps
            else:
                hidden=(taps if hidden is None or getattr(model,"draft_cache",False) else torch.cat([hidden,taps],1))[:,-model.cfg.window_size:].clone()
        ids=[emitted[-1]]
        generated.extend(emitted)
        if eos in generated:
            generated=generated[:generated.index(eos)+1]
        if os.getenv("QUIET_DECODE")!="1":
            print('output',generated,repr(model.tok.decode(generated,skip_special_tokens=False)),time.monotonic()-model.start,flush=True)
        if args.profile: print('stats',dict(stats),flush=True)
        stats.clear()
        if len(generated)==1:
            if args.decode_graph and args.tokens>1 and eos not in generated:
                from .a3_decode import Decode
                t=time.monotonic()
                decoder=Decode(model)
                torch.npu.synchronize()
                print('graph setup seconds',time.monotonic()-t)
            first=time.monotonic()
        if eos in generated:
            break
    if replay and model.replay_step is not None:
        model.replay_step.drain()
    if len(generated)>1:
        ms=(time.monotonic()-first)*1000/(len(generated)-1)
        if metrics is not None:
            metrics.update(ms=ms,commits=commits,gaps=[1000*(b-a) for a,b in zip([first]+arrivals,arrivals)])
        print('decode ms/token',round(ms,3))
    if os.getenv("QUIET_DECODE")=="1":
        print("ids",generated,flush=True)
    if commits:
        print(f'DSpark K={width} steps',len(commits),'accepted',sum(commits)-len(commits),
              'tau',sum(commits)/len(commits),'commits',commits)
    print('peak allocated GiB',round(torch.npu.max_memory_allocated()/2**30,2))
    if model.resident:
        print('peaks GiB by device',[round(torch.npu.max_memory_allocated(i)/2**30,2) for i in range(torch.npu.device_count())])
    return generated

if __name__=='__main__':
    main()
