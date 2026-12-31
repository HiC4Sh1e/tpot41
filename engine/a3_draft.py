"""One NPU graph replay for the three DSpark layers, with native FP4 MoE."""
import os
import torch
import torch.nn.functional as F
from .backbone import HC,_rmsnorm,_rotate,_attend
from .a3_attention import draft_tail
from .a3_fp4 import draft15
from .a3_target import pack_hc
from .backbone import _collapse


class DraftChain:
    def __init__(self,m):
        self.m=m
        self.width=m.draft_width
        self.native_qkv=os.getenv("DRAFT_QKV5")=="1"
        c=m.cfg
        assert (c.n_mtp_layers,c.dspark_n_activated_experts,c.dspark_n_routed_experts)==(3,3,128)
        self.stages=[m.dense(('mtp',j)) for j in range(3)]
        self.qkv=[torch.cat((w['attn.wq_a.weight'],w['attn.wkv.weight'])) for w in self.stages]
        self.seed_append=os.getenv("SEED_APPEND6")=="1"
        self.verify_seed_all=self.seed_append or os.getenv("VERIFY_SEED_ALL6")=="1"
        self.native_seed_all=self.verify_seed_all or os.getenv("SEED_ALL6")=="1"
        self.pending_seed=None
        self.native_seed_norm=self.native_seed_all or os.getenv("SEED_NORM6")=="1"
        self.native_seed_kv=self.native_seed_norm or os.getenv("SEED_KV6")=="1"
        self.native_live=os.getenv("DRAFT_LIVE5")=="1"
        self.native_chain=self.native_live or os.getenv("DRAFT_CHAIN5")=="1"
        self.native_layer=self.native_chain or os.getenv("DRAFT_LAYER5")=="1"
        self.native_route=self.native_layer or os.getenv("DRAFT_ROUTE5")=="1"
        if self.width==7 and (self.native_route or self.native_qkv or self.native_seed_norm):
            raise ValueError("K5-only native flags conflict with Draft7")
        self.seed_rows=6
        if self.width==7 and os.getenv("K7_SEED8")=="1":
            self.seed_rows=8
            self.native_seed_all=True
            self.seed_lut8=m.resident.luts[self.qkv[0].device]
        self.pick7=self.width==7 and os.getenv("K7_PICK7")=="1"
        self.layer7=self.pick7 and os.getenv("K7_LAYER7")=="1"
        if self.layer7:
            self.router7=[w['ffn.gate.weight'].float().contiguous() for w in self.stages]
        if self.native_route or self.pick7:
            assert c.route_scale==1.5
            self.route_bias=[w['ffn.gate.bias'].float().contiguous() for w in self.stages]
        self.native_shared=self.native_route or os.getenv("DRAFT_SHARED5")=="1"
        self.native_span=self.native_shared or os.getenv("DRAFT_SPAN5")=="1"
        self.native_out=self.native_span or os.getenv("DRAFT_OUT5")=="1"
        self.native_pv=self.native_out or os.getenv("DRAFT_PV5")=="1"
        self.full7=self.width==7 and os.getenv("K7_FULL7")=="1"
        self.pv_index=None
        if self.native_pv or self.full7:
            self.pv_index=(torch.arange(4096,dtype=torch.int32).view(8,512).T.contiguous().flatten()*4).to(self.qkv[0].device)
        self.native_score=self.native_pv or os.getenv("DRAFT_SCORE5")=="1"
        self.native_bank=self.native_score or os.getenv("DRAFT_BANK5")=="1"
        self.native_project=self.native_bank or os.getenv("DRAFT_PROJECT5")=="1"
        if self.width==7 and (self.native_project or os.getenv("DRAFT_HC5")=="1"):
            raise ValueError("K5-only projection and HC flags conflict with Draft7")
        self.project7=self.width==7 and os.getenv("K7_PROJECT7")=="1"
        self.bank7=self.project7 and os.getenv("K7_BANK7")=="1"
        assert not self.full7 or self.bank7
        self.out7=self.width==7 and os.getenv("K7_OUT7")=="1"
        assert not self.out7 or self.full7
        if self.native_project or self.project7:
            assert c.norm_eps==1.e-20
            self.norm=[torch.cat((w['attn.q_norm.weight'],w['attn.kv_norm.weight'])).float() for w in self.stages]
        self.seed_scale=self.stages[0]["main_norm.weight"].float().contiguous()
        self.seed_wkv=torch.cat([w['attn.wkv.weight'] for w in self.stages])
        self.seed_norm=torch.stack([w['attn.kv_norm.weight'].float() for w in self.stages])
        if self.native_seed_all:
            w=self.stages[0]["main_proj.weight"]
            assert w.shape==(5120,15360) and w.is_contiguous() and w.dtype==torch.bfloat16
            assert self.seed_scale.numel()==5120 and self.seed_wkv.shape==(1536,5120)
            assert self.seed_norm.shape==(3,512) and self.seed_wkv.dtype==w.dtype and c.norm_eps==1.e-20
            r=self.seed_rows
            self.seed_buffers=[w,w.new_empty(r,5120,dtype=torch.float32),self.seed_scale,
                w.new_empty(r,5120),self.seed_wkv,w.new_empty(r,1536,dtype=torch.float32),
                self.seed_norm,w.new_empty(1,r,3,512)]
            self.seed_desc=torch.tensor([t.data_ptr() for t in self.seed_buffers],device=w.device,dtype=torch.int64)
            if self.seed_append:
                # Unconfirmed suffix stays beyond draft_pos. Each verifier overwrites it.
                self.history=w.new_empty(1,c.max_seq_len+6,3,512)
                ptrs=[x.data_ptr() for x in self.seed_buffers[:-1]]
                self.append_desc=torch.tensor([ptrs+[self.history.data_ptr()+p*3072]
                    for p in range(c.max_seq_len)],device=w.device,dtype=torch.int64)
        self.hc=[(HC(c,w,'attn'),HC(c,w,'ffn')) for w in self.stages]
        self.native_hc=self.native_span or os.getenv("DRAFT_HC5")=="1"
        self.hc7=self.width==7 and os.getenv("K7_HC7")=="1"
        self.span7=self.width==7 and os.getenv("K7_SPAN7")=="1"
        self.shared7=self.span7 and os.getenv("K7_SHARED7")=="1"
        assert not self.span7 or (self.hc7 and self.out7)
        if self.native_hc or self.hc7:
            for pair in self.hc:
                for hc in pair:
                    hc.packed=pack_hc(hc.fn,hc.scale,hc.base)
        self.ptr={}
        for j in range(3):
            if m.resident.draft_sharded:
                self.ptr['mtp',j]=m.resident.tp.shards[torch.device("npu:0"),("mtp",j)][0]
                continue
            dev,rows=m.resident.tables['mtp',j]
            assert dev.index==torch.npu.current_device() and len(rows)==128
            self.ptr['mtp',j]=torch.tensor([[t.data_ptr() for pair in row for t in pair]
                                           for row in rows],dtype=torch.long,device=dev)
        self.wo_mix=wo_mix_buffers('npu:0',self.width) if self.span7 or self.native_span or os.getenv('DRAFT_WO_MIX')=='1' else None
        self.graphs={}
        self.chain7=self.layer7 and os.getenv("K7_CHAIN7")=="1"
        if self.chain7:
            assert self.shared7 and not m.resident.draft_sharded
            self.prepare_chain7()
        if self.native_chain:
            self.prepare_native_chain()
        self.stream=torch.npu.Stream()

    def routed(self,i,x,ids,p,y,bridge=None):
        assert not self.m.resident.draft_sharded
        e=self.m.resident.experts
        dev=x.device
        return draft15(self.m.spec,ids,self.ptr[i],x,e.lookup[dev],p,e.luts[dev],e.act[dev],y,bridge)

    def routed7(self,j,shared,bridge=None):
        inp,logits,sy,_=shared
        m=self.m
        e=m.resident.experts
        dev=inp.device
        assert logits.shape==(7,128) and logits.dtype==sy.dtype==torch.float32
        assert not m.resident.draft_sharded and inp.shape==sy.shape==(7,5120)
        scratch=logits.new_empty(968)
        scratch[:896].copy_(logits.flatten())
        lut=e.luts[dev]
        out=sy.bfloat16()
        args=[scratch,self.route_bias[j],self.ptr['mtp',j],inp,logits.new_empty(21,5120),
              inp.new_empty(21,64,5120),e.lookup[dev],lut,e.act[dev],inp.new_empty(21,2304),out]
        m.spec.bind("route_fp4_7",args+(list(bridge) if bridge else [out]*5),lut.numel(),int(bridge is not None))()
        if getattr(self,"check_projection",False):
            score=F.softplus(logits).sqrt()
            ids=(score+self.route_bias[j]).topk(3).indices
            p=score.gather(1,ids)
            p=p*m.cfg.route_scale/(p.sum(-1,keepdim=True)+1e-20)
            ff=self.routed(('mtp',j),inp,ids,p,sy)
            pairs=[(scratch[896:938].view(torch.int64).view(7,3),ids),(scratch[944:965].view(7,3),p)]
            if bridge:
                mixed,post,pre,h,r=bridge
                hh,rr=torch.empty_like(h),torch.empty_like(r)
                m.spec.bind('draft_bridge7',[mixed,ff,post,pre,hh,rr])()
                pairs.extend([(h,hh),(r,rr)])
            else:
                pairs.append((out,ff))
            diff=[int((a.cpu()!=b.cpu()).sum()) for a,b in pairs]
            print("Draft7 routed differences",j,diff,flush=True)
            if any(diff):
                raise AssertionError("Draft7 routed FP4 mismatch")
        return bridge[-2:] if bridge else out.view(1,7,5120)

    def balance(self,scores,iterations,eps):
        assert scores.shape==(1,self.width,4,4) and scores.dtype==torch.float32
        assert iterations==20 and eps==1e-6
        inputs=scores.softmax(-1)+eps
        out=torch.empty_like(inputs)
        self.m.spec.bind(f'balance{self.width}',[inputs,out])()
        return out

    def bridge(self,h,ff,post,comb,pre):
        # Preserve Cube accumulation order: four AIV products rounded
        # separately can flip a BF16 bin at the layer boundary.
        mixed=comb.transpose(-1,-2)@h.float()
        dst,raw=torch.empty_like(h),torch.empty_like(ff)
        self.m.spec.bind('draft_bridge7' if self.width==7 else 'draft_bridge',[mixed,ff,post,pre,dst,raw])()
        return dst,raw

    def prepare(self,hc,h,pre,raw):
        if self.hc7:
            result=draft_hc5(self.m.spec,hc,h,raw if raw is not None else _collapse(h,pre))
            if getattr(self,"check_projection",False):
                ref=hc.prepare_ref(h,pre)
                counts=[int((a.cpu()!=b.cpu()).sum()) for a,b in zip(result,ref)]
                print("Draft7 HC differences",counts,flush=True)
                if any(counts):
                    raise AssertionError("Draft7 HC differs from serial")
            return result
        if self.width==7:
            # Preserve the serial Sinkhorn reduction order at MX8 bin boundaries.
            return hc.prepare_ref(h,pre)
        if not self.native_hc:
            return hc.prepare_ref(h,pre,balance=self.balance,collapsed=raw)
        return draft_hc5(self.m.spec,hc,h,raw if raw is not None else _collapse(h,pre))

    def prepare_native_chain(self):
        # Only pointers to persistent storage enter this table. The kernel
        # receives live history, angles and the first HC state separately.
        m=self.m
        dev=self.qkv[0].device
        history=self.qkv[0].new_empty(1,128,3,512)
        angles=self.norm[0].new_empty(5,2,32)
        self.chain_buffers=[]
        for j,w in enumerate(self.stages):
            a,f=self.hc[j]
            h=history.new_empty(1,5,4,5120)
            src=history.new_empty(1,5,5120)
            draft_project5(m.spec,m.draft_lut,torch.empty_like(src),self.qkv[j],self.norm[j],
                angles,w['attn.wq_b.weight'],history=history,stage=j,sink=w['attn.attn_sink'],
                index=self.pv_index,span=(w,h,src,a,f,self.wo_mix),act=m.resident.experts.act[dev],
                rb=self.route_bias[j],experts=(self.ptr['mtp',j],m.resident.experts.lookup[dev]),
                collect=self.chain_buffers)
        assert all(len(row)==60 and all(x.device==dev and x.is_contiguous() for x in row)
                   for row in self.chain_buffers)
        self.chain_desc=torch.tensor([[x.data_ptr() for x in row] for row in self.chain_buffers],
                                     device=dev,dtype=torch.long)

        self.peer_q=os.getenv("DRAFT_QUERY_TP8")=="1"
        self.peer_wo=os.getenv("DRAFT_OUTPUT_TP8")=="1"
        self.peer_ff=os.getenv("DRAFT_SHARED_TP8")=="1"
        self.peer_routes=os.getenv("DRAFT_ROUTED_TP8")=="1"
        assert not self.peer_routes or self.peer_ff
        assert not self.peer_ff or self.peer_wo
        assert not self.peer_wo or self.peer_q
        if self.peer_q:
            assert self.native_live
            tp=m.resident.tp
            tp.enable_peers()
            self.peer_boxes=[torch.zeros(144,dtype=torch.int32,device=d) for d in tp.devices]
            self.peer_links=[]
            self.peer_weights=[]
            for d in tp.devices:
                with torch.npu.device(d):
                    r=d.index
                    links=[int(self.peer_wo)]+[0]*8+[t.data_ptr() for t in self.peer_boxes]
                    for row in self.chain_buffers:
                        q= row[9].view(8,4096,1280)[r].to(d)
                        wa=row[21].view(8,1024,4096)[r].to(d) if self.peer_wo else q
                        wb=row[24].view(8,640,8192)[r].to(d) if self.peer_wo else q
                        self.peer_weights.extend((q,wa,wb))
                        links.extend(t.data_ptr() for t in (row[7],q,row[10],row[20],wa,row[22],row[23],wb,row[25]))
                    assert len(links)==44
                    if self.peer_ff:
                        links[1]=1
                        for row in self.chain_buffers:
                            gate,up=(row[i].view(8,288,5120)[r].to(d) for i in (44,45))
                            down=row[51].view(8,640,2304)[r].to(d)
                            self.peer_weights.extend((gate,up,down))
                            links.extend(t.data_ptr() for t in (row[2],gate,up,row[48],row[50],down,row[52]))
                    if self.peer_routes:
                        assert len(links)==65
                        links[2]=1
                        links[3]=int(os.getenv("DRAFT_FP4_PIPE")=="1")
                        tmp=torch.empty_like(self.chain_buffers[0][56],device=d)
                        local=torch.empty((15,576),device=d,dtype=torch.float32)
                        self.peer_weights.extend((tmp,local))
                        for stage,row in enumerate(self.chain_buffers):
                            if m.resident.draft_sharded:
                                table=tp.shards[d,("mtp",stage)][0]
                                links.extend(t.data_ptr() for t in (row[47],table,row[2],row[55],tmp,
                                    row[57],m.draft_lut,row[49],row[58],row[59],row[52],local))
                                continue
                            src,experts=m.resident.tables["mtp",stage]
                            parts=[]
                            with torch.npu.device(src):
                                for i in range(2):
                                    for j in range(2):
                                        if i:
                                            part=torch.stack([e[i][j][r*640:r*640+640] for e in experts])
                                        else:
                                            part=torch.stack([e[i][j].view(2,8,288,-1)[:,r] for e in experts])
                                        parts.append(part.to(d))
                            table=torch.tensor([[t[k].data_ptr() for t in parts] for k in range(128)],
                                               device=d,dtype=torch.long)
                            self.peer_weights.extend((*parts,table))
                            links.extend(t.data_ptr() for t in (row[47],table,row[2],row[55],tmp,
                                row[57],m.draft_lut,row[49],row[58],row[59],row[52],local))
                    self.peer_links.append(torch.tensor(links,device=d,dtype=torch.long))
            for d in tp.devices:
                torch.npu.synchronize(d)

    def bind_peer(self,args,rows):
        size=self.m.draft_lut.numel()
        # Worker ranks only consume the static peer table. History is leader-only.
        if not hasattr(self,"peer_workers"):
            self.peer_workers=[]
            for rank,loc in enumerate(self.peer_links[1:],1):
                with torch.npu.device(loc.device):
                    worker=self.m.spec.bind("draft_peer5",[loc]*5,size,1,rank)
                    self.peer_workers.append((loc.device,worker))
        loc=self.peer_links[0]
        if os.getenv("DEVICE_STEP")=="1":
            assert self.seed_append and self.native_live
            leader=self.m.spec.bind("draft_device5",args[:-1]+[self.history,loc,self.m.target_cursor],size,1,0)
        else:
            leader=self.m.spec.bind("draft_peer5",args+[loc],size,rows,0)
        calls=self.peer_workers+[(loc.device,leader)]
        if os.getenv("DEVICE_STEP")=="1": self.step_ops=calls
        def launch():
            for dev,call in calls:
                with torch.npu.device(dev):
                    call()
        return launch

    def prepare_chain7(self):
        m=self.m
        dev=self.qkv[0].device
        history=self.qkv[0].new_empty(1,128,3,512)
        angles=self.norm[0].new_empty(7,2,32)
        self.chain_buffers=[]
        for j,w in enumerate(self.stages):
            a,f=self.hc[j]
            h=history.new_empty(1,7,4,5120)
            src=history.new_empty(1,7,5120)
            draft_project5(m.spec,m.resident.luts[dev],torch.empty_like(src),self.qkv[j],self.norm[j],
                angles,w['attn.wq_b.weight'],history=history,stage=j,sink=w['attn.attn_sink'],
                index=self.pv_index,span=(w,h,src,a,f,self.wo_mix),act=m.resident.experts.act[dev],
                experts=(self.router7[j],self.route_bias[j],self.ptr['mtp',j],m.resident.experts.lookup[dev]),
                collect=self.chain_buffers)
        assert all(len(r)==61 and all(t.device==dev and t.is_contiguous() for t in r)
                   for r in self.chain_buffers)
        self.chain_desc=torch.tensor([[t.data_ptr() for t in r] for r in self.chain_buffers],
                                     device=dev,dtype=torch.long)

    def layers(self,h,pre,angles,bank):
        if not self.chain7:
            return self.split_layers(h,pre,angles,bank)
        assert h.shape==(1,7,4,5120) and angles.shape==(7,2,32)
        assert bank.shape==(1,bank.size(1),3,512) and 1<=bank.size(1)<=128
        src=_collapse(h,pre).contiguous()
        row=self.chain_buffers[-1]
        kernel="draft_chain7"
        if os.getenv("K7_BALANCE7")=="1": kernel="draft_balance7"
        if os.getenv("K7_OVERLAP7")=="1": kernel="draft_overlap7"
        self.m.spec.bind(kernel,[self.chain_desc,h.contiguous(),src,angles.contiguous(),
                         bank.contiguous()],row[1].numel(),bank.size(1))()
        outputs=row[29],row[28],row[60],row[27],row[41]
        if hasattr(self,"audit"):
            # Snapshots after the persistent launch, before any scratch reuse.
            for stage in self.chain_buffers:
                self.audit.extend(stage[idx].clone() for idx in (8,29,28,53,60))
        if getattr(self,"check_projection",False):
            ref=self.split_layers(h,pre,angles,bank)
            diff=[int((u.cpu()!=v.cpu()).sum()) for u,v in zip(outputs,ref)]
            print("Draft7 chain differences",diff,flush=True)
            if any(diff):
                raise AssertionError("Draft7 chain mismatch")
        return outputs

    def split_layers(self,h,pre,angles,bank):
        if self.native_chain:
            assert not self.m.resident.draft_sharded or (self.peer_q and self.peer_routes)
            assert h.shape==(1,5,4,5120) and h.dtype==bank.dtype==torch.bfloat16
            assert angles.shape==(5,2,32) and angles.dtype==torch.float32
            assert bank.shape==(1,bank.size(1),3,512) and 1<=bank.size(1)<=128
            # draft_start always selects HC stream zero in the first layer.
            args=[self.chain_desc,h.contiguous()]
            if not self.native_live:
                args.append(_collapse(h,pre).contiguous())
            args.extend((angles.contiguous(),bank.contiguous()))
            if self.peer_q:
                launch=self.bind_peer(args,bank.size(1))
            else:
                launch=self.m.spec.bind('draft_live5' if self.native_live else 'draft_chain5',
                    args,self.m.draft_lut.numel(),bank.size(1))
            launch()
            if self.native_live and hasattr(self,'observe'):
                self.replay_live=launch
            if hasattr(self,'observe'):
                for j,row in enumerate(self.chain_buffers):
                    scratch=row[47]
                    self.observe(('mtp',j),row[0],row[59],
                                 (scratch[640:670].view(torch.int64).view(5,3),scratch[672:687].view(5,3)))
            row=self.chain_buffers[-1]
            return row[29],row[28],row[59],row[27],row[41]
        m=self.m
        c=m.cfg
        raw=None
        for j,w in enumerate(self.stages):
            a,f=self.hc[j]
            shared=None
            if self.span7:
                src=raw if raw is not None else _collapse(h,pre)
                result=draft_project5(m.spec,m.resident.luts[h.device],torch.empty_like(src.contiguous()),
                    self.qkv[j],self.norm[j],angles,w['attn.wq_b.weight'],history=bank,stage=j,
                    sink=w['attn.attn_sink'],index=self.pv_index,span=(w,h,src,a,f,self.wo_mix),
                    act=m.resident.experts.act[h.device] if self.shared7 else None,
                    experts=(self.router7[j],self.route_bias[j],self.ptr['mtp',j],m.resident.experts.lookup[h.device]) if self.layer7 else None)
                if getattr(self,"check_projection",False):
                    xx,pp,po,cc=a.prepare_ref(h,pre)
                    hh,rr=draft_project5(m.spec,m.resident.luts[h.device],xx,self.qkv[j],self.norm[j],
                        angles,w['attn.wq_b.weight'],history=bank,stage=j,sink=w['attn.attn_sink'],
                        index=self.pv_index,wo=(w,h,po,cc,pp))
                    gold=(hh,*f.prepare_ref(hh,pp))
                    counts=[int((u.cpu()!=v.cpu()).sum()) for u,v in zip(result,gold)]
                    print("Draft7 span differences",j,counts,flush=True)
                    if any(counts):
                        raise AssertionError("Draft7 span mismatch")
                    if self.shared7:
                        inp=m.quant(result[1].view(7,5120))
                        gate,up=(F.linear(inp,w[f'ffn.shared_experts.w{i}.weight']).float() for i in (1,3))
                        mid=m.quant((F.silu(gate.clamp_max(10))*up.clamp(-10,10)).bfloat16())
                        sy=F.linear(mid,w['ffn.shared_experts.w2.weight']).float()
                        diff=[int((u.cpu()!=v.cpu()).sum()) for u,v in zip((inp,sy),(result[-1][0],result[-1][2].bfloat16().float()))]
                        print("Draft7 shared differences",j,diff,flush=True)
                        if any(diff):
                            raise AssertionError("Draft7 shared mismatch")
                h,x,pre,post,comb,shared=result
                if self.layer7:
                    inp,route,sy,ff=shared
                    if getattr(self,"check_projection",False):
                        prev=torch.are_deterministic_algorithms_enabled()
                        warn=torch.is_deterministic_algorithms_warn_only_enabled()
                        try:
                            torch.use_deterministic_algorithms(True)
                            # Match the five Cube panels with independent FP32 GEMMs.
                            # Keep the reference GEMM shape: CANN also splits shorter
                            # matrices internally. Zero all but one panel per call.
                            parts=[]
                            flat=x.view(7,5120).float()
                            for offset in range(0,5120,1024):
                                panel=torch.zeros_like(flat)
                                panel[:,offset:offset+1024].copy_(flat[:,offset:offset+1024])
                                parts.append(F.linear(panel,self.router7[j]))
                            expected=parts[0]
                            for part in parts[1:]:
                                expected=expected+part
                        finally:
                            torch.use_deterministic_algorithms(prev,warn_only=warn)
                        ref=self.routed7(j,(inp,expected,sy.bfloat16().float(),None))
                        diff=[int((u.cpu()!=v.cpu()).sum()) for u,v in ((route,expected),(ff,ref))]
                        print("Draft7 layer differences",j,diff,flush=True)
                        if any(diff):
                            if diff[0]:
                                import itertools
                                ref_cpu=route.cpu()
                                terms=[t.cpu() for t in parts]
                                best=min((int((sum(terms[i] for i in order)!=ref_cpu).sum()),order)
                                         for order in itertools.permutations(range(5)))
                                print("Draft7 route max error",float((ref_cpu-expected.cpu()).abs().max()),
                                      "best partial order diagnostic",best,flush=True)
                            raise AssertionError("Draft7 layer mismatch")
                    if j<2:
                        h,raw=self.bridge(h,ff,post,comb,pre)
                    continue
            elif self.native_span:
                src=raw if raw is not None else _collapse(h,pre)
                h,x,pre,post,comb,shared=draft_project5(
                    m.spec,m.draft_lut,torch.empty_like(src.contiguous()),self.qkv[j],self.norm[j],
                    angles,w['attn.wq_b.weight'],history=bank,stage=j,sink=w['attn.attn_sink'],
                    index=self.pv_index,span=(w,h,src,a,f,self.wo_mix),
                    act=m.resident.experts.act[h.device] if self.native_shared else None,
                    rb=self.route_bias[j] if self.native_route else None,
                    experts=(self.ptr['mtp',j],m.resident.experts.lookup[h.device]) if self.native_layer else None)
            else:
                x,pre,post,comb=self.prepare(a,h,pre,raw)
                if self.native_bank:
                    q,kv=draft_project5(m.spec,m.draft_lut,x,self.qkv[j],self.norm[j],angles,w['attn.wq_b.weight'],history=bank,stage=j,
                                        sink=w["attn.attn_sink"] if self.native_score else None,
                                        index=self.pv_index if self.native_pv else None,
                                        wo=(w,h,post,comb,pre) if self.native_out else None)
                elif self.project7:
                    q,kv=draft_project5(m.spec,m.resident.luts[x.device],x,self.qkv[j],self.norm[j],
                                        angles,w['attn.wq_b.weight'],history=bank if self.bank7 else None,stage=j,
                                        sink=w['attn.attn_sink'] if self.full7 else None,
                                        index=self.pv_index if self.full7 else None,
                                        wo=(w,h,post,comb,pre) if self.out7 else None)
                    if getattr(self,"check_projection",False):
                        qr0,kv0=F.linear(m.quant(x),self.qkv[j]).split((c.q_lora_rank,c.head_dim),-1)
                        qr0=_rmsnorm(qr0,w['attn.q_norm.weight'].float(),c.norm_eps)
                        kv0=m.quant(_rotate(_rmsnorm(kv0,w['attn.kv_norm.weight'].float(),c.norm_eps),angles))
                        q0=_rotate(F.linear(m.quant(qr0),w['attn.wq_b.weight']).view(1,self.width,c.n_heads,c.head_dim),angles)
                        if self.bank7:
                            kv0=torch.cat((bank[:,:,j],kv0),1)
                        if self.full7:
                            q0=_attend(q0,kv0[:,None],None,w['attn.attn_sink']).to(x.dtype)
                            if self.out7:
                                o0=m.quant(_rotate(q0,angles,True).view(1,7,c.o_groups,-1))
                                wa=w['attn.wo_a.weight'].view(c.o_groups,c.o_lora_rank,-1)
                                d0=torch.cat([F.linear(o0[:,:,g],wa[g]) for g in range(c.o_groups)],-1)
                                q0,kv0=self.bridge(h,F.linear(m.quant(d0),w['attn.wo_b.weight']),post,comb,pre)
                            else:
                                q=q.to(x.dtype)
                        counts=[int((u.cpu()!=v.cpu()).sum()) for u,v in ((q,q0),(kv,kv0))]
                        print("Draft7 projection differences",j,counts,flush=True)
                        if any(counts):
                            raise AssertionError("Draft7 Q/KV differs from eager reference")
                elif self.native_project:
                    q,kv=draft_project5(m.spec,m.draft_lut,x,self.qkv[j],self.norm[j],angles,w['attn.wq_b.weight'])
                else:
                    proj=draft_qkv5(m.spec,m.draft_lut,x,self.qkv[j]) if self.native_qkv else F.linear(m.quant(x),self.qkv[j])
                    qr,kv=proj.split((c.q_lora_rank,c.head_dim),-1)
                    qr=_rmsnorm(qr,w['attn.q_norm.weight'].float(),c.norm_eps)
                    kv=m.quant(_rotate(_rmsnorm(kv,w['attn.kv_norm.weight'].float(),c.norm_eps),angles))
                    q=_rotate(F.linear(m.quant(qr),w['attn.wq_b.weight']).view(1,self.width,c.n_heads,c.head_dim),angles)
                if not self.native_bank and not self.bank7:
                    kv=torch.cat((bank[:,:,j],kv),1)
                if self.native_out or self.out7:
                    h,raw=q,kv
                elif self.native_pv or self.full7:
                    o=q.to(x.dtype)
                elif self.native_score:
                    o=torch.bmm(q[:,:,:-1],kv).view(1,5,64,512).to(x.dtype)
                else:
                    o=_attend(q,kv[:,None],None,w['attn.attn_sink']).to(x.dtype)
                if not (self.native_out or self.out7) and getattr(m,'draft_wo5',False):
                    h,raw=wo5(m.spec,m.draft_lut,o,angles,w,h,post,comb,pre,mix=self.wo_mix)
                elif not (self.native_out or self.out7):
                    if self.width==7:
                        if os.getenv("K7_ROTATE7")=="1":
                            lut=m.resident.luts[o.device]
                            o=draft_tail(m.spec,lut,o,angles).view(1,7,c.o_groups,-1)
                        else:
                            o=m.quant(_rotate(o,angles,True).view(1,7,c.o_groups,-1))
                    else:
                        o=draft_tail(m.spec,m.draft_lut,o,angles).view(1,5,c.o_groups,-1)
                    wo=w['attn.wo_a.weight'].view(c.o_groups,c.o_lora_rank,-1)
                    down=torch.cat([F.linear(o[:,:,g],wo[g]) for g in range(c.o_groups)],-1)
                    h,raw=self.bridge(h,F.linear(m.quant(down),w['attn.wo_b.weight']),post,comb,pre)
                x,pre,post,comb=self.prepare(f,h,pre,raw)
            if self.native_layer:
                ff,picked=shared
                if hasattr(self,'observe'):
                    self.observe(('mtp',j),x,ff,picked)
                if j<2:
                    h,raw=self.bridge(h,ff,post,comb,pre)
                continue
            if j<2 and (getattr(m,'fuse_draft_bridge',False) or (self.width==7 and os.getenv('K7_BRIDGE7')=='1')):
                bridge=(comb.transpose(-1,-2)@h.float(),post.contiguous(),pre.contiguous(),
                        torch.empty_like(h),torch.empty_like(x))
                h_prev=h
                # Isolate the bridge comparison from independent split-K reductions.
                check_logits=None
                if getattr(self,"check_bridge",False) and shared is None and self.width==7:
                    check_logits=F.linear(x.reshape(7,5120).float(),w['ffn.gate.weight'].float())
                if self.pick7:
                    h,raw=self.routed7(j,shared,bridge)
                else:
                    h,raw=m.moe(('mtp',j),x,w,draft_bridge=bridge,draft_shared=shared,draft_logits=check_logits)
                if getattr(self,"check_bridge",False):
                    ff=m.moe(('mtp',j),x,w,draft_shared=shared,draft_logits=check_logits)
                    ref=self.bridge(h_prev,ff,post,comb,pre)
                    counts=[int((u.cpu()!=v.cpu()).sum()) for u,v in zip((h,raw),ref)]
                    print("Draft7 bridge differences",j,counts,flush=True)
                    if any(counts):
                        raise AssertionError("Draft7 merged HC differs from standalone bridge")
            else:
                ff=self.routed7(j,shared) if self.pick7 else m.moe(('mtp',j),x,w,draft_shared=shared)
                if j<2:
                    h,raw=self.bridge(h,ff,post,comb,pre)
            if hasattr(self,"audit"):
                self.audit.extend(t.clone() for t in (x,h,pre,post,comb))
        return h,pre,ff,post,comb

    def seed_kv(self,main,rope):
        rows=main.size(1)
        assert main.shape==(1,rows,5120) and main.dtype==torch.bfloat16 and 1<=rows<=6
        assert self.seed_wkv.shape==(1536,5120) and self.seed_wkv.dtype==main.dtype
        assert self.seed_norm.shape==(3,512) and rope.shape==(rows,2,32)
        assert self.seed_norm.dtype==rope.dtype==torch.float32
        lut=self.m.draft_lut
        assert lut.dtype==torch.int16
        dst=main.new_empty(1,rows,3,512)
        joint=dst.new_empty(dst.shape,dtype=torch.float32)
        args=[self.seed_wkv,joint,self.seed_norm,rope.contiguous(),lut,dst]
        if self.native_seed_norm:
            self.m.spec.bind('seed_norm6',[main,self.seed_scale,torch.empty_like(main),*args],lut.numel(),rows)()
        else:
            self.m.spec.bind('seed_kv6',[main,*args],lut.numel(),rows)()
        return dst

    def propose7(self,h,pre,angles,live,anchor):
        if os.getenv("K7_AUDIT")=="1":
            self.audit=[t.clone() for t in (h,pre,angles,live,anchor)]
        h,pre,ff,post,comb=self.layers(h,pre,angles,live)
        head7=os.getenv("K7_HEAD7")=="1"
        epi7=head7 and os.getenv("K7_EPI7")=="1"
        norm=self.stages[-1]["norm.weight"].float()
        if not epi7 or getattr(self,"check_head",False):
            finished=self.hc[-1][1].finish_ref(h,ff,post,comb)
            expected_last=_rmsnorm(_collapse(finished,pre),norm,self.m.cfg.norm_eps)
        last=ff.new_empty((1,7,5120)) if epi7 else expected_last
        if head7:
            assert os.getenv("K7_MARKOV7")=="1"
            assert last.shape==(1,7,5120) and self.m.head.shape==(129280,5120)
            assert last.dtype==self.m.head.dtype==torch.bfloat16 and self.m.head.is_contiguous()
            logits=last.new_empty((7,129280),dtype=torch.float32)
        else:
            logits=F.linear(last,self.m.head)[0].float()
        block=anchor.new_empty(8)
        if os.getenv("K7_MARKOV7")=="1":
            assert logits.shape==(7,129280) and logits.dtype==torch.float32
            assert anchor.dtype==torch.int64 and anchor.numel()==1
            assert self.m.markov.embed.dtype==self.m.markov.head.dtype==torch.bfloat16
            scratch=logits.new_empty(129280+7*256+16*128)
            args=[logits.contiguous(),self.m.markov.embed,self.m.markov.head,scratch,block,anchor]
            if head7:
                args.extend([last.contiguous(),self.m.head])
            if epi7:
                assert self.m.cfg.norm_eps==1.e-20 and h.dtype==ff.dtype==torch.bfloat16
                assert all(v.dtype==torch.float32 for v in (pre,norm,post,comb))
                args.extend(v.contiguous() for v in (h,pre,norm,ff,post,comb))
            self.m.spec.bind("epi7" if epi7 else "head7" if head7 else "markov7",args)()
            if getattr(self,"check_head",False):
                if epi7 and not torch.equal(last.cpu(),expected_last.cpu()):
                    raise AssertionError("Draft7 final HC and normalization differ")
                ref=F.linear(last,self.m.head)[0].float()
                expected=anchor.new_empty(8)
                self.m.markov(anchor,ref,expected)
                if head7:
                    # Cube writes rank-local tiles, the final tile has 6400 columns.
                    tiles=logits.flatten().split([7*8192]*15+[7*6400])
                    actual=torch.cat([t.view(7,-1) for t in tiles],-1).bfloat16()
                    count=int((actual.cpu()!=ref.cpu()).sum())
                    print("Draft7 vocab differences",count,flush=True)
                    if count:
                        raise AssertionError("Draft7 head differs from BF16 projection")
                if not torch.equal(block.cpu(),expected.cpu()):
                    raise AssertionError("Draft7 Markov candidates differ")
        else:
            self.m.markov(anchor,logits,block)
        if hasattr(self,"audit"):
            self.audit.extend(t.clone() for t in (last,logits,block))
        return block

    def run(self,h,pre,angles,rope,hidden,anchor=None):
        m=self.m
        c=m.cfg
        w=self.stages[0]
        ready8=(self.width==7 and m.draft_banks and
                getattr(self,"pending_seed8",None)==m.draft_pos)
        self.pending_seed8=None
        seed=hidden if ready8 or hasattr(m,'seed_lut') else m.quant(hidden)
        rows=seed.size(1)
        ready=self.pending_seed
        self.pending_seed=None
        if self.native_seed_all and rows<=self.seed_rows:
            assert seed.shape==(1,rows,15360) and seed.dtype==torch.bfloat16
            assert rope.shape==(rows,2,32) and rope.dtype==torch.float32
            if self.seed_append and m.draft_banks and ready==(m.draft_pos,rows):
                end=m.draft_pos+rows
                live=self.history[:,max(self.history_start,end-c.window_size):end]
                m.draft_banks=[live]
                return self.layers(h,pre,angles,live)
            if not ready8 and not (self.verify_seed_all and m.draft_banks and ready==(m.draft_pos,rows)):
                lut=self.seed_lut8 if self.width==7 else m.draft_lut
                m.spec.bind(f"seed_all{self.seed_rows}",[seed.contiguous(),self.seed_desc,rope.contiguous(),lut],
                            lut.numel(),rows)()
            # The verifier reuses this workspace at the next step.
            seeds=self.seed_buffers[-1][:,:rows]
            if not m.draft_banks:
                seeds=seeds.clone()
        else:
            raw=F.linear(seed,w['main_proj.weight'])
            if self.native_seed_norm and rows<=6:
                seeds=self.seed_kv(raw,rope)
            else:
                main=m.quant(_rmsnorm(raw,self.seed_scale,c.norm_eps))
                if self.native_seed_kv and rows<=6:
                    seeds=self.seed_kv(main,rope)
                else:
                    seeds=F.linear(main,self.seed_wkv).unflatten(-1,(3,c.head_dim))
                    seeds=m.quant(_rotate(_rmsnorm(seeds,self.seed_norm,c.norm_eps),rope))
        # Only confirmed rows enter persistent storage. Reset on each prompt.
        if m.draft_banks:
            seeds=torch.cat((m.draft_banks[0],seeds),1)
        live=seeds[:,-c.window_size:].contiguous()
        if self.seed_append:
            end=m.draft_pos+rows
            self.history_start=end-live.size(1)
            self.history[:,self.history_start:end].copy_(live)
            live=self.history[:,self.history_start:end]
        m.draft_banks=[live]
        # Masked padding changes A3 BMM/softmax reduction order and can flip
        # MX8 bins. Keep the exact live length, capped by the 128-row window.
        length=live.size(1)
        inputs=(h,pre,angles,live)
        compute=self.layers
        if anchor is not None:
            assert self.width==7 and self.m.head.device==h.device
            inputs=inputs+(anchor,)
            compute=self.propose7
        if self.native_live:
            return self.layers(*inputs)
        if length not in self.graphs:
            buffers=tuple(x.clone() for x in inputs)
            self.stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(self.stream):
                if not self.graphs and self.project7 and os.getenv("K7_CHECK_PROJECT")=="1":
                    self.check_projection=True
                    compute(*buffers)
                    self.check_projection=False
                if not self.graphs and self.width==7 and os.getenv("K7_CHECK_HEAD")=="1":
                    self.check_head=True
                    compute(*buffers)
                    self.check_head=False
                if not self.graphs and self.width==7 and os.getenv("K7_CHECK_BRIDGE")=="1":
                    self.check_bridge=True
                    compute(*buffers)
                    self.check_bridge=False
                if not self.graphs:
                    for _ in range(2):
                        compute(*buffers)
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=self.stream):
                    out=compute(*buffers)
            torch.npu.current_stream().wait_stream(self.stream)
            self.graphs[length]=(buffers,graph,out)
        buffers,graph,out=self.graphs[length]
        for dst,src in zip(buffers,inputs):
            dst.copy_(src)
        graph.replay()
        if hasattr(self,"audit") and (m.draft_pos+rows in (43523,33670) or not getattr(self,"replay_checked",False)):
            self.replay_checked=True
            import hashlib
            expected=[v.cpu() for v in self.audit]
            print("K7 audit",[hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:10] for v in expected],out.tolist(),flush=True)
            for repeat in range(16):
                graph.replay()
                actual=[v.cpu() for v in self.audit]
                delta=[int((v!=u).sum()) for v,u in zip(expected,actual)]
                if any(delta):
                    raise AssertionError(("unstable K7 replay",repeat,delta,out.tolist()))
        return out


def draft_hc5(spec,hc,h,raw,debug=False):
    width=h.size(1)
    assert width in (5,7)
    rows=max(6,width)
    stride=rows*24
    assert h.shape==(1,width,4,5120) and raw.shape==(1,width,5120) and h.dtype==raw.dtype==torch.bfloat16
    assert hc.rms_eps==1.e-20 and hc.rounds==20 and hc.eps==1.e-6
    assert hc.norm.dtype==hc.packed.dtype==torch.float32 and hc.norm.numel()==5120 and hc.packed.numel()==491568
    flat=hc.norm.new_empty(rows,20480)
    gates=flat.new_empty(stride)
    comb=flat.new_empty(1,width,4,4)
    x=torch.empty_like(raw.contiguous())
    tiles=flat.new_empty(107,stride)
    spec.bind(f'draft_hc{width}',[h.contiguous(),raw.contiguous(),hc.packed,hc.norm,flat,tiles,
                           flat.new_empty(24,stride),gates,x,comb],1 if debug else 7)()
    if debug:
        return gates[:width*24].view(1,width,24),tiles.flatten()[:width].view(1,width,1)
    return x,gates[:4*width].view(1,width,4),gates[4*rows:4*(rows+width)].view(1,width,4),comb


def draft_project5(spec,lut,x,w,norm,angles,wb,debug=False,history=None,stage=0,sink=None,index=None,wo=None,span=None,act=None,rb=None,experts=None,collect=None):
    width=x.size(1)
    assert width==5 or (width==7 and (span is None or sink is not None) and (wo is None or sink is not None) and (sink is None or index is not None))
    assert x.shape==(1,width,5120) and w.shape==(1792,5120) and wb.shape==(32768,1280)
    assert x.dtype==w.dtype==wb.dtype==torch.bfloat16
    assert angles.shape==(width,2,32) and norm.shape==(1792,) and angles.dtype==norm.dtype==torch.float32
    assert lut.dtype==torch.int16 and 288<=lut.numel()<=60000
    assert all(t.device==x.device and t.is_contiguous() for t in (lut,w,norm,wb))
    qx=torch.empty_like(x.contiguous())
    joint=torch.empty((1,width,1792),device=x.device,dtype=torch.float32)
    qr=x.new_empty((1,width,1280))
    kv=x.new_empty((1,width,512))
    q=joint.new_empty((1,width,64,512))
    buffers=[x.contiguous(),lut,qx,w,joint,norm,angles.contiguous(),qr,kv,wb,q]
    if history is not None:
        rows=history.size(1)
        assert history.shape==(1,rows,3,512) and history.dtype==x.dtype and 1<=rows<=128 and 0<=stage<3
        assert history.is_contiguous() and history.device==x.device
        rot=torch.empty_like(q)
        bank=q.new_empty(1,rows+width,512)
        if sink is not None:
            assert sink.numel()==64 and sink.device==x.device
            n=rows+width
            score=q.new_empty(width*64,((n+15)//16)*16)
            prob=q.new_empty(1,width*64,n+1)
            if index is not None:
                assert index.numel()==4096 and index.dtype==torch.int32
                bt=q.new_empty((n+7)//8,512,8)
                pv=torch.empty_like(q)
                buffers.extend([rot,history,bank,score,sink.float().contiguous(),prob,index,bt,pv])
                if wo is not None or span is not None:
                    if span is not None:
                        weights,h,src,a,f,mix=span
                        assert src.shape==x.shape and src.dtype==h.dtype==x.dtype
                        mixed=q.new_empty(h.shape)
                        pad=max(width,6)
                        gates=q.new_empty(pad*24)
                        pre=gates[:4*width].view(1,width,4)
                        post=gates[4*pad:4*(pad+width)].view(1,width,4)
                        comb=q.new_empty(1,width,4,4)
                    else:
                        weights,h,post,comb,pre=wo
                        mixed=comb.transpose(-1,-2)@h.float()
                    down=q.new_empty(1,width,8192)
                    dst,raw=torch.empty_like(h),torch.empty_like(x)
                    buffers.extend([x.new_empty(1,width,8,4096),weights['attn.wo_a.weight'],down,
                                    x.new_empty(down.shape),weights['attn.wo_b.weight'],q.new_empty(x.shape),
                                    mixed,post.contiguous(),pre.contiguous(),dst,raw])
                    if span is not None:
                        buffers.extend([h.contiguous(),src.contiguous(),a.packed,a.norm,f.packed,f.norm,
                                        q.new_empty(pad,20480),q.new_empty(107,pad*24),q.new_empty(24,pad*24),
                                        gates,comb,*mix])
                        if act is None:
                            spec.bind(f'draft_span{width}',buffers,lut.numel(),rows,stage)()
                            return dst,x,pre,post,comb,None
                        w1,w2,w3=(weights[f'ffn.shared_experts.w{i}.weight'] for i in (1,2,3))
                        router=weights['ffn.gate.weight']
                        assert w1.shape==w3.shape==(2304,5120) and w2.shape==(5120,2304)
                        assert router.shape==(128,5120) and act.numel()>=12288 and act.dtype==q.dtype
                        assert all(t.dtype==x.dtype and t.device==x.device and t.is_contiguous()
                                   for t in (w1,w2,w3,router))
                        if width==7:
                            sy=q.new_empty(7,5120)
                            buffers.extend([w1,w3,q.new_empty(2,7,2304),act,x.new_empty(7,2304),w2,sy])
                            if experts is not None:
                                router32,bias,table,lookup=experts
                                scratch=q.new_empty(968)
                                ff=x.new_empty(1,7,5120)
                                buffers.extend([q.new_empty(7,5120),router32,scratch,bias,table,
                                                q.new_empty(21,5120),x.new_empty(21,64,5120),
                                                lookup,x.new_empty(21,2304),ff])
                                if collect is not None:
                                    collect.append(buffers)
                                    return
                                spec.bind("draft_layer7",buffers,lut.numel(),rows,stage)()
                                return dst,x,pre,post,comb,(qx.view(7,5120),scratch[:896].view(7,128),sy,ff)
                            spec.bind("draft_shared7",buffers,lut.numel(),rows,stage)()
                            route=F.linear(x.view(7,5120).float(),router.float())
                            return dst,x,pre,post,comb,(qx.view(7,5120),route,sy.bfloat16().float(),None)
                        scratch=q.new_empty(688)
                        route,sy=scratch[:640].view(5,128),q.new_empty(5,5120)
                        buffers.extend([w1,w3,router,route,q.new_empty(2,5,2304),act,
                                        x.new_empty(5,2304),w2,sy])
                        picked=None
                        if rb is not None:
                            assert rb.shape==(128,) and rb.dtype==q.dtype and rb.device==q.device
                            picked=(scratch[640:670].view(torch.int64).view(5,3),scratch[672:687].view(5,3))
                            if experts is not None:
                                table,lookup=experts
                                assert table.shape==(128,4) and table.dtype==torch.int64
                                assert lookup.numel()==512 and lookup.dtype==q.dtype
                                ff=torch.empty_like(x)
                                buffers.extend([rb,table,q.new_empty(15,5120),x.new_empty(15,64,5120),
                                                lookup,x.new_empty(15,2304),ff])
                                if collect is not None:
                                    buffers[47]=scratch
                                    collect.append(buffers)
                                    return
                                spec.bind('draft_layer5',buffers,lut.numel(),rows,stage)()
                                return dst,x,pre,post,comb,(ff,picked)
                            spec.bind('draft_route5',buffers+[rb],lut.numel(),rows,stage)()
                        else:
                            spec.bind('draft_shared5',buffers,lut.numel(),rows,stage)()
                        return dst,x,pre,post,comb,(qx.view(5,5120),route,sy.bfloat16().float(),picked)
                    spec.bind(f'draft_out{width}',buffers,lut.numel(),rows,stage)()
                    return dst,raw
                spec.bind(f'draft_full{width}',buffers,
                          lut.numel(),rows,stage)()
                return pv,bank
            spec.bind('draft_attn5',buffers+[rot,history,bank,score,sink.float().contiguous(),prob],
                      lut.numel(),rows,stage)()
            return prob,bank
        spec.bind(f'draft_bank{width}',buffers+[rot,history,bank],lut.numel(),rows,stage)()
        return rot,bank
    rot=x.new_empty(q.shape)
    spec.bind(f'draft_project{width}',buffers+[rot],lut.numel())()
    return (qx,joint.bfloat16(),qr,kv,q.bfloat16(),rot) if debug else (rot,kv)


def draft_qkv5(spec,lut,x,w):
    assert x.shape==(1,5,5120) and w.shape==(1792,5120)
    assert x.dtype==w.dtype==torch.bfloat16 and w.is_contiguous()
    assert lut.dtype==torch.int16 and lut.is_contiguous() and 288<=lut.numel()<=60000
    assert x.device==lut.device==w.device
    x=x.contiguous()
    qx=torch.empty_like(x)
    out=torch.empty((1,5,1792),device=x.device,dtype=torch.float32)
    spec.bind('draft_qkv5',[x,lut,qx,w,out],lut.numel())()
    return out.bfloat16()


def gate_up(spec,x,xq,w):
    gate=w['ffn.gate.weight']
    w1,w3=(w[f'ffn.shared_experts.w{j}.weight'] for j in (1,3))
    rows=x.size(0)
    assert rows in (5,7) and x.shape==xq.shape==(rows,5120) and gate.shape==(128,5120)
    assert w1.shape==w3.shape==(2304,5120)
    assert all(t.dtype==torch.bfloat16 for t in (x,xq,gate,w1,w3))
    logits=x.new_empty((rows,128),dtype=torch.float32)
    pair=x.new_empty((rows,4608),dtype=torch.float32)
    spec.bind('draft_gate_up7' if rows==7 else 'draft_gate_up',[x,xq,gate,w1,w3,logits,pair])()
    return logits,pair.bfloat16().float().chunk(2,-1)


def wo_mix_buffers(device,width=5):
    from .a3_target import mix_indices
    return mix_indices(device),torch.empty(16*width*2592,device=device,dtype=torch.float32)


def wo5(spec,lut,o,angles,w,h,post,comb,pre,debug=False,mix=None):
    wa,wb=w['attn.wo_a.weight'],w['attn.wo_b.weight']
    assert o.shape==(1,5,64,512) and angles.shape==(5,2,32)
    assert wa.numel()==8192*4096 and wb.shape==(5120,8192)
    assert h.shape==(1,5,4,5120) and post.numel()==pre.numel()==20
    assert all(t.dtype==torch.bfloat16 for t in (o,h,wa,wb))
    assert all(t.dtype==torch.float32 for t in (angles,post,pre,comb))
    assert lut.dtype==torch.int16 and 288<=lut.numel()<=60000
    extra=[]
    if mix is None:
        mixed=comb.transpose(-1,-2)@h.float()
    else:
        assert comb.shape==(1,5,4,4)
        mixed=comb.new_empty(h.shape)
        extra=[h.contiguous(),comb.contiguous(),*mix]
    inp=o.new_empty(1,5,8,4096)
    down=mixed.new_empty(1,5,8192)
    x=o.new_empty(down.shape)
    out=mixed.new_empty(1,5,5120)
    dst,raw=torch.empty_like(h),h.new_empty(out.shape)
    spec.bind('draft_wo5_mix' if extra else 'draft_wo5',[o.contiguous(),angles.contiguous(),lut,inp,wa,down,x,wb,out,
                           mixed,post.contiguous(),pre.contiguous(),dst,raw,*extra],lut.numel())()
    return (inp,down,x,out,dst,raw) if debug else (dst,raw)
