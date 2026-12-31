"""Resident 40-layer A3 plan. Exact-length attention graphs and optional peer MoE."""
from copy import copy
import os
import torch
from .backbone import HC, Attention, Engram
from .a3_target import prepare6,finish6,norm6,pack_hc,unpack_gates


class Target40:
    def __init__(self,model,projections=False,peer=False,attention=False,whole=False):
        self.attention8=os.getenv("K7_ATTN_GRAPH")=="1"
        self.whole=whole
        self.native8=whole and getattr(model,'draft_width',5)==7
        assert self.native8, "Dedicated native K7 build"
        if self.native8:
            assert model.cfg.max_seq_len<=81920 and model.cfg.max_seq_len%256==0
        self.sweep_mode=os.getenv("K7_SWEEP","full") if self.native8 else "full"
        if self.sweep_mode not in ("full","lazy","single"):
            raise ValueError("K7_SWEEP must be full, lazy or single")
        self.sweep_remaining=None
        self.leader_submissions=0
        self.capturing=False
        self.pool=None
        self.projections=projections or peer or attention
        self.attention_graph=attention
        self.attention_keys=set()
        self.chain=model.resident.tp if whole else None
        self.tables={}
        if peer:
            from .a3_tp8 import TargetTP
            if torch.npu.device_count()!=8:
                raise ValueError("peer Target40 needs eight visible NPUs")
            self.fabric=TargetTP()
            self.fabric.enable_peers()
            # Addresses remain valid while Resident owns the immutable FP4 shards.
            self.tables={i:ptr.to('npu:0') for i,ptr in model.resident.experts.ptr.items()}
            assert len(self.tables)==40 and torch.npu.current_device()==0
        self.model=model
        if model.mix40:
            from .a3_target import mix_indices
            self.mix_index=mix_indices("npu:0")
            self.mix_pack=torch.empty(16*8*2592+128,device="npu:0",dtype=torch.float32)
        self.pv_work=pv_workspace('npu:0') if model.nativepv else None
        self.layers={}
        self.segments={}
        self.programs={}
        if model.loop40:
            from .backbone import _e4m3
            peak=torch.arange(32768,dtype=torch.int32).short().view(torch.bfloat16).float()
            self.scale4=_e4m3((peak.npu()/6.).clamp_min(2.**-9)).contiguous()
        self.stream=torch.npu.Stream()
        self.engram_tp=None
        if getattr(model,'engram_tp8',False):
            from .a3_engram import EngramTP
            self.engram_tp=EngramTP([self.layer(i)[4] for i in model.cfg.engram_layer_ids],model.spec)

        if self.chain:
            if getattr(model,'query_tp8',False):
                if os.getenv("TARGET_HC_TP8")=="1":
                    assert all(os.getenv(k)=="1" for k in ("JOINT_TP8","SHARED_GATE_TP8","WO_B_TP8"))
                    assert model.loop40 and model.gates40 and model.cursor40 and model.fold40
                    self.chain.hc_inputs=([h.fn for i in range(40) for h in self.layer(i)[1:3]],self.pv_work[1])
                self.chain.prepare_queries([self.layer(i)[3].w['wq_b.weight'] for i in range(40)],
                                           [self.layer(i)[3].qkv for i in range(40)] if os.getenv("JOINT_TP8")=="1" else None)
            if os.getenv("TARGET_PV_TP8")=="1":
                assert os.getenv("WO_A_TP8")=="1" and model.loop40 and model.sm40
            if os.getenv('WO_A_TP8')=='1':
                assert model.query_tp8 and model.cursor40 and model.fold40 and self.pv_work
                self.chain.prepare_wo([self.layer(i)[3].wo for i in range(40)],self.pv_work[1],
                                      [self.layer(i)[3].w['wo_b.weight'] for i in range(40)] if os.getenv("WO_B_TP8")=="1" else None)
            if os.getenv("SHARED_GATE_TP8")=="1":
                assert hasattr(self.chain,'wo_parts') and model.loop40 and model.select40
                self.chain.prepare_shared_gate([[self.layer(i)[0][f'ffn.shared_experts.w{j}.weight']
                                                for j in (1,3,2)] for i in range(40)],self.pv_work[1])
            self.chain.native8=self.native8
            self.chain.prepare_chain(model.resident.experts)

    def index_program(self):
        m=self.model
        c=m.cfg
        cap=c.max_seq_len
        if cap<=512: return {}
        if hasattr(self,'index_rows'): return self.index_rows
        assert (c.index_topk,c.index_n_heads,c.index_head_dim,c.candidate_topk_blocks,c.candidate_block_size)==(512,32,128,2048,8)
        def alloc(*s,dtype=torch.float32):
            return torch.empty(*s,dtype=dtype,device=m.bank.device)
        peak=torch.arange(32768).short().view(torch.bfloat16).float().npu()
        lut=2.**(peak.clamp_min(6.*2.**-126)/6.).log2().ceil()
        latent=m.bank.new_empty(8,512)
        work=[alloc(34048),m.bank.new_empty(256,128),None,alloc(8,32),
              alloc(cap,256),m.bank.new_empty(8,cap),alloc(8,cap//8,dtype=torch.int16),
              alloc(8,512,dtype=torch.int32)]
        self.index_refs=[]
        rows={}
        for i in range(40):
            a=self.layer(i)[3]
            if not a.need_index: continue
            w=a.w
            if a.produce:
                work[2]=m.index_keys[i]
                assert a.rank_indices
            mode=0 if c.candidate_source_layer<0 or i<c.candidate_source_layer else 1+int(i>c.candidate_source_layer)
            refs=[latent,w['indexer.wq_b.weight'] if a.rank_indices else None,
                  w['indexer.wk.weight'] if a.produce else None,
                  w['indexer.weights_proj.weight'] if a.rank_indices else None,
                  w['indexer.k_norm.weight'].float() if a.produce else None,
                  a.table,lut,*work]
            assert all(v is None or v.is_contiguous() for v in refs)
            self.index_refs.append(refs)
            rows[i]=torch.tensor([v.data_ptr() if v is not None else 0 for v in refs]+[mode],
                                 device=m.bank.device,dtype=torch.long)
        self.index_rows=rows
        return rows

    def layer(self,i):
        if i not in self.layers:
            m=self.model
            c=m.cfg
            w=m.dense(i)
            eng=None
            if i in c.engram_layer_ids:
                eng=Engram(c,i,w,0,1)
                eng.wkv,eng.weight=eng.wkv.npu(),eng.weight.npu()
            att=Attention(c,i,w,m.shared,tp=1)
            self.layers[i]=(w,HC(c,w,'attn'),HC(c,w,'ffn'),att,eng)
            if m.loop40 and att.produce:
                att.compress_weight=att.pool if att.r==2 else att.w['compressor.wkv.weight'].bfloat16().contiguous()
                att.compress_norm=att.w['compressor.norm.weight'].float().contiguous()
                att.compress_rope=att.table[::att.r].contiguous()
            if m.router40:
                att.router=w['ffn.gate.weight'].float().contiguous()
                assert att.router.shape==(384,5120)
                if m.select40:
                    att.route_bias=w['ffn.gate.bias'].float().contiguous()
                    assert att.route_bias.numel()==384 and c.route_scale==1.5 and c.n_activated_experts==6
            if m.logits40:
                att.score_bias=att.w['attn_sink'].float().contiguous()
                assert att.score_bias.numel()==64
            if m.project40:
                att.input_norm=torch.cat([att.w[k].flatten() for k in ('q_norm.weight','kv_norm.weight')]).float()
            if m.gates40:
                for hc in self.layers[i][1:3]:
                    assert hc.rounds==20 and hc.eps==1.e-6 and hc.hc==4
                    hc.packed=pack_hc(hc.fn,hc.scale,hc.base)
                    hc.fn=hc.packed[:-48].view_as(hc.fn)
        return self.layers[i]

    def bind8(self,program,rows):
        assert len(rows)==43 and self.chain.en_count==2
        r=rows
        start=base=t=0
        r[0][26]=self.h8[0,start:].data_ptr()
        r[40][11]=self.out8[0,start:].data_ptr()
        fp=r[39][56]
        assert (r[40][10],r[40][9],r[40][27])==(fp,fp+128,fp+256)
        fp=self.gates8[t].data_ptr()
        r[39][56]=r[40][10]=fp
        r[40][9],r[40][27]=fp+128,fp+256
        for i in (37,38,39):
            r[i][62]=self.tap8[0,start:].data_ptr()+(i-37)*5120*2
        for j,i in enumerate((2,8,14)):
            r[i][69]=self.tile_inputs[j,0,start:].data_ptr()
        for j,i in enumerate(self.model.cfg.engram_layer_ids):
            assert r[i][70]&1
            r[i][70]=program[base+41+j].data_ptr()|1
            r[41+j][0]=self.e8[j][0,start:].data_ptr()

    def launch_tile(self,n):
        if n!=41:
            raise ValueError("Native K7 requires one 41-descriptor program")
        c=self.chain
        if getattr(c,'use_split_graphs',False):
            workers,leader=c.split_graphs[n]
        else:
            workers,leader=c.split_workers[40],c.split_leaders[n]
        assert len(workers)==7
        for dev,launch in workers:
            with torch.npu.device(dev):
                launch()
        leader()
        self.leader_submissions+=1

    def run8(self,ids,pos,h,pre,hashes,cursor=None):
        """Verify the seed and all seven proposals in a single native pass."""
        before=self.leader_submissions
        m=self.model
        assert self.native8 and cursor is None and pos+8<=m.cfg.max_seq_len
        embs=tuple(self.layer(i)[4].local_lookup(hashes[...,j,:]).npu()
                   for j,i in enumerate(m.cfg.engram_layer_ids))
        if -1 not in self.segments:
            self.tile_inputs=m.inputs.new_zeros(3,1,8,5120)
            self.h8=h.new_zeros(1,8,4,5120)
            self.e8=[v.new_zeros(1,8,6144) for v in embs]
            self.out8=torch.zeros_like(self.h8)
            self.tap8=h.new_zeros(1,8,15360)
            self.gates8=pre.new_zeros(1,192)
            state=dict(m.state)
            try:
                self.run40(ids,pos,h,pre,tuple(v for v in embs))
            finally:
                m.state.update(state)
            for link,_ in self.chain.chain_links:
                with torch.npu.device(link.device):
                    self.chain.qparts[link.device][0][42]=377|2048
                    self.chain.shared_parts[link.device][0][81]=0
                    link[45]=4
                    torch.npu.synchronize()
            print("native8 Target40 single 41-descriptor program",flush=True)
        fixed=self.segments[-1][0]
        fixed[-1].fill_(pos)
        if pos%2:
            for j,i in enumerate((2,8,14)):
                fixed[4+j].copy_(m.state[i][2])
        self.h8[:,:8].copy_(h)
        for dst,v in zip(self.e8,embs):
            dst[:,:8].copy_(v)
        self.prefix_prediction=None
        self.launch_tile(41)
        self.last_sweeps=self.leader_submissions-before
        if self.last_sweeps!=1:
            raise RuntimeError(f"Expected one native K7 leader submission, got {self.last_sweeps}")
        if hasattr(self,'sweep_log'): self.sweep_log.append(self.last_sweeps)
        m.inputs.copy_(self.tile_inputs[:,:,:8])
        for j,i in enumerate((2,8,14)):
            m.state[i]=(*m.state[i][:2],m.inputs[j,:,7:8].clone() if pos%2 else None)
        return self.out8[:,:8],self.gates8[:,:32].reshape(1,8,4)[:,:8],self.tap8[:,:8]

    def run40(self,ids,pos,h,pre,hashes,cursor=None):
        m=self.model
        if self.native8:
            embs=hashes
        elif self.engram_tp is not None and hashes.dtype==torch.bfloat16:
            assert hashes.shape==(2,1,8,6144) and m.engram_chain
            embs=hashes.unbind(0)
        elif self.engram_tp is not None and hashes.device.type=='npu':
            embs=m.resident.quant(self.engram_tp.lookup(hashes)).unbind(0)
        else:
            embs=tuple(self.layer(i)[4].local_lookup(hashes[...,idx,:]).npu()
                       for idx,i in enumerate(m.cfg.engram_layer_ids))
        dynamic=m.cursor40
        key=-1 if dynamic else pos
        tails=tuple(m.state[i][2] if pos%2 else m.tails[j] for j,i in enumerate((2,8,14))) if pos%2 or dynamic else ()
        values=(h,pre,*embs,*tails)
        if dynamic:
            values+= (cursor if cursor is not None else torch.tensor([pos],device=h.device,dtype=torch.int32),)
        if key not in self.segments:
            fixed=tuple(t.contiguous().clone() for t in values)
            if dynamic and os.getenv("DIRECT_CURSOR")=="1":
                assert cursor is not None and cursor.data_ptr()==m.target_cursor.data_ptr()
                # The verifier maintains these three tails. Import prefill tails once.
                if pos%2:
                    for dst,src in zip(m.tails.unbind(),tails):
                        dst.copy_(src)
                fixed=(*fixed[:4],*m.tails.unbind(),cursor)
            if dynamic and getattr(m,"engram_chain",False) and os.getenv("DIRECT_TARGET_INPUT")=="1":
                # Keep both Engram rows contiguous for a single producer kernel.
                rows=torch.stack(fixed[2:4])
                fixed=(*fixed[:2],*rows.unbind(0),*fixed[4:])
                self.direct_inputs=(*fixed[:2],rows)
            def layers():
                for j,i in enumerate((2,8,14)):
                    ring,kv,_=m.state[i]
                    m.state[i]=(ring,kv,fixed[4+j] if pos%2 or (dynamic and not self.warming) else None)
                return m.target_layers(ids,pos,*fixed[:2],None,self,fixed[2:4])
            self.stream.wait_stream(torch.npu.current_stream())
            self.capturing=True
            try:
                with torch.npu.stream(self.stream):
                    self.warming=False
                    if m.loop40:
                        program=torch.empty(43 if self.native8 else 43 if os.getenv("ENGRAM_WKV6")=="1" else 41,72,dtype=torch.long,device=h.device)
                        self.programs[key]=program
                        self.chain.begin_program(program)
                        self.chain.dynamic=dynamic
                    graph=torch.npu.NPUGraph()
                    with torch.npu.graph(graph,stream=self.stream,pool=self.pool):
                        outputs=layers()
                    if m.loop40:
                        assert not self.chain.pending
                        if dynamic or pos+8<=128:
                            assert self.chain.lengths==[41],self.chain.lengths
                        if dynamic:
                            rows=self.chain.rows
                            if os.getenv("HC_ALIAS_FIRST")=="1" or os.getenv("TARGET_MATRIX")=="workspace":
                                assert not hasattr(self.chain,"hc_flat") and self.chain.lengths==[41]
                                # Retain graph allocation order. HC scratch dies before
                                # the next descriptor is consumed by the same kernel.
                                original=[r[22:24] for r in rows[:40]]
                                assert all(all(x) for x in original)
                                if os.getenv("TARGET_MATRIX")=="workspace":
                                    self.chain.workspace_test=(program,original)
                                else:
                                    for r in rows[:40]: r[22:24]=original[0]
                            rows[0][63]=fixed[-1].data_ptr()
                            rows[40][63]=0
                            if os.getenv("TARGET_CLOCKS")=="1":
                                if not hasattr(self,"clock_ticks"):
                                    clocks=torch.zeros(41*8+40*6,device=h.device,dtype=torch.long)
                                    self.clock_ticks=clocks[:41*8].view(41,8)
                                    self.moe_ticks=clocks[41*8:].view(40,6)
                                rows[40][63]=self.clock_ticks.data_ptr()|1
                            for i,desc in self.index_program().items(): rows[i][63]=desc.data_ptr()
                            for row in rows[:40]:
                                # Both rotary tables store 64 FP32 values per position.
                                row[31]-=pos*64*4
                                if row[64]:
                                    row[66]-=(pos//(row[61]>>10))*64*4
                        if self.native8:
                            self.bind8(program,self.chain.rows)
                        program.copy_(torch.tensor(self.chain.rows,dtype=torch.long))
                        self.chain.program=None
                        self.chain.dynamic=False
                        print('native leader spans',self.chain.lengths,flush=True)
                    if self.pool is None: self.pool=graph.pool()
                torch.npu.current_stream().wait_stream(self.stream)
                self.segments[key]=(fixed,graph,outputs)
                print('captured Target40 position',pos,'graphs',len(self.segments),flush=True)
            finally:
                self.capturing=False
        if self.native8:
            return  # run8 dispatches the selected tiles
        fixed,graph,outputs=self.segments[key]
        for dst,src in zip(fixed,values):
            if dst.data_ptr()!=src.data_ptr():
                dst.copy_(src)
        if self.chain: self.chain.start_workers()
        if os.getenv("DIRECT_LEADER")=="1":
            assert dynamic and m.loop40 and self.chain.lengths==[41] and self.chain.en_count==2
            self.chain.direct_launch()
            if os.getenv("CHECK_STATE")=="1" and not hasattr(self,"en_checked"):
                for j,i in enumerate(m.cfg.engram_layer_ids):
                    w=self.layer(i)[4].wkv
                    kv=torch.cat([torch.nn.functional.linear(x,w) for x in fixed[j+2].split(1,1)],1)
                    torch.testing.assert_close(kv.view(8,25600),self.chain.en_scratch[j].bfloat16(),atol=0,rtol=0)
                self.en_checked=True
        else:
            graph.replay()
        return outputs

    def replay(self,key,fn,*inputs):
        if self.capturing:
            return fn(*inputs)
        # Each boundary gets distinct outputs. Later layers and tap consumers
        # can use those buffers until the next forward on the same stream.
        if key not in self.segments:
            fixed=tuple(x.contiguous().clone() for x in inputs)
            self.stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(self.stream):
                fn(*fixed)
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=self.stream):
                    outputs=fn(*fixed)
            torch.npu.current_stream().wait_stream(self.stream)
            self.segments[key]=(fixed,graph,outputs)
        fixed,graph,outputs=self.segments[key]
        for dst,src in zip(fixed,inputs):
            dst.copy_(src)
        graph.replay()
        return outputs

    def commit8(self,block,pred,slots,old,remaining):
        m=self.model
        def commit(block,pred,slots,old,limit):
            # First mismatch ends the accepted prefix, including the correction.
            steps=m.verify_offsets
            match=block[1:]==pred[:-1]
            stop=torch.where(match,limit,steps[1:]).min()
            n=torch.minimum(stop,limit[0])
            current=m.rings.index_select(2,slots)
            keep=(steps<n).view(1,1,8,1)
            m.rings.index_copy_(2,slots,torch.where(keep,current,old))
            tokens=m.hash.table.index_select(0,block).view(1,8)
            seq=torch.cat((m.saved,tokens),1)
            m.hash.history.copy_(seq.index_select(1,n+steps[:m.saved.size(1)]))
            return torch.cat((n.reshape(1),pred))
        return self.replay("commit8",commit,block,pred,slots,old,block.new_full((1,),remaining))

    def layer8(self,i,pos,h,pre,raw):
        """Static eight-row projection and routing segments around dynamic KV."""
        m=self.model
        w,a,f,att,_=self.layer(i)
        table=att.table[pos:pos+8]
        indexed=bool(att.rank_indices and (pos+8)//att.r>m.cfg.index_topk)
        def project(h,pre,table,*prev):
            x,pre,post,comb=prepare6(m.spec,a,h,pre,prev[0] if prev else None)
            q,kv,iq=att._project_inputs(x,table,indexed,m.quant)
            return x,pre,post,comb,q,kv,iq
        extra=() if raw is None else (raw,)
        x,pre,post,comb,q,kv,iq=self.replay(("project8",i,indexed,len(extra)),project,h,pre,table,*extra)
        if i in (2,8,14):
            m.inputs[(2,8,14).index(i)].copy_(x)
        # Long contexts have fixed physical window and sparse selection sizes.
        # Keep each row's unpadded FP32 bmm and reduction order.
        capture=self.attention8 and pos>=128 and (not att.r or pos//att.r>m.cfg.index_topk)
        if capture:
            from .backbone import _rotate,_attend
            if not hasattr(self,"ring8"):
                slot=torch.arange(128)
                delta=(slot[None,:]-slot[:,None])%128
                self.ring8=torch.where(delta[:,None,:]<=torch.arange(8)[None,:,None],
                                       128+delta[:,None,:],slot).to(h.device)
            extra=(att.ring,kv,self.ring8[pos%128])
            if att.r:
                _,picks=att._compressed(x,iq,pos)
                if att.produce:
                    self.source8=att.kv
                extra+= (picks,)
            mixed=q
        else:
            mixed=att._attention_core(x,pos,table,q,kv,iq)
            extra=()
        att.batch,att.next_pos=1,pos+8
        m.state[i]=(att.ring,att.kv,att.tail)
        def route(h,pre,post,comb,mixed,table,*data):
            if capture:
                ring,kv,slots,*indices=data
                banks=torch.cat((ring[0],kv[0])).index_select(0,slots.flatten()).view(8,128,512)
                updated=banks[-1]
                if indices:
                    comp=self.source8[0].index_select(0,indices[0].flatten().long())
                    banks=torch.cat((banks,comp.view(8,-1,512)),1)
                qrot=_rotate(mixed,table)
                mixed=torch.cat([_attend(qrot[:,j:j+1],banks[j].view(1,1,-1,512),None,
                                         att.w['attn_sink']) for j in range(8)],1)
            out=att._project_output(mixed,table,m.quant,h.dtype)
            h,raw=finish6(m.spec,h,out,post,comb,pre)
            x,pre,post,comb=prepare6(m.spec,f,h,pre,raw)
            return h,pre,post,comb,updated if capture else None,*m.moe(i,x,w,route_only=True)
        h,pre,post,comb,ring,*args=self.replay(("route8",i,capture),route,h,pre,post,comb,mixed,table,*extra)
        if capture:
            att.ring[0].copy_(ring)
        ff=m.resident.run(i,*args,six=True).view(1,8,5120)
        h,raw=finish6(m.spec,h,ff,post,comb,pre)
        return h,pre,raw

    def attention(self,i,x,pos,projected):
        a=self.layers[i][3]
        # Warmup only materializes graph operators. Its saved ring and banks
        # are restored before capture. Use a full local window and preserve
        # compressor parity without requesting a speculative index projection.
        if self.warming and self.model.cursor40 and pos+8>512:
            pos=128+(pos&1)
        table=a.table[pos:pos+8]
        if projected is None:
            projected=self.replay((i,'project'),self.projector(a),x,table)
        if len(projected)==9:
            a.batch,a.next_pos=1,pos+8
            return projected[8]
        if len(projected)==8:
            a.batch,a.next_pos=1,pos+8
            return projected[7].bfloat16()
        q,kv,_=projected[:3]
        rotated=len(projected)>=4
        banks=projected[4] if len(projected)>=5 else None
        scores=projected[5] if len(projected)>=6 else None
        logits=projected[6] if len(projected)==7 else None
        cached=rotated and projected[3]
        key=('attn',pos,a.r,rotated,cached)
        # Bound graph memory for varying prompt lengths. Fall back to the
        # identical eager code once all position slots have been occupied.
        if self.attention_graph and (key in self.attention_keys or len(self.attention_keys)<192):
            self.attention_keys.add(key)
            memory=()
            if a.r:
                bank,picks=a._compressed(x,None,pos)
                assert picks is None
                memory=(bank,)
            def attend(q,kv,table,ring,sink,*latent):
                # Compressor producers run once outside capture. Keep the
                # mutable ring separate so warmup cannot change live history.
                b=copy(a)
                b.w={'attn_sink':sink}
                b.ring=ring
                b.produce=b.rank_indices=False
                b.shared={'latent':latent[0],'picks':None} if latent else {}
                return b._attention_core(x,pos,table,q,kv,None,rotated=rotated,cached=cached),ring
            mixed,ring=self.replay(key,attend,q,kv,table,a.ring,a.w['attn_sink'],*memory)
            a.ring.copy_(ring)
        else:
            mixed=a._attention_core(x,pos,table,q,kv,None,defer_pv=self.model.pv40,rotated=rotated,cached=cached,banks=banks,scores=scores,packed=logits,normalized=self.model.sm40)
        a.batch,a.next_pos=1,pos+8
        return mixed

    def projector(self,a):
        # The streaming engine bounds the KV journal. Indexed attention
        # requires a different Q projection and must not use this graph.
        if a.rank_indices and 512//a.r>a.c.index_topk:
            raise ValueError("Target projection graph requires non-indexed attention")
        m=self.model
        if m.qkv40:
            def native(x,t):
                lut=m.resident.luts[x.device]
                assert x.shape==(1,8,5120) and a.qkv.shape==(1792,5120)
                assert x.dtype==a.qkv.dtype==torch.bfloat16
                joint=x.new_empty(1,8,1792,dtype=torch.float32)
                m.spec.bind('target_qkv',[x,lut,torch.empty_like(x),a.qkv,joint],lut.numel())()
                return a._project_inputs(x,t,False,m.quant,joint.bfloat16())
            return native
        return lambda x,t:a._project_inputs(x,t,False,self.model.quant)

    def next_inputs(self,a,nxt,h,pre,raw,table):
        m=self.model
        x=norm6(a,raw)
        flat=h.flatten(-2).float()
        proj=flat.new_empty(1,8,24)
        joint=flat.new_empty(1,8,1792)
        lut=m.resident.luts[x.device]
        assert nxt.qkv.shape==(1792,5120) and nxt.qkv.dtype==torch.bfloat16
        assert a.fn.shape==(24,20480) and a.fn.dtype==torch.float32
        m.spec.bind('target_next',[x,lut,torch.empty_like(x),nxt.qkv,joint,flat,a.fn,
                    flat.new_empty(107,192),flat.new_empty(24,192),proj],lut.numel())()
        hc=prepare6(m.spec,a,h,pre,raw,native=(flat,proj),normalized=x,defer_balance=m.sink40)
        return (*hc,nxt._project_inputs(x,table,False,m.quant,joint.bfloat16()))

    def after_attention(self,i,h,out,post,comb,pre,pos):
        m=self.model
        w,_,f,att,_=self.layers[max(i,0)]
        def route(h,out,post,comb,pre,*tables):
            if i==-1:
                assert h.is_contiguous() and pre.is_contiguous()
                return h,pre,pre,pre,(self.chain.packet[:41248],pre.new_empty(8,5120))
            if m.span40 and isinstance(out,tuple) and len(out) in (5,6,8):
                hidden,x,qx,proj,shared,*gl=out
                x,pre,post,comb=unpack_gates(m.spec,x,proj,True)
                if m.loop40:
                    packet=(self.chain.packet[:41248],shared)
                elif len(gl)==3:
                    packet=(torch.cat([v.view(torch.int16).flatten() for v in (qx,*gl[1:])]),shared)
                else:
                    packet=m.moe(i,x,w,packet_only=True,defer_w2=True,prepared=(qx,None,qx,shared),route_logits=gl[0] if gl else None)
                return hidden,pre,post,comb,packet
            native=normalized=prepared=None
            if m.wo40:
                if m.group40:
                    from .backbone import _rotate
                    if m.inverse40:
                        if isinstance(out,tuple):
                            prob,values=out
                            k=prob.size(-1)
                            assert prob.shape==(8,64,k) and values.shape==(8,512,k)
                            assert prob.dtype==values.dtype==torch.float32
                        else:
                            assert out.shape==(1,8,64,512) and out.dtype==torch.bfloat16
                        assert tables[0].shape==(8,2,32) and tables[0].dtype==torch.float32
                        inp=h.new_empty(1,8,8,4096)
                    else:
                        inp=m.quant(_rotate(out,tables[0],inverse=True).view(1,8,8,4096))
                    assert att.wo.shape==(8,1024,4096) and att.wo.is_contiguous()
                    assert att.wo.dtype==inp.dtype==torch.bfloat16
                    xq=h.new_empty(1,8,8192)
                else:
                    xq=att._output_input(out,tables[0],m.quant)
                weight=att.w['wo_b.weight']
                assert xq.shape==(1,8,8192) and weight.shape==(5120,8192)
                assert weight.dtype==xq.dtype==h.dtype==torch.bfloat16
                if m.mix40:
                    assert h.is_contiguous() and comb.is_contiguous()
                    original=h
                    mixed=torch.empty_like(h,dtype=torch.float32)
                else:
                    mixed=comb.transpose(-1,-2)@h.float()
                h,raw=torch.empty_like(h),h.new_empty(1,8,5120)
                buf=mixed.new_empty(8,5120)
                args=[xq,weight,buf,mixed,post,pre,h,raw]
                if m.hcproj40:
                    assert f.fn.shape==(24,20480) and f.fn.dtype==torch.float32
                    flat,proj=buf.new_empty(1,8,20480),buf.new_empty(1,8,24)
                    tiles=buf.new_empty(107,192)
                    native=(flat,proj,tiles.view(-1)[:8].view(1,8,1)) if m.hcrms40 else (flat,proj)
                    args.extend([flat,f.packed if m.gates40 else f.fn,tiles,buf.new_empty(24,192),proj])
                    if m.fold40:
                        lut=m.resident.luts[h.device]
                        matrices=[w[f'ffn.shared_experts.w{j}.weight'] for j in (1,3)]
                        assert all(t.shape==(2304,5120) and t.dtype==h.dtype for t in matrices)
                        assert f.norm.dtype==torch.float32 and f.norm.numel()==5120 and f.rms_eps==1e-20
                        normalized=torch.empty_like(raw)
                        qx=h.new_empty(8,5120)
                        pair=buf.new_empty(2,8,2304)
                        args.extend([f.norm,normalized,lut,qx,*matrices,pair])
                        mid=shared_out=None
                        if m.swiglu40:
                            act=m.resident.experts.act[h.device]
                            assert act.dtype==torch.float32 and act.numel()==12288
                            mid=qx.new_empty(8,2304)
                            operands=[inp,att.wo,buf.new_empty(8,8192),*args,act,mid]
                            if m.shared40:
                                w2=w['ffn.shared_experts.w2.weight']
                                assert w2.shape==(5120,2304) and w2.dtype==h.dtype and w2.is_contiguous()
                                shared_out=buf.new_empty(8,5120)
                                operands.extend([w2,shared_out])
                                if m.pv40 and isinstance(out,tuple):
                                    operands.extend([tables[0].contiguous(),prob,values,buf.new_empty(8,64,512)])
                                    m.spec.bind('target_pv',operands,lut.numel(),k)()
                                elif m.inverse40:
                                    operands.extend([out.contiguous(),tables[0].contiguous()])
                                    if m.mix40:
                                        operands.extend([original,comb,self.mix_index,self.mix_pack])
                                        m.spec.bind('target_mix6',operands,int(m.sink40)+2*int(m.hcrms40)+4*int(m.gates40),lut.numel())()
                                    else:
                                        m.spec.bind('target_inverse',operands,lut.numel())()
                                else:
                                    m.spec.bind('target_shared',operands,lut.numel())()
                            else:
                                m.spec.bind('target_swiglu',operands,lut.numel())()
                        elif m.group40:
                            m.spec.bind('target_group',[inp,att.wo,buf.new_empty(8,8192),*args],lut.numel())()
                        else:
                            m.spec.bind('target_fold',args,lut.numel())()
                        prepared=qx,pair,mid,shared_out
                    else:
                        m.spec.bind('target_wo_proj',args)()
                else:
                    m.spec.bind('target_wo_hc',args)()
            else:
                if tables:
                    out=att._project_output(out,tables[0],m.quant,h.dtype)
                h,raw=finish6(m.spec,h,out,post,comb,pre)
            if m.gates40:
                x,pre,post,comb=unpack_gates(m.spec,normalized,proj,not self.warming)
            else:
                x,pre,post,comb=prepare6(m.spec,f,h,pre,raw,native=native,normalized=normalized,defer_balance=m.sink40 and not self.warming)
            packet=m.moe(i,x,w,packet_only=True,defer_w2=m.w240 and not self.warming,prepared=prepared)
            return h,pre,post,comb,packet
        tables=(att.table[pos:pos+8],) if self.projections and i>=0 else ()
        # L1/L14 inject Engram before the next HC. L39 feeds the final head.
        engram=getattr(self,'engram_kv',{}).get(i+1,())
        bridge=i<39 and (i+1 not in m.cfg.engram_layer_ids or bool(engram))
        if bridge:
            a=self.layer(i+1)[1]
        next_table=()
        if bridge and self.projections:
            nxt=self.layers[i+1][3]
            project=self.projector(nxt)
            next_table=(nxt.table[pos:pos+8],)
        def finish(h,ff,post,comb,pre,*tables):
            h,raw=finish6(m.spec,h,ff,post,comb,pre)
            if bridge:
                inputs=prepare6(m.spec,a,h,pre,raw,defer_balance=m.sink40)
                qkv=project(inputs[0],tables[0]) if tables else None
                return h,(*inputs,qkv)
            return h,None
        if self.chain:
            h,pre,post,comb,packet=route(h,out,post,comb,pre,*tables)
            if m.boundary40 and not self.warming:
                mix_args=(h,comb,self.mix_index,self.mix_pack) if m.mix240 else None
                mixed=torch.empty_like(h,dtype=torch.float32) if mix_args else comb.transpose(-1,-2)@h.float()
                packet,shared=packet if m.w240 else (packet,None)
                if bridge and m.transition40:
                    assert a.rms_eps==1e-20
                    project_args=(nxt.input_norm,next_table[0].contiguous(),nxt.w['wq_b.weight']) if m.project40 else None
                    # Before wrap, a speculative row never overwrites an older
                    # key. The existing speculative journal owns rollback.
                    slot=m.state[i+1][0][:,pos:pos+8] if m.ring40 and pos+8<=m.cfg.window_size else None
                    if getattr(self.chain,'dynamic',False): slot=m.state[i+1][0][:,:8]
                    history=None
                    compress=()
                    if m.loop40 and slot is not None and nxt.produce:
                        ring,mem,prev=m.state[i+1]
                        ratio=nxt.r
                        assert (not nxt.need_index or self.chain.dynamic) and ratio in (1,2)
                        nxt.shared['latent']=mem[:,:(pos+8)//ratio]
                        nxt.shared['picks']=None
                        history=(ring,nxt.shared['latent'],pos+8,ratio)
                        journal=m.inputs[(2,8,14).index(i+1)] if ratio==2 else ring
                        compress=(nxt.compress_weight,nxt.compress_norm,nxt.compress_rope[pos//ratio:],self.scale4,
                                  prev if prev is not None else ring,journal)
                    if m.bank40 and slot is not None and nxt.r in (1,2) and not nxt.produce:
                        history=(m.state[i+1][0],nxt.shared['latent'],pos+8,nxt.r)
                    if m.loop40 and slot is not None and not nxt.r:
                        ring=m.state[i+1][0]
                        history=(ring,ring[:,:0],pos+8,1024)
                    fold=None
                    if history and m.span40:
                        weights,_,ff,_,_=self.layers[i+1]
                        fold=(nxt.wo,nxt.w['wo_b.weight'],ff.packed,ff.norm,
                              *(weights[f'ffn.shared_experts.w{j}.weight'] for j in (1,3,2)))
                        if m.router40: fold+=(nxt.router,)
                        if m.select40: fold+=(nxt.route_bias,)
                        assert all(t.is_contiguous() for t in fold)
                    h,raw,x,flat,proj,joint,*hc_inv=self.chain.boundary(i,packet,mixed,post,pre,a.packed if m.gates40 else a.fn,
                        shared,(a.norm,nxt.qkv),mix=mix_args,sink=m.sink40,hcrms=m.hcrms40,gates=m.gates40,project=project_args,rotate=m.rotq40,slot=slot,history=history,score_qk=m.qk40,bias=nxt.score_bias if m.logits40 else None,normalize=m.sm40,pv_work=self.pv_work,fold=fold,compress=compress,engram=engram)
                    hc=unpack_gates(m.spec,x,proj,True) if m.gates40 else prepare6(m.spec,a,h,pre,raw,native=(flat,proj,*hc_inv),normalized=x,defer_balance=m.sink40)
                    if m.project40:
                        _,kv,q,*rot=hc_inv
                        inputs=(*hc,(rot[0],kv,None,slot is not None,*rot[1:]) if rot else (q.bfloat16(),kv,None))
                    else:
                        inputs=(*hc,nxt._project_inputs(x,next_table[0],False,m.quant,joint.bfloat16()))
                    return h,pre,inputs
                h,raw=self.chain.boundary(i,packet,mixed,post,pre,
                    a.fn if bridge and m.prefetch40 else None,shared,mix=mix_args,sink=m.sink40)
                inputs=None
                if bridge and m.next40:
                    inputs=self.next_inputs(a,nxt,h,pre,raw,next_table[0])
                elif bridge:
                    hc=prepare6(m.spec,a,h,pre,raw,defer_balance=m.sink40)
                    inputs=(*hc,project(hc[0],next_table[0]))
                return h,pre,inputs
            # Warmup initializes the graph operators without launching peer
            # workers. Only replay is allowed to advance device epochs.
            if self.warming:
                ff=packet[-40960:].view(torch.bfloat16)
            else:
                ff=self.chain.chain_layer(i,packet)
            h,inputs=finish(h,ff.view(1,8,5120),post,comb,pre,*next_table)
            return h,pre,inputs
        if self.tables:
            from .a3_fp4 import fp4
            e=m.resident.experts
            dev=h.device
            def merged(h,out,post,comb,pre,table,*following):
                h,pre,post,comb,packet=route(h,out,post,comb,pre,table)
                v,idx,p,y=packet.split([40960,192,96,40960])
                ff=fp4(e.spec,idx.view(torch.long).view(8,6),self.tables[i],
                       v.view(torch.bfloat16).view(8,5120),e.lookup[dev],False,
                       (p.view(torch.float32),e.luts[dev],e.act[dev]),combined=True,
                       shared=y.view(torch.bfloat16).view(8,5120))
                h,inputs=finish(h,ff.view(1,8,5120),post,comb,pre,*following)
                return h,pre,inputs
            return self.replay((i,'merged'),merged,h,out,post,comb,pre,*tables,*next_table)
        h,pre,post,comb,packet=self.replay((i,'route'),route,h,out,post,comb,pre,*tables)
        ff=m.resident.experts.dispatch_packet(i,packet)
        with torch.npu.device(ff.device):
            ff=ff.to(h.device,non_blocking=True).view(1,8,5120)
        h,next_inputs=self.replay((i,'finish'),finish,h,ff,post,comb,pre,*next_table)
        return h,pre,next_inputs

    def close(self):
        torch.npu.synchronize()
        for _,graph,_ in self.segments.values():
            graph.reset()
        self.segments.clear()
        if self.engram_tp is not None:
            self.engram_tp.close()
        self.programs.clear()

def pv_workspace(device):
    ix=torch.arange(4096,dtype=torch.int32).view(8,512).T.contiguous().flatten()*4
    return ix.to(device),torch.empty(8,640,512,dtype=torch.float32,device=device)
