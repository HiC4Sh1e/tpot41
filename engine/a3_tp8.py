"""TP8 target projections with optional 16-device full-K routed experts."""
import ctypes
import os
import torch

def bookend_devices(stage):
    # Keep each physical pair intact. Logical ranks and vocabulary ranges
    # stay fixed, even when ranks 4..7 run on the Engram devices.
    assert stage in ("tail","verify")
    if os.getenv("BOOKEND_16")!="1":
        return tuple(range(8))
    if os.getenv("ENGRAM_MAPPED")=="1" or torch.npu.device_count()!=16 or os.getenv("TAIL_TP8")!="1":
        raise ValueError("BOOKEND_16 requires resident16, HBM Engram and TP8 tail")
    base=8 if stage=="tail" else 12
    return (0,1,2,3,*range(base,base+4))


class TargetTP:
    def __init__(self,symmetric=False,wire=False,kernel=False,remote=False):
        self.pure=False
        self.remote=remote
        kernel=kernel or remote
        self.kernel=kernel
        wire=wire or kernel
        self.inbox=[]
        self.wire=wire
        self.results={}
        self.symmetric=symmetric
        self.expert_mode=int(os.getenv("MOE16","0"))
        sync=os.getenv("MOE16_SYNC","flat")
        warm=os.getenv("MOE16_WARM_Q")=="1"
        if sync not in ("flat","sio","publish") or (not self.expert_mode and (warm or sync!="flat")):
            raise ValueError("MOE16_SYNC requires MOE16 and flat, sio or publish")
        self.expert_flags=self.expert_mode | {"flat":0,"sio":4,"publish":20}[sync] | (8 if warm else 0)
        if self.expert_mode:
            if (self.expert_mode not in (1,2,3) or symmetric or not remote or
                    torch.npu.device_count()!=16 or os.getenv("ENGRAM_MAPPED")!="0" or
                    os.getenv("DIRECT_LEADER")!="1" or any(os.getenv(k)=="1" for k in
                    ("BOOKEND_16","TARGET_GATE_PUSH","TARGET_PV_TP8"))):
                raise ValueError("MOE16 requires native resident16, TP8 full K and HBM Engram")
            self.aux_shards={}
        self.shards={}
        self.buffers={}
        self.calls={}
        self.devices=[torch.device('npu',d) for d in range(8)]

    def load(self,d,i,rows,storage=None):
        draft=isinstance(i,tuple)
        assert len(rows)==(128 if draft else 384)
        dev=self.devices[d]
        storage=dev if storage is None else storage
        parts=[]
        extra=[]
        for j,n,k in [(0,576,5120),(4,640,2304)]:
            if j and self.symmetric and not draft:
                import numpy as np
                for div in (2,32):
                    host=torch.empty(len(rows),5120,288//div,dtype=torch.uint8)
                    arr=host.numpy()
                    for r,p in enumerate(rows):
                        src=(ctypes.c_uint8*(5120*2304//div)).from_address(p[j+int(div==32)])
                        arr[r]=np.ctypeslib.as_array(src).reshape(5120,8,-1)[:,d,:]
                    parts.append(host.to(storage))
                    del arr,host
                continue
            h=n if j else n//2
            for kind,div in enumerate((2,32)):
                sz=h*k//div
                host=torch.empty(len(rows),n,k//div,dtype=torch.uint8)
                base=host.data_ptr()
                for r,p in enumerate(rows):
                    for a in range(n//h):
                        ctypes.memmove(base+(r*(n//h)+a)*sz,p[j+2*a+kind]+d*sz,sz)
                if not draft and j==0 and kind==1 and not self.expert_mode and not self.pure and os.getenv("K7_W13_PAIR_LUT","1")=="1":
                    scales=host.numpy()
                    if scales.min()<84 or scales.max()>145:
                        import numpy as np
                        bad=scales[(scales<84)|(scales>145)]
                        if not np.all((bad==0)|(bad==255)):
                            self.no_pair_lut=True
                parts.append(host.to(storage))
                if draft and os.getenv("CHECK_DRAFT_SHARDS")=="1":
                    # Compare packed rank bytes to the original unsplit expert layout.
                    from .a3_fp4 import packed_pair
                    for r in (0,63,127):
                        raw=packed_pair(rows[r],j,5120 if j else 4608,k)[kind]
                        ref=raw[d*640:(d+1)*640] if j else raw.view(2,8,288,-1)[:,d].reshape(576,-1)
                        assert torch.equal(parts[-1][r].cpu(),ref),(d,i,r,j,kind)
                if self.expert_mode and not draft:
                    # Keep the full primary table for serial and prefill.
                    # Auxiliary ranks own entire groups of 32 output channels.
                    if self.expert_mode & (2 if j else 1):
                        tail=host[:,320:] if j else host.view(384,2,288,-1)[:,:,160:]
                        extra.append(tail.contiguous().to(torch.device("npu",d+8)))
                        del tail
                    else:
                        extra.append(None)
                del host
        if extra:
            aux=torch.device("npu",d+8)
            addresses=[[0 if v is None else v.data_ptr()+r*v.stride(0) for v in extra]
                       for r in range(384)]
            self.aux_shards[d,i]=(torch.tensor(addresses,device=aux,dtype=torch.long),extra)
        table=torch.tensor([[v.data_ptr()+r*v.stride(0) for v in parts] for r in range(len(rows))],
                           device=dev,dtype=torch.long)
        self.shards[dev,i]=(table,parts)

    def enable_peers(self):
        # All source weights stay immutable and resident for the model lifetime.
        if not hasattr(self,'peers'):
            self.peers={}
            acl=ctypes.CDLL("libascendcl.so")
            for dst in self.devices:
                with torch.npu.device(dst):
                    for src in self.devices:
                        if src==dst: continue
                        ok=ctypes.c_int()
                        rc=acl.aclrtDeviceCanAccessPeer(ctypes.byref(ok),dst.index,src.index)
                        if rc or not ok.value:
                            raise RuntimeError(("P2P unavailable",dst,src,rc))
                        rc=acl.aclrtDeviceEnablePeerAccess(src.index,0)
                        if rc:
                            raise RuntimeError(("P2P enable",dst,src,rc))
    def peer_table(self,dev,i):
        self.enable_peers()
        if (dev,i) not in self.peers:
            ptrs=[w.data_ptr()+dev.index*640*w.stride(1)
                  for src in self.devices for w in self.shards[src,i][1][2:]]
            self.peers[dev,i]=torch.tensor(ptrs,device=dev,dtype=torch.long)
        return self.peers[dev,i]

    def assert_healthy(self):
        for d,box in enumerate(getattr(self,"expert_boxes",())):
            if box[264].item():
                raise RuntimeError(("MoE16 barrier timeout",d))
        if hasattr(self,"expert_boxes"):
            epochs=[int(b[256].item()) for b in self.expert_boxes]
            if epochs[0]%120 or len(set(epochs))!=1:
                raise RuntimeError(("MoE16 incomplete worker epochs",epochs))
            print("MoE16 completed epochs",epochs,flush=True)
        for d,box in enumerate(self.inbox+getattr(self,"verify_inbox",[])):
            error=box[136].item()
            if error:
                raise RuntimeError(('TP8 barrier timeout',d,error))

    def launch_fabric(self,e,i,rows):
        if not self.inbox:
            self.inbox=[torch.zeros(144+65536*8,dtype=torch.int32).to(d) for d in self.devices]
        key=(i,rows)
        if key not in self.calls:
            calls=[]
            paired=rows==8 and self.remote and os.getenv("K7_FABRIC8")=="1"
            for r in range(0,rows,8 if paired else 4):
                for dev in self.devices:
                    with torch.npu.device(dev):
                        _,index,prob,inputs,out,work,gate=self.buffers[dev,rows]
                        table=self.shards[dev,i][0]
                        down=self.peer_table(dev,i) if self.symmetric else table
                        ptrs=[self.buffers[src,rows][4][0][6*r:].data_ptr() for src in self.devices]
                        ptrs.append(self.results[rows][6*r:,dev.index*640:].data_ptr())
                        ptrs.extend(box.data_ptr() for box in self.inbox)
                        _,idx,wt,x,*_=self.buffers[self.devices[0],rows]
                        ptrs.extend([idx[r:].data_ptr(),wt[r:].data_ptr(),x[0][r:].data_ptr()] if self.remote else [0]*3)
                        if paired:
                            ptrs.extend(self.buffers[src,rows][4][0][24:].data_ptr() for src in self.devices)
                            ptrs.append(self.results[rows][24:,dev.index*640:].data_ptr())
                            ptrs.extend(box.data_ptr() for box in self.inbox)
                            ptrs.extend((idx[4:].data_ptr(),wt[4:].data_ptr(),x[0][4:].data_ptr()))
                            assert len(ptrs)==40
                        links=torch.tensor(ptrs,device=dev,dtype=torch.long)
                        args=[index[r:],table,inputs[0][r:],gate,work,e.lookup[dev],prob[r:],
                              e.luts[dev],e.act[dev],out[0][6*r:],links,down]
                        calls.append((dev,e.spec.bind('fp4_fabric8' if paired else 'fp4_fabric',args,e.luts[dev].numel(),
                                                      dev.index,int(self.symmetric),min(rows-r,4)*6)))
            self.calls[key]=calls
        for dev,launch in self.calls[key]:
            with torch.npu.device(dev):
                launch()

    def prepare_queries(self,weights,joints=None):
        assert len(weights)==40 and not hasattr(self,'workers')
        assert all(w.shape==(32768,1280) and w.dtype==torch.bfloat16 and w.is_contiguous() for w in weights)
        # The launch consumes a layer's Q before reusing these addresses.
        self.qr=weights[0].new_empty(1,8,1280)
        self.query=weights[0].new_empty(1,8,64,512,dtype=torch.float32)
        if joints is not None:
            assert len(joints)==40 and all(w.shape==(1792,5120) and w.dtype==torch.bfloat16 and w.is_contiguous() for w in joints)
            self.joint_x=self.qr.new_empty(1,8,5120)
            self.joint_y=self.query.new_empty(1,8,1792)
        if hasattr(self,"hc_inputs"):
            matrices,bt=self.hc_inputs
            assert joints is not None and len(matrices)==80
        # The loop finishes both HC transitions before the next layer.
        # Reuse its FP32 staging even with the projection on the leader.
        if hasattr(self,"hc_inputs") or os.getenv("HC_REUSE_WORKSPACE")=="1":
            assert joints is not None
            self.hc_flat=self.query.new_empty(1,8,20480)
            self.hc_tiles=self.query.new_empty(107,192)
        self.qparts={}
        for dev in self.devices:
            d=dev.index
            with torch.npu.device(dev):
                parts=[w[d*4096:(d+1)*4096].to(dev) for w in weights]
                ptrs=[t.data_ptr() for t in (self.qr,self.query,*parts)]+[int(joints is not None)]
                if joints is not None:
                    shards=[w[d*224:(d+1)*224].to(dev) for w in joints]
                    parts.extend(shards)
                    ptrs.extend(t.data_ptr() for t in (self.joint_x,self.joint_y,*shards))
                    if hasattr(self,"hc_inputs"):
                        assert len(ptrs)==85
                        ptrs[42]=3
                        ptrs.extend(t.data_ptr() for t in (self.hc_flat,self.hc_tiles,bt.view(-1)[344000:]))
                        # Rank 7 uses nine tiles, the last has only 128 valid floats.
                        for w in matrices:
                            assert w.shape==(24,20480) and w.dtype==torch.float32
                            if d:
                                block=w[:,2688*d:2688*(d+1)]
                                if block.size(1)<2688:
                                    block=torch.nn.functional.pad(block,(0,2688-block.size(1)))
                                part=block.contiguous().to(dev)
                                parts.append(part)
                            ptrs.append((part if d else w).data_ptr())
                    if os.getenv("QUERY_PIPE")=="1":
                        ptrs[42]|=64
                    if os.getenv("SHARED_W2_PIPE")=="1":
                        ptrs[42]|=16
                    if os.getenv("PREFETCH_TP8")=="1":
                        ptrs[42]|=4
                        if os.getenv("PAIR_MERGE")=="1":
                            ptrs[42]|=8
                            if os.getenv("HC_WARM_TWO")=="1":
                                ptrs[42]|=32
                if self.expert_flags&8:
                    if (ptrs[42]&79)!=77:
                        raise ValueError("MOE16_WARM_Q needs joint, query pipe, prefetch, paired merge and local HC")
                    ptrs[42]|=128
                desc=torch.tensor(ptrs,device=dev,dtype=torch.long)
                self.qparts[dev]=(desc,parts)

    def prepare_wo(self,weights,bt,wb=None):
        assert len(weights)==40 and hasattr(self,'qparts')
        assert all(w.shape==(8,1024,4096) and w.is_contiguous() and w.dtype==torch.bfloat16 for w in weights)
        assert bt.is_contiguous() and bt.dtype==torch.float32 and bt.numel()>=196608
        self.qk_shard=os.getenv("TARGET_QK_TP8")=="1"
        assert not self.qk_shard or os.getenv("TARGET_PV_TP8")=="1"
        if os.getenv("TARGET_PV_TP8")=="1":
            self.pv_logits=bt.new_empty(8,64*641)
            self.pv_result=torch.empty_like(self.query)
            self.pv_boxes=[torch.zeros(16,dtype=torch.int32,device=d) for d in self.devices]
            ptrs=[t.data_ptr() for t in [self.pv_logits,bt,self.pv_result,*self.pv_boxes]]
            if self.qk_shard or os.getenv("FUSION_VARIANTS")=="1":
                self.qk_tiles=[torch.empty_like(self.query),bt.new_empty(8,640,512),bt.new_empty(8,64,640)]
                ptrs.extend(t.data_ptr() for t in self.qk_tiles)
            self.pv_desc={d:torch.tensor(ptrs,device=d,dtype=torch.long) for d in self.devices}
        if wb is not None:
            assert len(wb)==40 and bt.numel()>=202752
            assert all(w.shape==(5120,8192) and w.dtype==torch.bfloat16 and w.is_contiguous() for w in wb)
        self.wo_parts={}
        for dev in self.devices:
            with torch.npu.device(dev):
                parts=[w[dev.index].to(dev) for w in weights]
                ptrs=[t.data_ptr() for t in (bt,*parts)]+[int(wb is not None)]
                if wb is not None:
                    shards=[w[dev.index*640:(dev.index+1)*640].to(dev) for w in wb]
                    parts.extend(shards)
                    ptrs.extend(t.data_ptr() for t in shards)
                desc=torch.tensor(ptrs,device=dev,dtype=torch.long)
                self.wo_parts[dev]=(desc,parts)

    def prepare_shared_gate(self,weights,bt):
        assert len(weights)==40 and bt.numel()>=230400
        assert all(w.shape==(2304,5120) and w.dtype==torch.bfloat16 and w.is_contiguous()
                   for pair in weights for w in pair[:2])
        self.shared_y=None
        if os.getenv("SHARED_W2_TP8")=="1":
            assert all(w.shape==(5120,2304) and w.dtype==torch.bfloat16 and w.is_contiguous()
                       for _,_,w in weights)
            self.shared_y=bt.new_empty(8,5120)
        shard_k=os.getenv("SHARED_K288")=="1"
        if shard_k:
            assert self.pure and self.shared_y is not None
            self.down_parts=[torch.empty_like(self.shared_y,device=d) for d in self.devices]
        self.shared_parts={}
        for dev in self.devices:
            with torch.npu.device(dev):
                start=dev.index*288
                parts=[w[start:start+288].to(dev) for pair in weights for w in pair[:2]]
                ptrs=[t.data_ptr() for t in (bt,*parts)]
                ptrs.append(0 if self.shared_y is None else self.shared_y.data_ptr())
                if self.shared_y is not None:
                    if shard_k:
                        ptrs[81]|=1
                        parts.extend(w[:,start:start+288].contiguous().to(dev) for _,_,w in weights)
                    else:
                        start=dev.index*640
                        parts.extend(w[start:start+640].to(dev) for _,_,w in weights)
                    ptrs.extend(t.data_ptr() for t in parts[80:])
                    if shard_k:
                        ptrs.extend(t.data_ptr() for t in self.down_parts)
                desc=torch.tensor(ptrs,device=dev,dtype=torch.long)
                self.shared_parts[dev]=(desc,parts)

    def prepare_chain(self,e):
        if hasattr(self,'workers'): return
        assert self.remote
        self.enable_peers()
        if not self.inbox:
            self.inbox=[torch.zeros(144+65536*8,dtype=torch.int32).to(d) for d in self.devices]
        root=self.devices[0]
        self.packet=torch.empty(8*10276,dtype=torch.int16,device=root)
        x,idx,wt,self.merged=self.packet.split([40960,192,96,40960])
        self.output=torch.empty(48,5120,device=root,dtype=torch.float32)
        gates=[torch.empty(48,288,device=d,dtype=torch.bfloat16) for d in self.devices]
        if self.pure:
            assert self.symmetric
            self.local_gates=gates
            self.partials=[torch.empty_like(self.output,device=d) for d in self.devices]
        self.pure_prefill=self.pure and os.getenv('PURE_PREFILL')=='1'
        if self.pure_prefill:
            self.prefill_workers=[[] for _ in range(40)]
        self.pack_routes=self.pure and os.getenv("PACK_ROUTES")=="1"
        push=os.getenv("TARGET_GATE_PUSH")=="1"
        if push:
            if self.symmetric:
                raise ValueError("Gate push needs full-K output stripes")
            self.gathered=[torch.empty(48,2304,device=d,dtype=torch.bfloat16) for d in self.devices]
            self.gate_maps=[]
        if self.expert_mode:
            self.expert_boxes=[torch.zeros(272,device=f"npu:{d}",dtype=torch.int32) for d in range(16)]
            self.expert_maps=[]
            self.expert_gates=gates
        self.chain_links=[]
        self.workers=[]
        self.split_workers={40:[]}
        self.leaders=[]
        for dev in self.devices:
            with torch.npu.device(dev):
                ptrs=[]
                for r in (0,4):
                    ptrs.extend(g[6*r:].data_ptr() for g in gates)
                    ptrs.append(self.output[6*r:,dev.index*640:].data_ptr())
                    ptrs.extend(box.data_ptr() for box in self.inbox)
                    ptrs.extend([idx[r*24:].data_ptr(),wt[r*12:].data_ptr(),x[r*5120:].data_ptr(),self.merged[r*5120:].data_ptr()]+[0]*3)
                if self.expert_mode:
                    d=dev.index
                    boxes=[b.data_ptr() for b in self.expert_boxes]
                    for r in (d,d+8):
                        loc=torch.device("npu",r)
                        team=torch.tensor([*boxes,self.expert_flags,gates[d].data_ptr()+320],
                                          dtype=torch.long,device=loc)
                        self.expert_maps.append(team)
                        ptrs[21]=team.data_ptr()
                        if r==d:
                            primary=ptrs[21]
                            continue
                        # No attention, HC or shared path on the auxiliary ranks.
                        with torch.npu.device(loc):
                            desc=ptrs.copy()
                            desc[8]+=320*4
                            desc[45]=4 if os.getenv("FP4_DOUBLE_UB")=="1" else 0
                            auxlinks=torch.tensor(desc,device=loc,dtype=torch.long)
                            tables=[[self.aux_shards[d,i][0].data_ptr()]*2 for i in range(40)]
                            meta=torch.tensor(tables,dtype=torch.long,device=loc)
                            buffers=[meta,torch.empty(18*8,576,device=loc,dtype=torch.float32),
                                     torch.empty(18,64,5120,device=loc,dtype=torch.bfloat16),
                                     e.lookup[dev].to(loc),e.luts[dev].to(loc),e.act[dev].to(loc),
                                     torch.empty(48,288,device=loc,dtype=torch.bfloat16),auxlinks]
                            self.workers.append((loc,e.spec.bind("fp4_chain",buffers,e.luts[dev].numel(),r,0,40)))
                            torch.npu.synchronize()
                    ptrs[21]=primary
                if hasattr(self,'qparts'):
                    ptrs[23]=self.qparts[dev][0].data_ptr()
                # The second packet ends at 44 (merged output for rows 3..5).
                # Only 45..47 are spare. Never alias output and control fields.
                assert len(ptrs)==48 and ptrs[44]==self.merged[20480:].data_ptr()
                if hasattr(self,'wo_parts'):
                    ptrs[46]=self.wo_parts[dev][0].data_ptr()
                if hasattr(self,'shared_parts'):
                    ptrs[47]=self.shared_parts[dev][0].data_ptr()
                if self.pure:
                    # Unused second half-descriptor slot. Keep FP32 strides even
                    # when sending only the low 1280 bytes of each rank stripe.
                    ptrs[45]=int(self.pack_routes)
                    ptrs[21]=self.partials[dev.index].data_ptr()
                    ptrs[22]=gates[dev.index].data_ptr()
                    ptrs.extend(t.data_ptr() for t in self.partials)
                if push:
                    # Store this rank's 288 contiguous channels at each consumer.
                    d=dev.index
                    targets=[self.gathered[(d+j)%8].data_ptr()+2*d*288 for j in range(8)]
                    mapping=torch.tensor([self.gathered[d].data_ptr(),*targets],device=dev,dtype=torch.long)
                    self.gate_maps.append(mapping)
                    ptrs[22]=mapping.data_ptr()
                if hasattr(self,"pv_desc"):
                    assert not self.pv_desc[dev].data_ptr()%64
                    ptrs[45]|=self.pv_desc[dev].data_ptr() | (2 if self.qk_shard else 0)
                links=torch.tensor(ptrs,device=dev,dtype=torch.long)
                if os.getenv("FP4_DOUBLE_UB")=="1":
                    links[45]=ptrs[45]|4
                self.chain_links.append((links,ptrs[46]))
                tables=[]
                for i in range(40):
                    table=self.shards[dev,i][0]
                    down=self.peer_table(dev,i) if self.symmetric else table
                    # Tag only the persistent target W13 table. No draft or W2 changes.
                    use_pairs=not self.pure and os.getenv("K7_W13_PAIR_LUT","1")=="1" and not self.expert_mode and not getattr(self,"no_pair_lut",False)
                    tables.append((table.data_ptr()|int(use_pairs),down.data_ptr()))
                lookup=e.lookup[dev]
                if use_pairs:
                    from .a3_fp4 import fp4_lookup
                    base=fp4_lookup()
                    ids=[0,*range(84,146),255]
                    offsets=torch.zeros(256,dtype=torch.int32)
                    offsets[ids]=torch.arange(64,dtype=torch.int32)*1024
                    pairs=base[:256].view(torch.bfloat16).float()[None,:]*base[256:][ids,None]
                    pairs=pairs.bfloat16().view(torch.float32).flatten()
                    lookup=torch.cat([base,offsets.view(torch.float32),pairs]).to(dev)
                print("W13 pair LUT",dev,use_pairs,flush=True)
                meta=torch.tensor(tables,device=dev,dtype=torch.long)
                args=[torch.empty(18*8,576,device=dev,dtype=torch.float32),
                      torch.empty(18,64,5120,device=dev,dtype=torch.bfloat16),lookup,
                      e.luts[dev],e.act[dev],gates[dev.index],links]
                params=(e.luts[dev].numel(),dev.index,int(self.symmetric))
                if dev.index:
                    self.workers.append((dev,e.spec.bind('fp4_chain',[meta,*args],*params,40)))
                    if getattr(self,'native8',False):
                        for w,group in self.split_workers.items():
                            group.append((dev,e.spec.bind('fp4_chain',[meta,*args],*params,w)))
                    if self.pure_prefill:
                        # Prefill computes Q separately, so peers must skip query_worker.
                        ptrs[23]=0
                        pre_args=[*args[:-1],torch.tensor(ptrs,device=dev,dtype=torch.long)]
                        self.chain_links.append((pre_args[-1],0))
                        for j,group in enumerate(self.prefill_workers):
                            group.append((dev,e.spec.bind('fp4_chain',[meta[j:],*pre_args],*params,1)))
                else:
                    self.leader_args=(e.spec,meta,args,params)
                    self.leaders=[e.spec.bind('fp4_chain',[meta[i:],*args],*params,1) for i in range(40)]

    def start_workers(self):
        for dev,launch in self.workers:
            with torch.npu.device(dev):
                launch()

    def begin_program(self,program):
        self.program=program
        self.rows=[[0]*72 for _ in range(len(program))]
        self.en_count=0
        self.en_scratch=None
        self.direct_launch=None
        self.pending=[]
        self.lengths=[]

    def flush_program(self):
        if not getattr(self,'pending',None): return
        spec,_,_,(size,_,peer)=self.leader_args
        i,buffers,params,mode=self.pending[0]
        count=len(self.pending)
        launch=spec.bind('fp4_transition_project6',[*buffers,self.program[i+1:]],count,*params,size,peer,mode)
        if count==41 and self.en_count==2:
            self.direct_launch=launch
            if getattr(self,'native8',False):
                self.split_leaders={n:spec.bind('fp4_transition_project6',[*buffers,self.program[i+1:]],n,*params,size,peer,mode) for n in (41,)}
        launch()
        self.lengths.append(count)
        self.pending.clear()

    def boundary(self,i,packet,mixed,post,pre,next_w=None,shared=None,transition=None,mix=None,sink=False,hcrms=False,gates=False,project=None,rotate=False,slot=None,history=None,score_qk=False,bias=None,normalize=False,pv_work=None,fold=None,compress=(),engram=()):
        assert not sink or (mix and mix[3].numel()>=16*8*2592+128)
        assert not hcrms or mix is not None
        assert project is None or gates
        assert not gates or (hcrms and transition is not None)
        mode_args=(int(sink)+2*int(hcrms)+4*int(gates)+8*int(rotate),) if mix else ()
        spec,meta,args,(size,rank,peer)=self.leader_args
        assert mixed.shape==(1,8,4,5120) and post.numel()==pre.numel()==32
        assert mixed.dtype==post.dtype==pre.dtype==torch.float32
        if next_w is not None:
            assert next_w.is_contiguous() and next_w.shape==((24*20480+48,) if gates else (24,20480)) and next_w.dtype==torch.float32
        dst=mixed.new_empty(mixed.shape,dtype=torch.bfloat16)
        raw=dst.new_empty(1,8,5120)
        mode=2 if torch.is_tensor(shared) else int(shared is not None)
        loop=getattr(self,'program',None) is not None and fold is not None
        terminal=not loop and bool(getattr(self,'pending',None))
        if terminal:
            assert mode==2 and packet.data_ptr()==self.packet.data_ptr()
            assert self.pending[-1][0]+1==i and mix and (project or transition is None)
        if mode==2:
            assert shared.shape==(8,5120) and shared.dtype==torch.float32 and shared.is_contiguous()
            assert packet.numel()==41248
            sx,sw,sy=dst,raw,shared
            if packet.data_ptr()!=self.packet.data_ptr(): self.packet[:41248].copy_(packet)
        elif shared is None:
            sx,sw,sy=dst,raw,post
            self.packet.copy_(packet)
        else:
            sx,sw=shared
            assert sx.shape==(8,2304) and sw.shape==(5120,2304)
            assert sx.dtype==sw.dtype==torch.bfloat16 and packet.numel()==41248
            sy=post.new_empty(8,5120)
            self.packet[:41248].copy_(packet)
        if transition is not None:
            norm,qw=transition
            assert next_w is not None and norm.shape==(5120,) and norm.dtype==torch.float32
            assert qw.shape==(1792,5120) and qw.dtype==dst.dtype
            nx,qx=torch.empty_like(raw),torch.empty_like(raw)
            flat=mixed.new_empty(1,8,20480)
            proj=mixed.new_empty(1,8,24)
            tiles=mixed.new_empty(107,192)
            joint=mixed.new_empty(1,8,1792)
            extra=()
            outputs=()
            entry='fp4_transition_mix6' if mix else 'fp4_transition'
            if project is not None:
                pn,rope,wb=project
                assert pn.shape==(1792,) and rope.shape==(8,2,32) and wb.shape==(32768,1280)
                assert pn.dtype==rope.dtype==torch.float32 and wb.dtype==dst.dtype
                assert all(t.is_contiguous() for t in project)
                qr=dst.new_empty(1,8,1280)
                dynamic=getattr(self,'dynamic',False)
                kv=dst.new_empty(1,8,512) if dynamic or slot is None else slot
                assert kv.shape==(1,8,512) and kv.is_contiguous() and kv.dtype==dst.dtype and kv.device==dst.device
                q=mixed.new_empty(1,8,64,512)
                if loop and hasattr(self,'qparts'):
                    assert dynamic and rotate
                    qr,q=self.qr,self.query
                    if hasattr(self,"joint_x"):
                        assert self.joint_x.numel()==qx.numel() and self.joint_y.shape==joint.shape
                        qx,joint=self.joint_x,self.joint_y
                        if hasattr(self,"hc_flat"):
                            flat,tiles=self.hc_flat,self.hc_tiles
                rot=dst.new_empty(q.shape) if rotate else qr
                shape=0
                ring=memory=kv
                bank=q
                if history is not None:
                    ring,memory,end,ratio=history
                    # The resident cursor uses int32 positions. Its score and
                    # candidate workspaces cover the configured 80 Ki context.
                    # Standalone index6 has a separate 64 Ki launch limit.
                    assert rotate and slot is not None and ratio in (1,2,1024)
                    assert 8<=end<=(81920 if dynamic else 128)
                    assert ring.shape==(1,128,512) and memory.shape==(1,end//ratio if ratio!=1024 else 0,512)
                    assert all(t.is_contiguous() and t.dtype==kv.dtype for t in (ring,memory))
                    assert dynamic or ring[:,end-8:].data_ptr()==slot.data_ptr()
                    shape=(end&1023)+1024*ratio
                    bank=q.new_empty(8,640 if dynamic else end+end//ratio,512)
                    rot=torch.empty_like(q)
                score_qk=score_qk and bool(shape)
                scores=q.new_empty(8,64,(bank.size(1)+15)//16*16) if score_qk else q
                with_bias=score_qk and bias is not None
                logits=q.new_empty(8,64*(scores.size(2)+1)) if with_bias else q
                use_pv=with_bias and normalize and pv_work is not None
                index,bt=pv_work if use_pv else (q,q)
                pv=torch.empty_like(q) if use_pv else q
                if loop and hasattr(self,"pv_desc"):
                    assert use_pv and dynamic and logits.shape==self.pv_logits.shape
                    logits,pv=self.pv_logits,self.pv_result
                    if hasattr(self,"qk_tiles"):
                        assert all(a.shape==b.shape and a.dtype==b.dtype for a,b in zip((rot,bank,scores),self.qk_tiles))
                        rot,bank,scores=self.qk_tiles
                use_fold=use_pv and fold is not None
                route_gate=use_fold and len(fold)>=8
                select=use_fold and len(fold)==9
                tail=(q,)*15
                if use_fold:
                    assert len(fold) in (7,8,9) and bt.numel()>=8*(640 if dynamic else 256)*512 and sink and gates
                    fh,fx,fq=torch.empty_like(dst),torch.empty_like(nx),torch.empty_like(qx)
                    if loop:
                        assert select and mode==2
                        fq=self.packet[:40960].view(torch.bfloat16).view_as(fq)
                    fp=torch.empty_like(proj)
                    fy=self.shared_y if loop and getattr(self,"shared_y",None) is not None else q.new_empty(8,5120)
                    gl=q.new_empty(3216) if route_gate else q
                    tail=(*fold[:7],fh,fx,fq,fp,fy,fold[7] if route_gate else q,gl,fold[8] if select else q)
                mode_args=(shape,1024*int(select)+512*int(route_gate)+256*int(use_fold)+128*int(use_pv)+mode_args[0]+16*int(score_qk)+32*int(with_bias)+64*int(with_bias and normalize))
                extra=(pn,rope,qr,kv,wb,q,rot,ring,memory,bank,scores,bias if with_bias else q,logits,index,bt,pv,*tail)
                outputs=(qr,kv,q,rot,bank) if shape else (qr,kv,q,rot) if rotate else (qr,kv,q)
                if score_qk: outputs+= (scores,)
                if with_bias: outputs+=(logits,)
                if use_pv: outputs+=(pv,)
                if use_fold:
                    rest=(gl[:3072].view(8,384),) if route_gate else ()
                    if select: rest+=(gl[3072:3168].view(torch.long).view(8,6),gl[3168:].view(8,6))
                    outputs+=((fh,fx,fq,fp,fy,*rest),)
                entry='fp4_transition_project6'
            buffers=[meta[max(0,i):],*args,mixed,post,pre,dst,raw,next_w,sx,sw,sy,
                      norm,nx,qx,qw,joint,flat,tiles,mixed.new_empty(24,192),proj,*(mix or ()),*extra]
            if terminal:
                # Entering a KV producer. Stop after projection, before compression.
                assert not shape and rotate
                row=[t.data_ptr() for t in buffers[:37]]+[0]*35
                self.rows[i+1]=row
                self.pending.append((i,buffers,None,mode))
                self.flush_program()
            elif loop:
                assert len(buffers)==61 and all(t.is_contiguous() for t in buffers)
                params=(shape,mode_args[1]|2048)
                if self.pending:
                    assert self.pending[-1][0]+1==i and self.pending[-1][2][1]==params[1]
                    assert packet.data_ptr()==self.packet.data_ptr()
                self.rows[i+1]=[t.data_ptr() for t in buffers]+[shape,0,0]+[0]*8
                if engram:
                    kv,weight,*matrix=engram
                    assert kv.dtype==torch.bfloat16 and kv.is_contiguous()
                    assert weight.dtype==torch.float32 and weight.numel()==20480 and weight.is_contiguous()
                    if matrix:
                        w,=matrix
                        assert kv.numel()==8*6144 and w.shape==(25600,6144) and w.dtype==kv.dtype and w.is_contiguous()
                        if self.en_scratch is None:
                            self.en_scratch=weight.new_empty(2,8,25600)
                        # Two descriptors after the program have separate FP32 buffers for diagnostics.
                        slot=41+self.en_count
                        self.rows[slot][:3]=[kv.data_ptr(),w.data_ptr(),self.en_scratch[self.en_count].data_ptr()]
                        ptr=self.program[slot].data_ptr()|1
                        self.en_count+=1
                    else:
                        assert kv.numel()==204800
                        ptr=kv.data_ptr()
                    self.rows[i+1][70:72]=[ptr,weight.data_ptr()]
                if compress:
                    assert len(compress)==6 and all(t.is_contiguous() for t in compress)
                    self.rows[i+1][64:70]=[t.data_ptr() for t in compress]

                self.pending.append((i,buffers,params,mode))
            else:
                if project is not None:
                    buffers.append(meta)
                    mode_args=(1,*mode_args)
                spec.bind(entry,buffers,*mode_args,size,peer,mode)()
            return (dst,raw,nx,flat,proj,joint,*((tiles.view(-1)[:8].view(1,8,1),) if hcrms and not gates else ()),*outputs)
        if terminal:
            # Engram or vocabulary is next. Stop after residual and HC collapse.
            row=[0]*72
            row[:13]=[t.data_ptr() for t in (meta[i:],*args,mixed,post,pre,dst,raw)]
            row[16]=sy.data_ptr()
            row[26:30]=[t.data_ptr() for t in mix]
            self.rows[i+1]=row
            self.pending.append((i,None,None,mode))
            self.flush_program()
            return dst,raw
        spec.bind('fp4_boundary_mix6' if mix else 'fp4_boundary',[meta[i:],*args,mixed,post,pre,dst,raw,
                  next_w if next_w is not None else post,sx,sw,sy,*(mix or ())],*mode_args,size,peer,int(next_w is not None),mode)()
        return dst,raw

    def chain_layer(self,i,packet):
        self.packet.copy_(packet)
        self.leaders[i]()
        return self.merged.view(torch.bfloat16).view(8,5120).clone()

    def serial_rank_reference(self,e,i,x,ids,p,y):
        """Validation only. No grouping, persistent descriptors or peer reduce."""
        assert self.pure and self.symmetric
        rows=x.size(0)
        if rows>4:
            return torch.cat([self.serial_rank_reference(e,i,*part)
                              for part in zip(*(a.split(4) for a in (x,ids,p,y)))])
        assert 1<=rows<=4
        partials=[]
        for dev in self.devices:
            with torch.npu.device(dev):
                key=('ref',dev,rows)
                if key not in self.buffers:
                    self.buffers[key]=(x.new_empty(rows*6,5120,dtype=torch.float32,device=dev),
                        x.new_empty(rows*6,64,5120,device=dev),x.new_empty(rows*6,288,device=dev))
                out,tmp,mid=self.buffers[key]
                args=[ids.to(dev),self.shards[dev,i][0],x.to(dev),out,tmp,e.lookup[dev],
                      p.to(dev),e.luts[dev],e.act[dev],mid]
                e.spec.bind('fp4_tp',args,e.luts[dev].numel(),2,rows*6)()
                partials.append(out)
        for dev in self.devices:
            torch.npu.current_stream(dev).synchronize()
        total=partials[0].clone()
        for part in partials[1:]:
            total+=part.to(x.device)
        for route in total.bfloat16().view(rows,6,5120).unbind(1):
            y=y+route.float()
        return y

    def pure_prefill_layer(self,i,x,ids,p,y):
        # Match the eight-row decode packet and per-rank reduction order.
        n=x.size(0)
        assert 1<=n<=8
        fields=self.packet.split([40960,192,96,40960])
        for field,value,dtype in zip(fields,(x,ids,p,y),(torch.bfloat16,torch.long,torch.float32,torch.bfloat16)):
            dest=field.view(dtype).view(8,-1)
            dest[:n].copy_(value)
            if n<8:
                dest[n:].copy_(value[-1:])
        for dev,launch in self.prefill_workers[i]:
            with torch.npu.device(dev):
                launch()
        self.leaders[i]()
        return self.merged.view(torch.bfloat16).view(8,5120)[:n].clone()

    def run(self,e,i,x,ids,p,y):
        if getattr(self,'rank_reference',False):
            return self.serial_rank_reference(e,i,x,ids,p,y)
        rows=x.size(0)
        assert x.shape==(rows,5120) and x.dtype==torch.bfloat16
        assert ids.shape==p.shape==(rows,6) and ids.dtype==torch.long and p.dtype==torch.float32
        # The non-fabric backend issues two four-row fp4_tp calls for a full packet.
        limit=8
        if rows>limit:
            return torch.cat([self.run(e,i,*a) for a in zip(*(v.split(limit) for v in (x,ids,p,y)))])
        if self.remote: assert x.device==self.devices[0]
        if getattr(self,'pure_prefill',False):
            return self.pure_prefill_layer(i,x,ids,p,y)
        packet=torch.cat([t.contiguous().view(torch.int16).flatten() for t in (x,ids,p)])
        if self.wire:
            self.enable_peers()
            if rows not in self.results:
                self.results[rows]=x.new_empty(rows*6,5120,dtype=torch.float32)

        def stage(down,mid=None):
            outputs=[]
            for dev in self.devices:
                with torch.npu.device(dev):
                    key=(dev,rows)
                    if key not in self.buffers:
                        buf=torch.empty_like(packet,device=dev)
                        a,b,c=buf.split([rows*5120,rows*24,rows*12])
                        index=b.view(torch.long).view(rows,6)
                        prob=c.view(torch.float32).view(rows,6)
                        inputs=(a.view(torch.bfloat16).view(rows,5120),
                                x.new_empty(rows*6,2304,device=dev))
                        outputs_local=(x.new_empty(rows*6,288,device=dev),
                                       x.new_empty(rows*6,640,device=dev,dtype=torch.float32))
                        work=x.new_empty(24,64,5120,device=dev)
                        gate=x.new_empty(24,576,device=dev,dtype=torch.float32)
                        self.buffers[key]=(buf,index,prob,inputs,outputs_local,work,gate)
                    buf,index,prob,inputs,outputs_local,work,gate=self.buffers[key]
                    if down:
                        if not self.wire: inputs[1].copy_(mid,non_blocking=True)
                    elif not self.remote or dev.index==0:
                        buf.copy_(packet,non_blocking=True)
            if self.kernel:
                self.launch_fabric(e,i,rows)
                return self.results[rows].bfloat16()
            for dev in self.devices:
                with torch.npu.device(dev):
                    buf,index,prob,inputs,outputs_local,work,gate=self.buffers[dev,rows]
                    inp,out=inputs[down],outputs_local[down]
                    table=self.peer_table(dev,i) if down and self.symmetric else self.shards[dev,i][0]
                    call_key=(dev,rows,down,i)
                    if call_key not in self.calls:
                        calls=[]
                        for r in range(0,rows,4):
                            buffers=[index[r:],table,inp[6*r if down else r:],out[6*r:] if down else gate,
                                     work,e.lookup[dev],prob[r:],e.luts[dev],e.act[dev],out[6*r:]]
                            mode=3 if down and self.symmetric else int(down)
                            if down and self.wire:
                                mode=4+int(self.symmetric)
                                links=[self.buffers[src,rows][4][0][6*r:].data_ptr() for src in self.devices]
                                links.append(self.results[rows][6*r:,dev.index*640:].data_ptr())
                                buffers[-1]=torch.tensor(links,device=dev,dtype=torch.long)
                            calls.append(e.spec.bind('fp4_tp',buffers,e.luts[dev].numel(),mode,min(rows-r,4)*6))
                        self.calls[call_key]=calls
                    for launch in self.calls[call_key]:
                        launch()
                    if not self.wire: outputs.append(out.bfloat16() if down else out)
            if self.wire:
                # Consumers read immutable gate slices until all remote stores complete.
                for dev in self.devices:
                    torch.npu.current_stream(dev).synchronize()
                return self.results[rows].bfloat16() if down else None
            copies=[]
            for out in outputs:
                with torch.npu.device(out.device):
                    copies.append(out.to(x.device,non_blocking=True))
            return torch.cat(copies,1)
        mid=stage(False)
        parts=(mid if self.kernel else stage(True,mid)).view(rows,6,5120)
        for part in parts.unbind(1):
            y=y+part.float()
        return y


class VocabTP:
    """Four consecutive argmax lanes per rank, with the remainder on rank seven."""
    def __init__(self, head, mx=None):
        assert head.shape==(129280,5120) and head.dtype==torch.bfloat16
        self.mx=None
        if mx is None:
            self.weights=[w.to(f'npu:{i}',copy=True) for i,w in enumerate(head.split([16128]*7+[16384]))]
        else:
            assert mx.shape==head.shape and mx.dtype==head.dtype
            self.weights=[w.to(f'npu:{i}',copy=True) for i,w in enumerate(head.split(16160))]
            self.mx=[w.to(f'npu:{i}') for i,w in enumerate(mx.split(16160))]

    def verify_peer6(self,x,spec,tp,finish=None):
        """The leader publishes FP32 rows. Each rank writes its six best pairs."""
        native=isinstance(x,tuple)
        if native:
            h,pre,norm=x
            assert finish is not None and h.numel()==6*4*5120 and h.dtype==torch.bfloat16
            assert pre.numel()==24 and norm.numel()==5120 and pre.dtype==norm.dtype==torch.float32
            assert all(t.device.index==0 and t.is_contiguous() for t in x)
        else:
            assert x.shape==(1,6,5120) and x.dtype==torch.float32 and x.device.index==0
        if not hasattr(self,'peer_calls'):
            tp.enable_peers()
            if not tp.inbox:
                tp.inbox=[torch.zeros(144,dtype=torch.int32).to(d) for d in tp.devices]
            self.source=h.new_empty((1,6,5120),dtype=torch.float32) if native else torch.empty_like(x)
            self.gathered=self.source.new_empty(6,8,8)
            devices=bookend_devices("verify")
            boxes=tp.inbox
            if devices[4]!=4:
                # Auxiliary workers reach the fence before Target finishes.
                # They must not publish epochs into Target's live inbox.
                boxes=tp.verify_inbox=[torch.zeros(144,dtype=torch.int32,device=f"npu:{d}") for d in devices]
            ptrs=[self.source.data_ptr(),self.gathered.data_ptr(),int(os.getenv("VERIFY_X_PIPE")=="1")]+[0]*6+[b.data_ptr() for b in boxes]
            self.verify_links={}
            self.peer_calls=[]
            for rank in (1,2,3,4,5,6,7,0):
                dev=torch.device("npu",devices[rank])
                with torch.npu.device(dev):
                    w=self.weights[rank].to(dev)
                    mx=self.mx[rank].to(dev)
                    loc=torch.tensor(ptrs,device=w.device,dtype=torch.long)
                    self.verify_links[rank]=loc
                    q=w.new_empty(6,5120)
                    work=[w.new_empty(*shape,dtype=torch.float32) for shape in ((32,6,512),(32,24),(6,4,8))]
                    args=[w,mx,q,*work,loc]
                    if rank==0:self.leader_verify=args
                    self.peer_calls.append((w.device,spec.bind('verify_peer6',args,rank)))
        if finish is not None:
            buffers,params,*seed_desc=finish
            # Validate arguments before any worker enters a blocking fence.
            entry='verify_input6' if native else 'verify_finish6'
            if seed_desc:
                assert native and len(seed_desc)==1
                entry='verify_all6'
            leader=spec.bind(entry,self.leader_verify+buffers+(list(x) if native else [])+seed_desc,*params)
            if seed_desc: self.finish_op=leader
        if not native:self.source.copy_(x)
        for dev,launch in self.peer_calls:
            with torch.npu.device(dev):
                (leader if finish is not None and dev.index==0 else launch)()
        return self.gathered

    def verify6(self,x,spec):
        assert x.shape==(1,6,5120) and x.dtype==torch.float32 and x.is_contiguous()
        inputs=[x.to(w.device,non_blocking=True) for w in self.weights]
        outputs=[]
        for rank,(v,w,mx) in enumerate(zip(inputs,self.weights,self.mx)):
            with torch.npu.device(w.device):
                q=torch.empty_like(v,dtype=w.dtype)
                scores=v.new_empty(32,6,512)
                cand=v.new_empty(32,24)
                partial=v.new_empty(6,4,8)
                spec.bind('verify_rank6',[v,w,mx,q,scores,cand,partial],rank)()
                outputs.append(partial)
        return torch.cat([o.to(x.device,non_blocking=True) for o in outputs],1)

    def __call__(self,x,spec=None):
        if spec is not None:
            assert x.shape==(1,6,5120)
        inputs=[x.to(w.device,non_blocking=True) for w in self.weights]
        outputs=[]
        for rank,(v,w) in enumerate(zip(inputs,self.weights)):
            with torch.npu.device(w.device):
                scores=torch.nn.functional.linear(v,w)
                if spec is None:
                    outputs.append(scores)
                else:
                    partial=scores.new_empty(6,4,8,dtype=torch.float32)
                    spec.bind('vocab_rank',[scores,partial],rank)()
                    outputs.append(partial)
        return torch.cat([o.to(x.device,non_blocking=True) for o in outputs],-1 if spec is None else 1)
