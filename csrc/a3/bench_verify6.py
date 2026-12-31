"""A3 K=5 six-row validation against single-token greedy, then timed repeats."""
from engine import a3_stream as engine
from engine.a3_stream import generate
import torch,os,time
def check_state(m,args):
    """Compare every live KV slot after each accepted block. Exclude from timing."""
    original=m.forward
    verify=m.verify
    if os.getenv("CHECK_ENGRAM")=="1":
        serial_hash=m.hashes
        hash_ref={}
        def record_hash(x):
            result=serial_hash(x)
            if not args.dspark and x.size(1)==1:
                hash_ref[m.probe_position]=result.clone()
            return result
        m.hashes=record_hash
    history=m.rings.new_empty(40,1,m.cfg.max_seq_len,512)
    sources=((2,2),(8,2),(14,2),(20,1))
    keys={i:torch.empty_like(m.index_keys[i]) for i,r in sources if m.cfg.max_seq_len//r>512}
    mem={i:torch.empty_like(m.state[i][1]) for i,_ in sources}

    def forward(x,pos,*a,**kw):
        if pos==0 and not args.dspark and os.getenv("CHECK_ENGRAM")=="1": hash_ref.clear()
        m.probe_position=pos
        y=original(x,pos,*a,**kw)
        if not args.dspark:
            end=pos+x.size(1)
            for i,r in sources:
                if i in keys: keys[i][:,pos//r:end//r].copy_(m.index_keys[i][:,pos//r:end//r])
                mem[i][:,pos//r:end//r].copy_(m.state[i][1][:,pos//r:end//r])
            for j in range(max(pos,end-128),end):
                history[:,:,j].copy_(m.rings[:,:,j%128])
        return y

    def compare_step(block,pos,*a,**kw):
        y=verify(block,pos,*a,**kw)
        end=pos+len(y)
        if os.getenv("CHECK_TAIL_TP8")=="1":
            assert len(m.tail_storage)==8, "TP8 tail must be active"
            hx,logits,ids=m.step_buffers[3:6]
            scratch=m.step_buffers[7]
            ref=torch.empty_like(ids)
            m.spec.bind("tail_reference",[logits,m.markov.embed,m.markov.head,
                          scratch,ref,hx,m.draft_head_mx],int(ids[0]))()
            torch.testing.assert_close(ids,ref,rtol=0,atol=0)
            expected=logits.cpu().transpose(0,1).reshape(5,-1)[:,:129280]
            parts=[]
            for rank,storage in enumerate(m.tail_storage):
                scores,x,proposals=storage[6:]
                if rank:
                    torch.testing.assert_close(proposals[1:].cpu(),ref[1:].cpu(),atol=0,rtol=0)
                    torch.testing.assert_close(x.cpu().view_as(hx),hx.cpu(),atol=0,rtol=0)
                for bid,tile in enumerate(scores.cpu().view(18,5,960)):
                    parts.append(tile[:,:960 if not rank and bid<4 else 896])
            torch.testing.assert_close(torch.cat(parts,1),expected,atol=0,rtol=0)
            if hasattr(m,"tail_ticks"):
                dt=m.tail_ticks.cpu().diff()
                assert dt.min()>=0 and dt.sum()>0, dt
                print("tail lane ticks",pos,*dt.tolist(),flush=True)
            print("TP8 tail exact",pos,flush=True)
        if hasattr(m,"inspect_rows"):
            hashes,result=m.inspect_rows
            ids=hashes.cpu()
            for r in range(len(y)):
                if pos+r not in hash_ref: raise AssertionError(("missing hash",pos+r))
                torch.testing.assert_close(ids[:,r:r+1],hash_ref[pos+r],atol=0,rtol=0)
            for j,i in enumerate(m.cfg.engram_layer_ids):
                ref=m.plan40.layer(i)[4].local_lookup(ids[...,j,:])
                actual=result[j].cpu()
                if os.getenv("ENGRAM_WKV6")=="1":
                    w=m.plan40.layer(i)[4].wkv
                    kv=torch.cat([torch.nn.functional.linear(x,w) for x in result[j].split(1,1)],1)
                    torch.testing.assert_close(kv.view(6,25600),m.plan40.chain.en_scratch[j].bfloat16(),atol=0,rtol=0)
                if not torch.equal(ref,actual):
                    b,r,k=(actual!=ref).nonzero()[0].tolist()
                    raise AssertionError(("lookup",i,r,k,ids[b,r,j,k//256].item(),actual[b,r,k],ref[b,r,k]))
        expected=history[:,:,max(0,end-128):end]
        if end>128:
            expected=expected.roll(end%128,2)
        def exact(name,actual,reference):
            diff=actual!=reference
            if diff.any():
                idx=diff.nonzero()[0].tolist()
                raise AssertionError(f"{name} end={end} first={idx} count={diff.sum().item()}")
        runner=getattr(m,"draft_runner",None)
        if runner and runner.verify_seed_all:
            from engine.backbone import _rmsnorm,_rotate
            import torch.nn.functional as F
            assert runner.pending_seed==(pos,len(y))
            s=m.taps[:,:len(y)]
            raw=F.linear(s,runner.stages[0]["main_proj.weight"])
            exact("seed projection",runner.seed_buffers[1][:len(y)].bfloat16(),raw[0])
            main=m.quant(_rmsnorm(raw,runner.seed_scale,m.cfg.norm_eps))
            exact("seed norm",runner.seed_buffers[3][:len(y)],main[0])
            joint=F.linear(main,runner.seed_wkv).unflatten(-1,(3,512))
            kv=m.quant(_rotate(_rmsnorm(joint,runner.seed_norm,m.cfg.norm_eps),m.shared["rope",False][pos:end]))
            exact("accepted seed KV",runner.history[:,pos:end] if runner.seed_append else runner.seed_buffers[-1][:,:len(y)],kv)
        exact("ring",m.rings[:,:,:min(128,end)],expected)
        if os.getenv("TRACE_KV")=="1":
            from replay_k5 import kv_digest
            print("kv sha256",pos,len(y),*kv_digest(m.rings,pos,len(y)),flush=True)
        for i,r in sources:
            if i in keys: exact(f"index L{i}",m.index_keys[i][:,:end//r],keys[i][:,:end//r])
            exact(f"cache L{i}",m.state[i][1][:,:end//r],mem[i][:,:end//r])
        if hasattr(getattr(m,"plan40",None),"clock_ticks"):
            t=m.plan40.clock_ticks.cpu()
            # Transition 40 ends the stack. It has no next attention, so
            # mixed.asc never enters qw/wa to write timestamps 2..5.
            assert t.shape==(41,8) and (t[:40]>0).all(), (t<=0).nonzero()[:8]
            assert (t[40,2:6]==0).all() and (t[40,[0,1,6,7]]>0).all(), t[40]
            t[40,2:6]=t[40,1].item()
            dt=t.diff(dim=1)
            assert dt.min()>=0 and dt.sum()>0, (dt<0).nonzero()[:8]
            print("target lane ticks",pos,*dt.sum(0).tolist(),flush=True)
            probe=m.plan40.moe_ticks.cpu()
            bounds=torch.cat((t[1:,0:1],probe,t[1:,1:2]),dim=1)
            parts=bounds.diff(dim=1)
            assert (probe>0).all() and (parts>=0).all(), (parts<0).nonzero()[:8]
            print("expert lane ticks",pos,*parts.sum(0).tolist(),flush=True)
        print("state verified through",end,flush=True)
        return y

    m.forward=forward
    m.verify=compare_step

def repetitions(m):
    repeats=int(os.getenv("REPEATS","3"))
    if os.getenv("TARGET_MATRIX")=="expert":
        tp=m.resident.tp
        assert repeats==5 and tp.expert_flags==3 and os.getenv("CHECK_STATE")=="1"
        assert os.getenv("QUERY_PIPE")=="1"
        yield -1
        for name,flags in (("full",3),("sio",7),("publish",23),("warm",31),
                           ("down",30),("gate",29),("repeat",3)):
            if name!="full":
                for r in range(16): torch.npu.synchronize(r)
                for team in tp.expert_maps:
                    team[16]=flags
                    torch.npu.synchronize(team.device)
                for dev in tp.devices:
                    desc=tp.qparts[dev][0]
                    bits=int(desc[42].item())
                    assert (bits&79)==77
                    desc[42]=(bits&~128) | (128 if flags&8 else 0)
                    torch.npu.synchronize(dev)
            print("target variant",name,flush=True)
            yield from range(repeats+1)
        return
    if os.getenv("TARGET_MATRIX")=="workspace":
        tp=m.resident.tp
        assert repeats==5 and os.getenv("CHECK_STATE")=="1"
        yield -1
        variants=[("control",40),("alias",1),("repeat",40)]
        pipeline=os.getenv("SWEEP_QUERY")=="1"
        if pipeline:
            assert os.getenv("QUERY_PIPE")!="1"
            variants.extend([("query",40),("both",1)])
        for name,width in variants:
            if name!="control":
                for dev in tp.devices: torch.npu.synchronize(dev)
                program,original=tp.workspace_test
                if name=="query":
                    for dev in tp.devices:
                        desc=tp.qparts[dev][0]
                        desc[42]=int(desc[42].item())|64
                        torch.npu.synchronize(dev)
                table=program.cpu()
                for i in range(40):
                    table[i,22:24]=torch.tensor(original[i%width],dtype=torch.long)
                program.copy_(table)
                torch.npu.synchronize(program.device)
            print("target variant",name,flush=True)
            yield from range(repeats+1)
        return
    if os.getenv("TARGET_MATRIX") in ("1","attention","stages"):
        # Keep the captured addresses fixed. Only change the device-side
        # schedule between complete checked replays of the same prefix.
        tp=m.resident.tp
        stages=os.getenv("TARGET_MATRIX")=="stages"
        assert not tp.symmetric and (stages or (tp.shared_y is not None and hasattr(tp,"hc_inputs")))
        attention=os.getenv("TARGET_MATRIX")=="attention"
        assert not tp.pure and not hasattr(tp,"gate_maps")
        assert hasattr(tp,"pv_desc")==attention and (not attention or tp.qk_shard)
        assert repeats==5 and os.getenv("CHECK_STATE")=="1"
        yield -1
        # qflags: joint, distributed HC, panel prefetch, paired merge
        schedules=(
                ("control",13,0,False),("fp4",13,4,False),
                ("hc",15,0,False),("w2",13,0,True),
                ("w2pipe",29,0,False),("hc2",45,0,False),
                ("combined",61,4,False),("unpaired",5,0,False),("cold",1,0,False),
                ("repeat",13,0,False))
        if attention:
            schedules=[(name,13,0,False) for name in ("control","pv","qkpv","repeat")]
        if stages:
            schedules=[(name,13,0,False) for name in
                       ("control","draft","tail","verify","embed","repeat")]
            schedules.insert(1,("combined",61,4,False))
            local=[x.to("npu:0") for x in m.embed_shards]
            owners=m.embed_owners.clone()
            near=owners.new_tensor([x.data_ptr() for x in local])
        for name,qflags,double,shared in schedules:
            for dev in tp.devices:
                torch.npu.synchronize(dev)
            for dev,(links,_) in zip(tp.devices,tp.chain_links):
                with torch.npu.device(dev):
                    flags=double
                    if name in ("pv","qkpv"):
                        flags|=tp.pv_desc[dev].data_ptr() | (2 if name=="qkpv" else 0)
                    links[45]=flags
                    tp.qparts[dev][0][42]=qflags
                    if not stages:
                        tp.shared_parts[dev][0][81]=tp.shared_y.data_ptr() if shared else 0
                    elif name!="control":
                        r=dev.index
                        m.draft_runner.peer_links[r][3]=int(name=="draft")
                        m.tail_links[r][8]=int(name=="tail")
                        m.vocab_tp.verify_links[r][2]=int(name=="verify")
            if stages:
                m.embed_owners.copy_(near if name=="embed" else owners)
            for dev in tp.devices:
                torch.npu.synchronize(dev)
            print("target variant",name,flush=True)
            yield from range(repeats+1)
        return
    if os.getenv("FUSION_VARIANTS")=="1":
        tp=m.resident.tp
        assert not tp.pure and hasattr(tp,"shared_parts")
        from engine.a3_draft import DraftChain
        if not hasattr(m,'draft_runner'):
            m.draft_runner=DraftChain(m)
        runner=m.draft_runner
        print("variant reference",flush=True)
        yield -1
        modes=["wo","gate"]
        if tp.shared_y is not None:
            modes.append("down")
        if os.getenv("DRAFT_QKV5")=="1":
            modes.append("qkv")
        if os.getenv("DRAFT_PROJECT5")=="1":
            modes.append("project")
        if os.getenv("DRAFT_BANK5")=="1":
            modes.append("bank")
        if os.getenv("DRAFT_HC5")=="1":
            modes.append("hc")
        if os.getenv("DRAFT_SCORE5")=="1":
            modes.append("score")
            modes=["bank","hc","score"] if "hc" in modes else ["bank","score"]
        if os.getenv("DRAFT_PV5")=="1":
            modes=["hc","score","pv"] if "hc" in modes else ["bank","score","pv"]
        if os.getenv("DRAFT_OUT5")=="1":
            assert os.getenv("DRAFT_HC5")=="1"
            modes=["hc","score","pv","out"]
        if os.getenv("DRAFT_SPAN5")=="1":
            modes=["out","span"]
        if os.getenv("DRAFT_SHARED5")=="1":
            modes=["span","shared"]
        if os.getenv("DRAFT_ROUTE5")=="1":
            modes=["shared","route"]
        if os.getenv("DRAFT_LAYER5")=="1":
            modes=["route","layer"]
        if os.getenv("DRAFT_CHAIN5")=="1":
            modes=["route","layer","chain"]
        if os.getenv("DRAFT_LIVE5")=="1":
            modes=["route","layer","chain","live"]
            if os.getenv("SEED_KV6")=="1":
                modes.append("kv")
            if os.getenv("SEED_NORM6")=="1":
                modes=["kv","norm"]
            if os.getenv("SEED_ALL6")=="1":
                modes=["kv","norm","all"]
            if os.getenv("VERIFY_SEED_ALL6")=="1":
                modes=["kv","norm","all","verify"]
            if os.getenv("SEED_APPEND6")=="1":
                modes=["verify","append"]
                if os.getenv("STEP_AB")=="1":
                    modes=["append","reuse"]
                elif os.getenv("ALL_TP8")=="1":
                    assert hasattr(tp,"pv_desc") and tp.qk_shard and tp.shared_y is not None
                    assert runner.peer_routes and os.getenv("TARGET_HC_TP8")=="1"
                    modes=["append","all8"]
                elif os.getenv("FP4_DOUBLE_UB")=="1":
                    assert not hasattr(tp,"pv_desc")
                    modes=["append","ub2"]
                elif os.getenv("TARGET_PV_TP8")=="1":
                    modes=["append","striped","qk8"]
                elif os.getenv("WO_B_TP8")=="1":
                    modes=["append","wob"]
                    if os.getenv("JOINT_TP8")=="1":
                        modes.append("joint")
                        if os.getenv("TARGET_HC_TP8")=="1":
                            modes=["joint","hc8"]
                        elif os.getenv("DRAFT_OUTPUT_TP8")=="1":
                            modes.extend(("dq","dwo"))
                            if os.getenv("DRAFT_SHARED_TP8")=="1":
                                modes=["dff","dr8"] if runner.peer_routes else ["dwo","dff"]
        if os.getenv("PREFETCH_TP8")=="1":
            assert modes==["dff","dr8"]
            modes=["dr8","early","paired"]
        for variant_name in modes:
            name="dr8" if variant_name in ("early","paired") else variant_name
            for dev in tp.devices:
                torch.npu.synchronize(dev)
            for links,_ in tp.chain_links:
                with torch.npu.device(links.device):
                    desc=tp.shared_parts[links.device][0]
                    links[47]=0 if name=="wo" else desc.data_ptr()
                    if os.getenv("WO_B_TP8")=="1":
                        tp.wo_parts[links.device][0][41]=int(name in ("wob","joint","dq","dwo","dff","dr8","hc8","all8"))
                    if hasattr(tp,"joint_x"):
                        tp.qparts[links.device][0][42]=3 if name in ("hc8","all8") else int(name in ("joint","dq","dwo","dff","dr8","hc8","all8"))
                        if variant_name in ("early","paired"):
                            tp.qparts[links.device][0][42]=5 if variant_name=="early" else 13
                    if hasattr(tp,"pv_desc") or os.getenv("FP4_DOUBLE_UB")=="1":
                        flags=int(tp.pure and tp.pack_routes)
                        if name=="ub2" or (name=="all8" and os.getenv("FP4_DOUBLE_UB")=="1"):
                            flags|=4
                        if name in ("striped","qk8","all8"):
                            flags|=tp.pv_desc[links.device].data_ptr()
                            if name!="striped":
                                flags|=2
                        links[45]=flags
                    if tp.shared_y is not None:
                        desc[81]=0 if name in ("wo","gate") or ("all8" in modes and name=="append") else tp.shared_y.data_ptr()
            for dev in tp.devices:
                torch.npu.synchronize(dev)
            if hasattr(runner,"peer_links"):
                runner.peer_q=name in ("dq","dwo","dff","dr8","all8")
                for loc in runner.peer_links:
                    with torch.npu.device(loc.device):
                        loc[0]=int(name in ("dwo","dff","dr8","all8"))
                        loc[1]=int(name in ("dff","dr8","all8"))
                        loc[2]=int(name in ("dr8","all8"))
            runner.graphs.clear()
            runner.native_qkv=name=="qkv"
            runner.pending_seed=None
            if "reuse" in modes:
                m.reuse_step=name=="reuse"
            runner.seed_append=name in ("append","reuse","ub2","striped","qk8","wob","joint","dq","dwo","dff","dr8","hc8","all8")
            runner.verify_seed_all=runner.seed_append or name=="verify"
            runner.native_seed_all=runner.verify_seed_all or name=="all"
            runner.native_seed_norm=runner.native_seed_all or name=="norm"
            runner.native_seed_kv=runner.native_seed_norm or name=="kv"
            runner.native_live=runner.native_seed_kv or name=="live"
            runner.native_chain=runner.native_live or name=="chain"
            runner.native_layer=runner.native_chain or name=="layer"
            runner.native_route=runner.native_layer or name=="route"
            runner.native_shared=runner.native_route or name=="shared"
            runner.native_span=runner.native_shared or name=="span"
            runner.native_out=runner.native_span or name=="out"
            runner.native_pv=name=="pv" or runner.native_out
            runner.native_score=name=="score" or runner.native_pv
            runner.native_hc=runner.native_out or (name in ("hc","score","pv") and "hc" in modes)
            runner.native_bank=name=="bank" or runner.native_score or (runner.native_hc and ("bank" in modes or "score" in modes))
            runner.native_project=name=="project" or runner.native_bank
            print("variant",variant_name,flush=True)
            yield from range(repeats+1)
        return
    if os.getenv("TP_VARIANTS")!="1":
        yield from range(-1,repeats+1)
        return
    tp=m.resident.tp
    assert hasattr(tp,"wo_parts") and (not tp.pure or tp.pack_routes)
    print("variant reference",flush=True)
    yield -1
    modes=[("base",0,False)]
    if tp.pure:
        modes.append(("packed",1,False))
    modes.append(("sharded",int(tp.pure),True))
    for name,packed,sharded in modes:
        # Graphs and bound kernels share stable device descriptor addresses.
        for dev in tp.devices:
            torch.npu.synchronize(dev)
        for links,addr in tp.chain_links:
            with torch.npu.device(links.device):
                links[46]=addr if sharded else 0
                links[45]=packed
        for dev in tp.devices:
            torch.npu.synchronize(dev)
        print("variant",name,flush=True)
        yield from range(repeats+1)

def cache_prefix(original):
    """Reuse a single chunked prefill for the same prompt in serial and K5."""
    saved=None
    def prefill(m,ids,chunk):
        nonlocal saved
        if saved is None:
            token=original(m,ids,chunk)
            saved=(tuple(ids),token,m.rings.clone(),m.bank.clone(),m.hash.history.clone(),
                   m.taps[:,-m.cfg.window_size:].clone(),
                   {i:t.clone() for i,(_,_,t) in m.state.items() if t is not None})
        else:
            prefix,token,rings,bank,hist,taps,tails=saved
            assert tuple(ids)==prefix
            m.rings.copy_(rings)
            m.bank.copy_(bank)
            m.hash.history.copy_(hist)
            m.taps=taps.clone()
            for i,t in tails.items():
                m.state[i]=(*m.state[i][:2],t.clone())
        return token
    return prefill

def compare(m,args,ids):
    assert args.dspark and args.draft_cache and not args.serial_verify and args.draft_width==5
    if os.getenv("CHECK_RANK_REFERENCE")=="1":
        assert args.pure_tp8
        print("Diagnostic greedy reference uses independent per-rank K=288 products, not full K")
        m.resident.tp.rank_reference=True
    prompts=[args.prompt,'The capital of France is','def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return']
    if os.getenv("WRAP_ONLY")=="1":
        prompts=[" test"*120]
        length=len(m.tok.encode('<｜begin▁of▁sentence｜>'+prompts[0]).ids)
        assert length<128<length+args.tokens-1
        print("wrap prompt length",length,flush=True)
    if os.getenv("INDEX_PROMPT"):
        prompts=[' test'*(int(os.environ['INDEX_PROMPT'])-1)]
    if os.getenv("CODE_CONTEXT"): prompts=["code context"]
    if os.getenv("EXTRA"):prompts.append(os.environ["EXTRA"])
    if os.getenv("CODE_ONLY")=="1": prompts=prompts[2:3]
    if os.getenv("CHECK_STATE")=="1":
        regular=m.forward,m.verify
        check_state(m,args)
        checked=m.forward,m.verify
    if os.getenv("CHECK_FP32_HEAD")=="1":
        # Independent full vocabulary oracle. Never used by the six-row kernel.
        assert args.verifier_mx
        torch.npu.matmul.allow_hf32=False
        weights=[w.float() for w in m.vocab_tp.weights]
        def full_head(z,pos):
            logits=torch.cat([torch.nn.functional.linear(z.to(w.device),w).to(z.device) for w in weights],-1)
            gold=logits.argmax(-1).cpu()
            if os.getenv("TRACE_HEAD")=="1":
                old=m.vocab_tp(z.bfloat16())
                legacy=old.float().argmax(-1)
                if legacy.item()!=gold.item():
                    pair=[legacy.item(),gold.item()]
                    print("head divergence",pos,pair,"bf16",old[0,0,pair].tolist(),"fp32",logits[0,0,pair].tolist())
            return gold
        m.audit_head=full_head
    if os.getenv('CHECK_EMBED')=='1':
        assert args.embed_tp8
        start,chain=m.draft_start,m.chain5_input
        def check_rows(h,rows):
            ref=m.top['embed.weight'][rows].view(1,len(rows),1,5120)
            assert torch.equal(h.cpu(),ref.expand_as(h))
        boundaries=[rank*16160+end for rank in range(8) for end in (0,16159)]
        def check_start(anchor,*a,**kw):
            # Journal backup and RoPE reads have no effects on live KV. The
            # real anchor immediately overwrites the temporary journal.
            if boundaries:
                for token in boundaries:
                    test=start(token,*a,**kw)
                    check_rows(test[0],[token]+[m.cfg.dspark_noise_token_id]*4)
                print('exact embedding endpoints',boundaries,flush=True)
                boundaries.clear()
            out=start(anchor,*a,**kw)
            check_rows(out[0],[anchor]+[m.cfg.dspark_noise_token_id]*4)
            return out
        def check_chain(anchor,logits,block,*a,**kw):
            out=chain(anchor,logits,block,*a,**kw)
            check_rows(out[0],block.tolist())
            return out
    def install_peer_check(runner):
        layers=runner.layers
        def snapshot():
            out={}
            for stage,row in enumerate(runner.chain_buffers):
                for name,tensor in (("query",row[10]),("wo",row[25]),("shared",row[52]),
                                    ("route",row[47][640:670].view(torch.int64)),
                                    ("weight",row[47][672:687]),("mid",row[58]),
                                    ("down",row[55]),("ffn",row[59])):
                    out[stage,name]=tensor.clone()
            return out
        def checked_layers(*inputs):
            if rep or not runner.peer_q:
                return layers(*inputs)
            runner.peer_q=False
            try:
                layers(*inputs)
                expected=snapshot()
            finally:
                runner.peer_q=True
            out=layers(*inputs)
            for key,value in snapshot().items():
                if not torch.equal(value,expected[key]):
                    raise AssertionError(("draft peer",key,(value!=expected[key]).sum().item()))
            return out
        runner.layers=checked_layers
    times=[]
    if os.getenv("PROFILE_DRAFT")=="1":
        draft=m.draft
        def timed(*a,**kw):
            t=time.monotonic()
            out=draft(*a,**kw)
            times.append((time.monotonic()-t)*1000)
            return out
        m.draft=timed
    original_prefill=engine.prefill_chunks
    for prompt in prompts:
        if os.getenv("CACHE_PREFIX")=="1":
            engine.prefill_chunks=cache_prefix(original_prefill)
        ids=m.tok.encode('<｜begin▁of▁sentence｜>'+prompt).ids
        if os.getenv("CODE_CONTEXT"):
            from replay_k5 import prompt as code_ids
            ids=code_ids(m.tok,int(os.environ["CODE_CONTEXT"]),os.getenv("K5_PROMPT_IDS"))
            print("code prefix length",len(ids))
        assert len(ids)+args.tokens<=m.cfg.max_seq_len
        for rep in repetitions(m):
            runner=getattr(m,"draft_runner",None)
            if (rep==0 and not m.resident.draft_sharded and getattr(runner,"peer_q",False) and os.getenv("CHECK_STATE")=="1"
                    and "layers" not in vars(runner)):
                install_peer_check(runner)
            print('case',rep,repr(prompt))
            m.hash.history.fill_(m.hash.pad)
            m.rings.zero_()
            m.bank.zero_()
            for i,(r,kv,_) in m.state.items():m.state[i]=(r,kv,None)
            if os.getenv('CHECK_STATE')=='1':
                m.forward,m.verify=checked if rep<=0 else regular
            # State probes need live KV before the next round mutates the ring.
            m.inspect_step=rep<=0
            plan=getattr(m,"plan40",None)
            if hasattr(m,"tail_ticks"):
                m.tail_links[0][19]=m.tail_ticks.data_ptr() if rep==0 else 0
            if hasattr(plan,"clock_ticks"):
                # Production timings must exclude the seven clock intervals.
                plan.programs[-1][40,63]=(plan.clock_ticks.data_ptr()|1) if rep==0 else 0
            args.dspark=rep>=0
            if os.getenv("CHECK_RANK_REFERENCE")=="1":
                m.resident.tp.rank_reference=rep<0 or not getattr(m.resident.tp,"pure_prefill",False)
            times.clear()
            if rep==0 and os.getenv('CHECK_EMBED')=='1':
                m.draft_start,m.chain5_input=check_start,check_chain
                try:
                    got=generate(m,args,ids)
                finally:
                    m.draft_start,m.chain5_input=start,chain
                print('exact Draft and Target embedding rows',repr(prompt))
            else:
                got=generate(m,args,ids)
            if hasattr(m,"tail_storage"):
                stamps=[row[1][128:137].tolist() for row in m.tail_storage]
                assert all(s[8]==0 and s[0]==stamps[0][0] for s in stamps),stamps
            if hasattr(m.resident.tp,"verify_inbox"):
                stamps=[box[128:137].tolist() for box in m.resident.tp.verify_inbox]
                assert all(s[8]==0 and s[0]==stamps[0][0] for s in stamps),stamps
            if args.kernel_tp8: m.resident.tp.assert_healthy()
            if rep>=0 and args.kernel_tp8 and m.resident.tp.expert_mode:
                assert m.resident.tp.expert_boxes[0][256].item()>0
            runner=getattr(m,"draft_runner",None)
            if getattr(runner,"peer_q",False) and rep>=0:
                stamps=[box[128:137].tolist() for box in runner.peer_boxes]
                assert all(s[8]==0 and s[0]==stamps[0][0] for s in stamps),stamps
            if times:print("profile draft host ms/step",round(sum(times)/len(times),3),"steps",len(times))
            if rep<0:ref=got
            else:
                if got!=ref:
                    print("mismatch",next((i for i,(a,b) in enumerate(zip(got,ref)) if a!=b),min(len(got),len(ref))),ref,got)
                    raise AssertionError("six-row verification differs from greedy")
                print("verified",rep,len(got),repr(prompt))
if __name__=='__main__':
    engine.generate=compare
    engine.main()
