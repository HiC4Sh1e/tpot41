"""TP8 vs paired source layers, same model and immutable prefill snapshot.

Launch via the scheduler wrapper on a reserved node. No socket service is started.
"""
from pathlib import Path
import os
import sys
import time
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if "LOCAL_RANK" not in os.environ:
    from start import _discover_runtime_env
    os.execve(sys.executable, [sys.executable, "-m", "torch.distributed.run",
              "--standalone", "--nproc-per-node=8", __file__], _discover_runtime_env())

import torch
import torch_npu
import torch.distributed as dist
import numpy as np
from engine import TPOTEngine
from engine.backbone import BASE_POS
from engine.megamla import PLANS, SOURCES, C2, WIDE, LOCAL_VARIANTS

RANK = int(os.environ["LOCAL_RANK"])
OUT = Path(os.environ["RESULTS"])
LENGTHS = [int(n) for n in os.getenv("LENGTHS","6144,16384,65536,131072").split(",")]
STEPS = int(os.getenv("STEPS","128"))
REPS = int(os.getenv("REPS","8"))
PROFILE = os.getenv("MEGAMLA_DEVICE_CLOCK") == "1"
clock = time.perf_counter

def record(event, **data):
    if RANK == 0:
        line = json.dumps(dict(event=event, time=time.strftime("%FT%T"), **data), ensure_ascii=False)
        print(line,flush=True)
        with (OUT/"observations.jsonl").open("a", encoding="utf8") as f:
            f.write(line+"\n")

def barrier():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()

def healthy(engine):
    failed = 0
    try:
        engine.reducer.check()
    except RuntimeError:
        failed = 1
    flag = torch.tensor([failed],device=engine.device,dtype=torch.int32)
    dist.all_reduce(flag)
    if flag.item():
        raise RuntimeError("TP8 or pair channel failure, aborting trial")

def make_pattern(e, length):
    # Identical user template and filler as the original 6K/16K test.
    head = "Continue the repeated sequence exactly. Print 2000 more repetitions, without explanation: "
    s = head + " A B C D" * (length//4)
    for _ in range(8):
        ids = e.encode_turn(s)
        d = len(ids)-length
        if not d:
            return ids
        s = s[:-2*d] if d > 0 else s+" A"*(-d)
    raise ValueError("unable to construct requested exact token length")

def capture(e, mode):
    # Never switch graphs in the middle of a decode. Base prefix slots below
    # BASE_POS are immutable; the next prefill overwrites all later positions.
    e.indexed_attn.local_variant = LOCAL_VARIANTS.get(mode,0)
    e.indexed_attn.paired = frozenset(() if mode in LOCAL_VARIANTS else PLANS[mode])
    e.indexed_attn.wide = mode in WIDE
    def reset():
        e._restore_base_1024()
        e._seed_graph_state(BASE_POS,e.base_anchor)
        barrier()
    reset()
    e._graph_step_body()
    healthy(e)
    reset()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=e.stream):
        e._graph_step_body()
    healthy(e)
    reset()
    record("capture", mode=mode)
    return graph

def save_state(e,pos,full=False):
    # Decoding writes only offsets >= floor(pos/r) in each compressed bank.
    state = dict(rings=e.journal.rings.clone(), history=e.model.hash.history.clone())
    for i,s in enumerate(e.draft.stages):
        state[f"d{i}"] = s.ring.clone()
    if full:
        for i in (*C2,20):
            a = e.model.layers[i].attn
            for key in ("kv","keys"):
                state[f"{key}{i}"] = getattr(a,key)[:,:pos//a.r].cpu().clone()
        state = {k:t.cpu() for k,t in state.items()}
    return state

def restore(e, state, pos):
    e.journal.rings.copy_(state["rings"])
    e.model.hash.history.copy_(state["history"])
    e.model.hash.position = e.model.position = e.draft.position = pos
    for i,s in enumerate(e.draft.stages):
        s.ring.copy_(state[f"d{i}"])
    if "kv2" in state:
        if pos%2:
            raise ValueError("offline checkpoints require an even boundary")
        e.model.shared.clear()
        for layer in e.model.layers:
            a = layer.attn
            a.next_pos, a.batch, a.tail = pos,1,None
            if a.produce:
                for key in ("kv","keys"):
                    getattr(a,key)[:,:pos//a.r].copy_(state[f"{key}{a.layer}"])

def fingerprint(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes()).hexdigest()

def fixed_trace(e, graph, state, pos, anchor, mode):
    restore(e,state,pos)
    e._seed_graph_state(pos,anchor)
    barrier()
    graph.replay()
    healthy(e)
    ref = {}
    for i in SOURCES:
        a = e.model.layers[i].attn
        s = a._state
        if i == 20:
            ref["candidates"] = s["allowed"][:,:(pos+6+7)//8].cpu()
        ref[f"index{i}"] = s["picks"].cpu()
        ref[f"output{i}"] = s["out_f32_16"][:6].cpu()
        if a.produce:
            left = pos//a.r
            ref[f"kv{i}"] = a.kv[:,left:left+6//a.r].cpu()
            if RANK%2:
                ref[f"k{i}"] = a.keys[:,left:left+6//a.r].cpu()
    ref.update(ring=e.journal.rings.cpu(),tails=e.g_tails.cpu(),
               history=e.model.hash.history.cpu(), target=e.g_target.cpu(), ctrl=e.g_ctrl.cpu())
    return ref

def check(e,graphs,state,pos,anchor,mode):
    ref = fixed_trace(e,graphs["tp8"],state,pos,anchor,"tp8")
    trial = fixed_trace(e,graphs[mode],state,pos,anchor,mode)
    errors = {}
    hashes = {}
    for k,b in trial.items():
        if k=="candidates" and not RANK%2 and 20 in PLANS.get(mode,()):
            continue
        a = ref[k]
        if not torch.equal(a,b):
            errors[k]=[int((a!=b).sum()),float((a.float()-b.float()).abs().max())]
        if k.startswith("index"):
            i = int(k[5:])
            lim = (torch.arange(6)+pos+1)//(2 if i in C2 else 1)
            if not ((b>=0)&(b<lim.view(1,-1,1))).all():
                errors["causal"+k] = True
            hashes[k] = fingerprint(b.numpy())
        if k=="candidates":
            hashes[k] = fingerprint(b.numpy())
    flag=torch.tensor([int(bool(errors))],device=e.device,dtype=torch.int32)
    dist.all_reduce(flag)
    bad=int(flag.item())
    with (OUT/f"trace-{RANK}.jsonl").open("a") as f:
        f.write(json.dumps(dict(pos=pos,mode=mode,errors=errors,hashes=hashes))+"\n")
    record("trace",pos=pos,mode=mode,bad_ranks=bad,errors=errors)
    return not bad

def replay(e,graph,state,pos,anchor,steps):
    # Same 2-slot copy/event pipeline as generate_stream. Keep fixed step count
    # and compare all six predictions (including rejected suffixes) each time.
    restore(e,state,pos)
    e._seed_graph_state(pos,anchor)
    barrier()
    packets=[]
    lats=[]
    def enqueue(j):
        slot=j%2
        graph.replay()
        e.g_pkt_ring[slot].copy_(e.g_out_pkt)
        e.g_pkt_ready[slot].record(e.stream)
        with torch.npu.stream(e.d2h_stream):
            e.d2h_stream.wait_event(e.g_pkt_ready[slot])
            e.g_pkt_cpu[slot].copy_(e.g_pkt_ring[slot],non_blocking=True)
            e.g_pkt_copied[slot].record(e.d2h_stream)
    start=prev=clock()
    for j in range(min(2,steps)):
        enqueue(j)
    for j in range(steps):
        slot=j%2
        e.g_pkt_copied[slot].synchronize()
        now=clock()
        packets.append(e.g_pkt_cpu[slot].tolist())
        lats.append((now-prev)*1000.)
        prev=now
        if j+2<steps:
            enqueue(j+2)
    healthy(e)
    return np.asarray(packets,dtype="<i8"), (prev-start)*1000., lats

def collect_ticks(e, graph, state, pos, anchor, mode, count=64):
    # Copy after replay on the same stream. No sampling fences inside the
    # measured phases. Profile and clean benchmark builds run separately.
    buffers = []
    for lid in SOURCES:
        st = e.model.layers[lid].attn._state
        if mode in WIDE and lid in PLANS[mode] and RANK % 2 == 0:
            st = st["wide"]
        buffers.append(st["mx_ws"][504*1024:512*1024].view(torch.int64).view(64,16))
    storage = torch.empty((count,len(SOURCES),64,16),device=e.device,dtype=torch.int64)
    restore(e,state,pos)
    e._seed_graph_state(pos,anchor)
    barrier()
    tic = clock()
    for i in range(count):
        graph.replay()
        for k,buf in enumerate(buffers):
            storage[i,k].copy_(buf)
    torch.npu.synchronize()
    elapsed_us = (clock()-tic)*1e6
    healthy(e)
    ticks = storage.cpu().numpy()
    np.savez_compressed(OUT/f"ticks-{pos-BASE_POS}-{mode}-{RANK}.npz",ticks=ticks,
                        layers=SOURCES,elapsed_us=elapsed_us)
    freq = (int(ticks[-1,0,0,0])-int(ticks[0,0,0,0]))*count/(count-1)/elapsed_us
    record("ticks",pos=pos,mode=mode,count=count,ticks_per_us=freq)
    barrier()

def run_case(e,graphs,length,anchor,modes):
    pos=BASE_POS+length
    state=save_state(e,pos)
    valid=["tp8"]
    for mode in modes:
        if check(e,graphs,state,pos,anchor,mode):
            valid.append(mode)
        else:
            raise RuntimeError(f"fixed-input mismatch at {pos}, mode={mode}")
    times = {name: [] for name in valid}
    for mode in valid:
        replay(e,graphs[mode],state,pos,anchor,6)
        if PROFILE and length>=6144:
            collect_ticks(e,graphs[mode],state,pos,anchor,mode)
    short = length < 100
    for rep in range(1 if short else REPS):
        ref = None
        for mode in (valid if rep%2==0 else valid[::-1]):
            pk,ms,lats=replay(e,graphs[mode],state,pos,anchor,48 if short else STEPS)
            ctrl=pk[:,:2].copy().view("<i4")[:,:3]
            keep=ctrl[:,1]
            assert np.all((keep>=1)&(keep<=6)) and np.all(ctrl[:,2]+1==keep)
            assert np.array_equal(ctrl[:,0], pos+np.cumsum(keep))
            seq=[int(x) for row,n in zip(pk,keep) for x in row[4:4+n]]
            if ref is None: ref=pk
            mismatch=int(np.count_nonzero((ref[:,4:]!=pk[:,4:]).any(axis=1) | (ref[:,0]!=pk[:,0]) | (ref[:,1]!=pk[:,1])))
            flag=torch.tensor([mismatch],device=e.device,dtype=torch.int32)
            dist.all_reduce(flag)
            if RANK==0:
                times[mode].append(ms / len(seq))
                np.savez_compressed(OUT/f"{length}-{rep}-{mode}.npz",packets=pk,latency_ms=lats)
                txt=e.tokenizer.decode([int(anchor.item())]+seq,skip_special_tokens=True)
                record("sample",length=length,rep=rep,mode=mode,steps=len(pk),tokens=len(seq),
                       ms=ms,tpot=ms/len(seq),accept=float(ctrl[:,2].mean()/5),
                       p50=float(np.median(lats)),p95=float(np.percentile(lats,95)),p99=float(np.percentile(lats,99)),
                       digest=fingerprint(seq),mismatches=int(flag.item()),eos=e.eos_id in seq,
                       pattern_ok=all(v=="ABCD"[j%4] for j,v in enumerate(txt.split())) if not short else None,
                       sample=txt[:65] if rep==0 else "")
            if flag.item():
                raise RuntimeError("speculative packets diverged")
    restore(e,state,pos)
    return times

def reset_modes(e):
    e.indexed_attn.local_variant = 0
    e.indexed_attn.paired = frozenset()
    e.indexed_attn.wide = False

def l2_gate(e, prefill):
    """Validate both L2 implementations before even capturing the eight-layer graph."""
    global OUT
    parent = OUT
    OUT = parent / "l2"
    OUT.mkdir(exist_ok=True)
    try:
        modes = ["l2", "l2wide"]
        graphs = {"tp8": e.npu_graph}
        for mode in modes:
            graphs[mode] = capture(e, mode)
        reset_modes(e)
        e._restore_base_1024()
        ids = e.encode_turn("简述投机解码的计算过程。")
        run_case(e, graphs, len(ids), prefill(ids, BASE_POS), modes)
        e._restore_base_1024()
        ids = make_pattern(e, 6144)
        anchor = prefill(ids, BASE_POS)
        record("prompt", length=6144, anchor=int(anchor.item()), input_hash=fingerprint(ids))
        times = run_case(e, graphs, 6144, anchor, modes)
        passed = 0
        if RANK == 0:
            old, new = np.array(times["l2"]), np.array(times["l2wide"])
            wins = int((new < old).sum())
            passed = int(new.mean() < old.mean() and wins * 4 >= REPS * 3)
            record("gate", wins=wins, reps=REPS, passed=bool(passed),
                   delta_vs_v1=float(new.mean()/old.mean()-1),
                   delta_vs_tp8=float(new.mean()/np.mean(times["tp8"])-1))
        flag = torch.tensor([passed], dtype=torch.int32, device=e.device)
        dist.broadcast(flag, 0)
        record("complete")
        if not flag.item():
            raise RuntimeError("L2 improvement not repeatable, stop before eight-layer capture")
        barrier()
    finally:
        reset_modes(e)
        OUT = parent

@torch.inference_mode()
def main():
    torch.npu.set_device(RANK)
    dist.init_process_group("hccl")
    start=clock()
    e=TPOTEngine("/model")
    record("loaded",seconds=clock()-start)
    try:
        graphs={"tp8":e.npu_graph}
        start=clock()
        e.indexed_attn.prepare_pairs(e.model,e.reducer)
        record("packed",seconds=clock()-start)
        def prefill(ids,pos):
            return e._prefill_tokens(torch.tensor([ids],device=e.device,dtype=torch.long),start_pos=pos)
        modes=os.getenv("MODES","pair,wide").split(",")
        if "wide" in modes and not PROFILE and not LOCAL_VARIANTS.keys() & set(modes):
            if os.getenv("RESUME"):
                gate = Path("/resume/l2/observations.jsonl")
                rows = [json.loads(s) for s in gate.read_text().splitlines()]
                if rows[-1]["event"] != "complete" or not any(
                        r["event"] == "gate" and r["passed"] for r in rows):
                    raise RuntimeError("no validated L2 experiment in checkpoint directory")
            else:
                l2_gate(e, prefill)
            record("l2_validated")
        for mode in modes:
            graphs[mode]=capture(e,mode)
        reset_modes(e)
        record("ready",free_gib=torch.npu.mem_get_info()[0]/2**30)
        if not os.getenv("RESUME"):
            e._restore_base_1024()
            ids=e.encode_turn("请用中文详细解释大语言模型中的投机解码，比较不同场景下的接受率。")
            if not len(ids)%2: ids=e.encode_turn("简述投机解码的计算过程。")
            anchor=prefill(ids,BASE_POS)
            run_case(e,graphs,len(ids),anchor,modes)
        e._restore_base_1024()
        inputs={n:make_pattern(e,n) for n in LENGTHS}
        # Share an actual token prefix only. Do not include the shorter
        # prompt's assistant suffix in the longer request.
        done=0
        last=inputs[LENGTHS[-1]]
        if os.getenv("RESUME"):
            cp=torch.load(f"/resume/prefix-{RANK}.pt",map_location="cpu",weights_only=True)
            done=cp["done"]
            assert cp["hash"] == fingerprint(last[:done])
            restore(e,cp["state"],BASE_POS+done)
            record("resume",done=done)
        for length,ids in inputs.items():
            boundary=(length-128)//128*128
            assert ids[:boundary]==last[:boundary] and boundary>=done
            barrier()
            t=clock()
            for lo in range(done,boundary,4096):
                prefill(ids[lo:min(boundary,lo+4096)],BASE_POS+lo)
                torch.npu.synchronize()
                record("prefill",length=length,at=min(boundary,lo+4096),seconds=clock()-t)
            done=boundary
            saved=save_state(e,BASE_POS+done)
            if length==65536:
                torch.save({"done":done,"hash":fingerprint(last[:done]),"state":save_state(e,BASE_POS+done,True)},
                           OUT/f"prefix-{RANK}.pt")
                barrier()
            anchor=prefill(ids[done:],BASE_POS+done)
            barrier()
            record("prompt",length=length,anchor=int(anchor.item()),input_hash=fingerprint(ids),seconds=clock()-t)
            run_case(e,graphs,length,anchor,modes)
            restore(e,saved,BASE_POS+done)
        record("complete")
    finally:
        e.close()
        dist.destroy_process_group()

if __name__=="__main__":
    main()
