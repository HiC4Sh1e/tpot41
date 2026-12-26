"""TP8 L20 / C2 isolated NPU path. Only for the diagnostic (untimed) replay.

Use original AscendC score with 128-aligned key slices; the last rank keeps the
original causal end, interior ranks compute one extra tile and discard it. The
eager reductions are a semantic and cost reference, not the 40L default graph.
"""
import ctypes as ct
from statistics import median

import numpy as np
import torch
import torch.distributed as dist

from bench.history_partition import bounds


def choose(score, ids, k):
    # Integer-valued FP32 is exact here. Tie resolution cannot depend on the
    # order of any unstable topk call. Two passes: find cutoff, assign quota.
    n=min(k, score.shape[1])
    cut=score.topk(n,dim=1,sorted=False).values.amin(dim=1,keepdim=True)
    priority=torch.where(score>cut,2097152.,torch.where(score==cut,1048576.,0.))-ids
    selected=priority.topk(n,dim=1,sorted=False).indices
    win=torch.stack([score.gather(1,selected), ids.gather(1,selected)],dim=2)
    if n<k:
        pad=win.new_full((6,k-n,2),-1)
        win=torch.cat((win,pad),dim=1)
    return win


def local_packet(codes,lo,pos,ratio):
    row=torch.arange(6,device=codes.device,dtype=torch.float32)[:,None]
    ids=torch.arange(codes.shape[1],device=codes.device,dtype=torch.float32)[None,:]+lo
    valid=ids*ratio+ratio <= pos+row+1
    score=torch.where(valid,codes.float(),-1.)
    tokens=choose(score,ids.expand_as(score).contiguous(),512)
    if ratio==2:
        return tokens.to(torch.int32)
    b=score.reshape(6,-1,8).amax(-1)
    bids=ids[:,::8]/8.
    b=torch.where(bids==torch.floor((pos+row)/8.),65536.,b)
    blocks=choose(b,bids.expand_as(b).contiguous(),2048)
    return torch.cat((tokens,blocks),dim=1).to(torch.int32)


def merge(gathered,ratio):
    x=gathered.reshape(8,6,-1,2).transpose(0,1).contiguous().float()
    def finish(v,k):
        v=v.reshape(6,-1,2)
        top=choose(v[:,:,0].contiguous(),v[:,:,1].contiguous(),k)
        return top[:,:,1].sort(dim=1).values.to(torch.int32)
    t=finish(x[:,:,:512],512)
    return (t, finish(x[:,:,512:],2048) if ratio==1 else None)


def run_slice(src,pos,ratio,lo,end):
    """Set up reusable arguments. All buffers stay live throughout the timings."""
    from engine.backend import get_lib_path
    lib=ct.CDLL(str(get_lib_path("libattn_indexed.so",None)))
    fn=lib.run_index_score_cube
    fn.restype=ct.c_int
    fn.argtypes=[ct.c_void_p]*6+[ct.c_uint32]*4+[ct.c_void_p]
    st=src.attn._state
    width=end-lo
    valid=(pos+6)//ratio
    assert width%128==0 and lo%128==0 and 0<=lo<valid
    cursor=min(pos-lo*ratio,width*ratio)
    pad=(width+512+511)//512*512
    keys=src.keys[0,lo:]
    assert keys.shape[0] >= (cursor+6)//ratio
    out=torch.empty((6,pad),device=keys.device,dtype=torch.int32)
    args=[st["iq_bf16"].data_ptr(),keys.data_ptr(),st["gain_f32"].data_ptr(),
          None,st["score_scratch"].data_ptr(),out.data_ptr(),cursor,ratio,pad,
          min(keys.shape[0]//64,width//64+1),int(torch.npu.current_stream().npu_stream)]
    def score():
        if fn(*args):
            raise RuntimeError("run_index_score_cube failed")
    return score,out[:,:width]


def elapsed(fn,repeats):
    start=torch.npu.Event(enable_timing=True)
    stop=torch.npu.Event(enable_timing=True)
    fn()
    torch.npu.synchronize()
    start.record()
    for _ in range(repeats):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)*1000/repeats


def trial(src,pos,ratio,plane,expected,mask):
    edges=bounds(pos,ratio)
    rank=dist.get_rank()
    lo,end=map(int,edges[rank:rank+2])
    full,all_scores=run_slice(src,pos,ratio,0,int(edges[-1]))
    score,x=run_slice(src,pos,ratio,lo,end)
    full()
    score()
    torch.npu.synchronize()
    def compare(offset,arr):
        a=arr.cpu().numpy()
        return sum(int(np.count_nonzero(a[r,:max(0,(pos+r+1)//ratio-offset)]!=
                       plane[r,offset:min(offset+a.shape[1],(pos+r+1)//ratio)])) for r in range(6))
    differences=[compare(0,all_scores),compare(lo,x)]
    packet=local_packet(x,lo,pos,ratio)
    gathered=packet.new_empty((48,*packet.shape[1:]))
    def exchange():
        dist.all_gather_into_tensor(gathered,packet)
    exchange()
    tok,blk=merge(gathered,ratio)
    differences.append(int(np.count_nonzero(tok.cpu().numpy()!=expected)))
    if ratio==1:
        goal=np.stack([np.flatnonzero(v) for v in mask])
        differences.append(int(np.count_nonzero(blk.cpu().numpy()!=goal)))
    d=torch.tensor(differences,device="npu",dtype=torch.int32)
    dist.all_reduce(d,op=dist.ReduceOp.MAX)
    delta=d.cpu().tolist()
    if any(delta):
        copy=all_scores.cpu().numpy()
        where=[(r,int(i)) for r in range(6) for i in np.flatnonzero(
            copy[r,:(pos+r+1)//ratio]!=plane[r,:(pos+r+1)//ratio])[:8]]
        return {"ok":False,"different":delta,"rank0_full_first_differences":where}
    def pipeline():
        score()
        local=local_packet(x,lo,pos,ratio)
        dist.all_gather_into_tensor(gathered,local)
        return merge(gathered,ratio)
    timings={}
    for name,op,it in (("full_score",full,32),("shard_score",score,32),
                       ("local_select",lambda:local_packet(x,lo,pos,ratio),8),
                       ("exchange",exchange,24),("merge",lambda:merge(gathered,ratio),8),
                       ("pipeline",pipeline,8)):
        values=[]
        for _ in range(3):
            dist.barrier()
            values.append(elapsed(op,it))
        timings[name]=median(values)
    row=torch.tensor(list(timings.values()),device="npu",dtype=torch.float32)
    ranks=torch.empty(8*len(timings),device="npu",dtype=torch.float32)
    dist.all_gather_into_tensor(ranks,row)
    us=ranks.view(8,-1).cpu().numpy()
    return dict(ok=True,different=delta,packet_bytes=packet.numel()*packet.element_size(),
                rank_us=dict(zip(timings,us.T.tolist())),max_rank_us=dict(zip(timings,us.max(0).tolist())))
