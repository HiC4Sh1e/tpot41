"""One K5 round per graph per TP rank. Only the leader reads/writes the cursor."""
import os
import torch

class Step:
    def __init__(self,m,limit):
        self.limit=limit
        self.cap=m.cfg.max_seq_len
        self.keep=m.step_buffers[8]
        self.pending=[]
        self.slot=0
        self.prefetch=os.getenv("STEP_ASYNC")=="1"
        if self.prefetch:
            self.d2h=torch.npu.Stream()
            self.ring=[(torch.empty_like(self.keep),
                        torch.empty(8,dtype=torch.int32,pin_memory=True),
                        torch.npu.Event(),torch.npu.Event()) for _ in range(2)]
        chain=m.plan40.chain
        draft=dict((dev.index,op) for dev,op in m.draft_runner.step_ops)
        target={torch.device(dev).index if not isinstance(dev,int) else dev:op for dev,op in chain.workers}
        verify={dev.index:op for dev,op in m.vocab_tp.peer_calls}
        from .a3_tp8 import bookend_devices
        assert set(draft)==set(range(8)) and set(target)==set(range(1,16 if getattr(chain,"expert_mode",0) else 8))
        assert set(verify)==set(bookend_devices("verify"))
        assert chain.lengths==[41] and chain.en_count==2
        tail=getattr(m,"tail_workers",{})
        if tail or os.getenv("BOOKEND_16")=="1":
            assert set(tail)==set(bookend_devices("tail")[1:])
        stages=(draft,tail,target,verify)
        self.ops={r:tuple(stage[r] for stage in stages if r in stage)
                  for r in sorted((set(target)|set(tail)|set(verify))-{0})}
        self.ops[0]=(m.start_op,draft[0],m.tail_op,chain.direct_launch,m.vocab_tp.finish_op)
        self.graphs=[]
        # Only instrument the checked replay. Timed repeats always use the graph.
        self.events=([torch.npu.Event(enable_timing=True) for _ in range(6)]
                     if os.getenv("PROFILE_K5")=="1" else None)
        self.samples=[]
        # Capture every rank before any replay. No fence may run during setup.
        for rank,ops in self.ops.items():
            with torch.npu.device(rank):
                stream=torch.npu.Stream()
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph,stream=stream):
                    for op in ops:
                        op()
                self.graphs.append((rank,stream,graph))
        print("K5 graph kernels per rank", {r:len(v) for r,v in self.ops.items()},flush=True)

    def profile(self):
        # Queue the worker graphs before the leader starts communicating.
        for rank,stream,graph in self.graphs:
            if rank:
                with torch.npu.device(rank):
                    graph.replay()
        events=self.events
        events[0].record()
        for op,done in zip(self.ops[0],events[1:]):
            op()
            done.record()
        packet=self.keep.tolist()
        events[-1].synchronize()
        self.samples.append([a.elapsed_time(b) for a,b in zip(events,events[1:])])
        return packet

    def launch(self):
        for rank,stream,graph in self.graphs:
            with torch.npu.device(rank):
                graph.replay()

    def enqueue(self):
        assert len(self.pending)<2
        slot=self.slot
        self.slot^=1
        device,cpu,ready,copied=self.ring[slot]
        self.launch()
        device.copy_(self.keep)
        ready.record(torch.npu.current_stream())
        with torch.npu.stream(self.d2h):
            self.d2h.wait_event(ready)
            cpu.copy_(device,non_blocking=True)
            copied.record(self.d2h)
        self.pending.append(slot)

    def drain(self):
        # EOS can invalidate a queued round. Retire it before prefill reuses KV.
        for slot in self.pending:
            self.ring[slot][3].synchronize()
        self.pending.clear()
        if self.samples:
            from statistics import median
            print("K5 leader uncaptured median ms",len(self.samples),
                  dict(zip(("start","draft","tail","target","verify"),
                           (round(median(x),4) for x in zip(*self.samples)))),flush=True)
            self.samples.clear()

    def read(self,pos,inspect=False):
        if not self.prefetch or inspect:
            assert not self.pending
            if inspect and self.events is not None:
                return self.profile()
            self.launch()
            return self.keep.tolist()
        if not self.pending:
            self.enqueue()
        # Each outstanding packet can advance the cursor by at most six rows.
        if pos+6<self.limit and pos+12<=self.cap:
            self.enqueue()
        _,cpu,_,copied=self.ring[self.pending.pop(0)]
        copied.synchronize()
        return cpu.tolist()
