"""Replay prebound TP8 verification kernels with fixed tensor addresses."""
import os
import torch
from .a3_draft import DraftChain

class K7Replay:
    def __init__(self, model, workers, leader):
        assert len(workers)==7 and torch.npu.current_device()==0
        self.refs=[]
        self.workers=[(dev,self.capture(dev,fn)) for dev,fn in workers]
        self.leader=self.capture(0,leader)
        self.model=model
        chain=model.plan40.chain
        if getattr(chain,'native8',False):
            chain.split_graphs={n:([(dev,self.capture(dev,fn)) for dev,fn in chain.split_workers[w]],
                                   self.capture(0,chain.split_leaders[n])) for n,w in ((41,40),)}
        self.old=model.draft_runner
        self.keys=['K7_'+k+'7' for k in
                   'ROTATE MARKOV PROJECT BRIDGE ANCHOR HEAD BANK FULL OUT HC SPAN EPI SHARED PICK LAYER CHAIN BALANCE'.split()]
        self.env={k:os.getenv(k) for k in self.keys}
        self.runner=None

    def capture(self,dev,fn):
        with torch.npu.device(dev):
            stream=torch.npu.Stream()
            graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph,stream=stream):
                fn()
            self.refs.append((fn,stream,graph))
            return graph.replay

    def select(self,chain,mode):
        chain.use_split_graphs=mode in ('both','verify')
        compact=mode in ('both','draft')
        for k,v in self.env.items():
            if compact: os.environ[k]='1'
            elif v is None: os.environ.pop(k,None)
            else: os.environ[k]=v
        if compact and self.runner is None:
            self.runner=DraftChain(self.model)
        self.model.draft_runner=self.runner if compact else self.old
        if mode in ('both','verify'):
            chain.workers=self.workers
            chain.direct_launch=self.leader
