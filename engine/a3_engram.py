"""Engram shards on eight extra devices or split between TP8 and mapped host memory."""
import ctypes as C
import os
import mmap
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch


class MappedRows:
    """Own page-aligned host storage and its device-zero alias."""
    def __init__(self, x):
        assert x.device.type == "cpu" and x.dtype == torch.uint8
        size=(x.numel()+mmap.PAGESIZE-1)//mmap.PAGESIZE*mmap.PAGESIZE
        buf=mmap.mmap(-1,size)
        dst=torch.frombuffer(buf,dtype=torch.uint8,count=x.numel())
        dst.view_as(x).copy_(x)
        acl=C.CDLL("libascendcl.so")
        host=C.c_void_p(dst.data_ptr())
        dev=C.c_void_p()
        rc=acl.aclrtHostRegister(host,C.c_uint64(size),0,C.byref(dev))
        if rc or not dev.value:
            raise RuntimeError(("aclrtHostRegister",size,rc))
        self.ptr=dev.value
        self.release=weakref.finalize(self,self.unregister,acl,host,buf)
        self.release.atexit=False

    @staticmethod
    def unregister(acl,host,buf):
        with torch.npu.device(0):
            torch.npu.synchronize()
            rc=acl.aclrtHostUnregister(host)
            if rc: raise RuntimeError(("aclrtHostUnregister",rc))

    def data_ptr(self):
        return self.ptr


class EngramTP:
    def __init__(self, layers, spec, devices=range(8,16)):
        assert len(layers)==2 and len(devices)==8 and torch.npu.current_device()==0
        self.spec=spec
        self.lut=torch.cat((layers[0].lut,layers[0].scale_lut)).npu()
        self.parts=[]
        desc=[]
        mapped=os.getenv("ENGRAM_MAPPED")=="1"
        packed=os.getenv("ENGRAM_PACKED")=="1"
        if packed and mapped:
            raise ValueError("Packed Engram requires eight dedicated HBM shards")
        for j,layer in enumerate(layers):
            n=layer.rows
            span=(n+7)//8
            assert layer.table.shape==(n,256) and layer.scales.shape==(n,8)
            def upload(rank):
                dst=devices[rank] if not mapped else rank
                if mapped and rank%2==j:
                    with torch.npu.device(0):
                        rows=slice(rank*span,min(n,(rank+1)*span))
                        return MappedRows(layer.table[rows]),MappedRows(layer.scales[rows])
                with torch.npu.device(dst):
                    start=rank*span
                    end=min(n,start+span)
                    if packed:
                        # One 32-byte aligned transaction per row. Transfer in
                        # chunks so the original full shard need not fit too.
                        w=torch.empty((end-start,288),dtype=torch.uint8,device=f"npu:{dst}")
                        chunk=1<<20
                        for a in range(start,end,chunk):
                            b=min(a+chunk,end)
                            buf=torch.zeros((b-a,288),dtype=w.dtype,device=w.device)
                            buf[:,:256].copy_(layer.table[a:b].npu())
                            buf[:,256:264].copy_(layer.scales[a:b].npu())
                            w[a-start:b-start].copy_(buf)
                        torch.npu.synchronize()
                        return w,None
                    w=layer.table[start:end].npu()
                    # AIV reads four scale rows per aligned transaction.
                    s=torch.zeros(((end-start+3)//4*4,8),device=w.device,dtype=torch.uint8)
                    s[:end-start].copy_(layer.scales[start:end])
                    torch.npu.synchronize()
                    assert w.device.index==dst
                    return w,s
            with ThreadPoolExecutor(max_workers=8) as pool:
                parts=list(pool.map(upload,range(8)))
            self.parts.extend(parts)
            desc.extend([n,span]+[0 if t is None else t.data_ptr() for pair in parts for t in pair])
            print('Engram resident',n,'rows',flush=True)
        acl=C.CDLL("libascendcl.so")
        # In mapped mode Target TP8 owns peer enablement for ranks 0..7.
        for d in (() if mapped else devices):
            can=C.c_int()
            if acl.aclrtDeviceCanAccessPeer(C.byref(can),0,d) or not can.value:
                raise RuntimeError(f'Engram peer {d} unreachable')
            rc=acl.aclrtDeviceEnablePeerAccess(d,0)
            if rc:
                raise RuntimeError(('Engram peer access',d,rc))
            with torch.npu.device(d):
                rc=acl.aclrtDeviceEnablePeerAccess(0,0)
                if rc: raise RuntimeError(('Engram reverse peer',d,rc))
        if int(os.getenv("MOE16","0")):
            assert tuple(devices)==tuple(range(8,16)) and not mapped
            # Device 0 already has the Engram links and TargetTP handles 1..7.
            for dst in range(1,16):
                with torch.npu.device(dst):
                    for src in range(1,16):
                        if dst==src or max(dst,src)<8: continue
                        can=C.c_int()
                        if acl.aclrtDeviceCanAccessPeer(C.byref(can),dst,src) or not can.value:
                            raise RuntimeError(("MoE16 peer unavailable",dst,src))
                        rc=acl.aclrtDeviceEnablePeerAccess(src,0)
                        if rc: raise RuntimeError(("MoE16 peer access",dst,src,rc))
        if os.getenv("BOOKEND_16")=="1":
            from .a3_tp8 import bookend_devices
            assert tuple(devices)==tuple(range(8,16))
            for stage in ("tail","verify"):
                group=bookend_devices(stage)
                # Rank zero already has bidirectional Engram access.
                # Target sets up all edges within the original eight.
                for dst in group[1:]:
                    with torch.npu.device(dst):
                        for src in group[1:]:
                            if src==dst or max(src,dst)<8: continue
                            can=C.c_int()
                            if acl.aclrtDeviceCanAccessPeer(C.byref(can),dst,src) or not can.value:
                                raise RuntimeError(("bookend peer unavailable",dst,src))
                            rc=acl.aclrtDeviceEnablePeerAccess(src,0)
                            if rc: raise RuntimeError(("bookend peer access",dst,src,rc))
        self.loc=torch.tensor(desc,device='npu:0',dtype=torch.long)

    def close(self):
        for pair in self.parts:
            for part in pair:
                if isinstance(part,MappedRows):
                    part.release()

    def lookup(self,hashes):
        assert hashes.shape==(1,6,2,24) and hashes.dtype==torch.long
        out=hashes.new_empty((2,1,6,6144),dtype=torch.bfloat16)
        self.spec.bind('en_remote',[hashes,self.loc,self.lut,out])()
        return out
