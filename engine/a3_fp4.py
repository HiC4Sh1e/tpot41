import torch

def fp4_lookup():
    # Each byte selects two BF16 values in little-endian nibble order.
    v=torch.tensor([0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12],dtype=torch.bfloat16)
    i=torch.arange(256)
    pairs=torch.stack((v[i%16],v[i//16]),1).view(torch.float32).flatten()
    scale=torch.exp2((i.double()-128)).float()
    scale[-1]=float("nan")
    return torch.cat((pairs,scale))


def packed_pair(ptr,j,n,k):
    import ctypes as C
    w=torch.empty(n,k//2,dtype=torch.uint8)
    s=torch.empty(n,k//32,dtype=torch.uint8)
    h=n if j else n//2
    for a in range(n//h):
        C.memmove(w[a*h].data_ptr(),ptr[j+2*a],h*k//2)
        C.memmove(s[a*h].data_ptr(),ptr[j+2*a+1],h*k//32)
    return w,s


def fp4(spec,ids,table,x,lookup,down,gate=None,*,combined=False,shared=None):
    k,n=(2304,5120) if down else (5120,4608)
    rows=x.size(0) if combined else 1
    assert rows in (1,6) or (rows==8 and shared is not None)
    assert x.dtype==torch.bfloat16 and x.shape==(6 if down else rows,k)
    assert ids.dtype==table.dtype==torch.int64 and ids.numel()==6*rows and table.shape==(384,4)
    assert lookup.dtype==torch.float32 and lookup.numel()==512
    y=x.new_empty((6,5120 if combined else n),dtype=torch.float32)
    tmp=x.new_empty((24,64,k))
    if gate is None:
        p=lut=act=out=lookup
        size=0
    else:
        p,lut,act=gate
        assert not down and p.dtype==act.dtype==torch.float32 and p.numel()==6*rows
        assert lut.dtype==torch.int16 and act.numel()==12288
        size=lut.numel()
        out=x.new_empty(6,2304)
    if combined:
        assert gate is not None and not down
        if shared is not None:
            assert rows in (6,8) and shared.shape==(rows,5120) and shared.dtype==torch.bfloat16
            spec.bind(f"fp4_sum{rows}",[ids,table,x,y,tmp,lookup,p,lut,act,out,shared],size)()
            return shared
        result=x.new_empty(6*rows,5120)
        spec.bind("fp4_six" if rows==6 else "fp4_all",[ids,table,x,y,tmp,lookup,p,lut,act,out,result],size)()
        return result
    spec.bind("fp4",[ids,table,x,y,tmp,lookup,p,lut,act,out],size,int(down),int(gate is not None))()
    return out if gate is not None else y.bfloat16()


def draft15(spec,ids,table,x,lookup,p,lut,act,shared=None,bridge=None):
    """Five or seven tokens, three independent routes each. Preserve route order."""
    rows=x.size(0)
    assert rows in (5,7) and x.shape==(rows,5120) and x.dtype==torch.bfloat16
    assert ids.shape==p.shape==(rows,3) and ids.dtype==table.dtype==torch.int64
    assert table.shape==(128,4) and p.dtype==lookup.dtype==act.dtype==torch.float32
    assert lookup.numel()==512 and act.numel()==12288 and lut.dtype==torch.int16
    y=x.new_empty((3*rows,5120),dtype=torch.float32)
    tmp=x.new_empty(3*rows,64,5120)
    mid=x.new_empty(3*rows,2304)
    if rows==7:
        assert shared is not None
    if shared is None:
        result=x.new_empty(5,3,5120)
        op="fp4_draft"
    else:
        assert shared.shape==(rows,5120) and shared.dtype==torch.float32
        result=shared.bfloat16()
        op="fp4_merge7" if rows==7 else "fp4_merge"
    args=[ids.contiguous(),table,x,y,tmp,lookup,p.contiguous(),lut,act,mid,result]
    if bridge is not None:
        assert shared is not None
        mixed,post,pre,hidden,raw=bridge
        assert all(t.is_contiguous() and t.device==x.device for t in bridge)
        assert mixed.dtype==post.dtype==pre.dtype==torch.float32 and hidden.dtype==raw.dtype==x.dtype
        assert mixed.numel()==hidden.numel()==rows*4*5120 and raw.numel()==rows*5120 and post.numel()==pre.numel()==rows*4
        spec.bind("fp4_merge_bridge7" if rows==7 else "fp4_merge_bridge",args+list(bridge),lut.numel())()
        return hidden,raw
    spec.bind(op,args,lut.numel())()
    return result
