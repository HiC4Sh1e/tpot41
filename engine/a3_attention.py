"""A3 Flash-1214 single-token attention kernels, with optional four-way K split."""
import torch
import torch.nn.functional as F


def pack(w):
    return w.view(w.size(0),4,-1).permute(1,2,0).contiguous().float()


def project(x,w):
    if w.ndim==3:
        return torch.bmm(x.float().view(4,1,-1),w)
    return F.linear(x,w)


class NativeAttention:
    def __init__(self,a,e,slots):
        assert (a.h,a.c.q_lora_rank,a.c.norm_eps)==(64,1280,1e-20)
        self.spec,self.lut=e.spec,e.luts[a.qkv.device]
        self.norm=torch.cat([a.w[k].flatten() for k in ('q_norm.weight','kv_norm.weight')]).float()
        self.sink=a.w['attn_sink'].float().contiguous()
        self.ids=slots.int()
        self.indexed=e.indexed
        self.wo=a.wo.transpose(1,2)
        self.split=e.split_k
        self.qkv,self.out=a.qkv,a.w['wo_b.weight']
        if self.split:
            self.qkv,self.out=pack(self.qkv),pack(self.out)

    def front(self,x,table):
        src=project(x,self.qkv)
        dst=x.new_empty(1,1,1792)
        assert src.numel()==1792*(4 if self.split else 1) and self.norm.numel()==1792
        assert table.numel()==64 and table.dtype==torch.float32 and x.dtype==torch.bfloat16
        self.spec.bind('att_front',[src,self.norm,table,self.lut,dst],self.lut.numel(),int(self.split))()
        return dst.split((1280,512),-1)

    def attend(self,q,ring,cache,r,pos,table,ids=None):
        bank=cache if r else ring
        ids=self.ids[:bank.size(1)] if ids is None else ids
        assert q.numel()==32768 and self.sink.numel()==64 and ring.numel()==65536
        assert q.dtype==bank.dtype==ring.dtype==torch.bfloat16 and bank.shape==(1,bank.size(1),512)
        assert ids.dtype==torch.int32 and pos.dtype==torch.long and pos.numel()==1
        dst=torch.empty_like(q)
        self.spec.bind('att_index',[q,ring,bank,ids,pos,self.sink,table,self.lut,dst],
                       self.lut.numel(),r,bank.size(1),ids.numel())()
        return dst

    def down(self,inp):
        return torch.bmm(inp.view(self.wo.size(0),1,-1),self.wo).view(1,1,-1)

    def finish(self,h,src,post,comb):
        assert comb.dtype==torch.float32 and comb.numel()==16
        dst=torch.empty_like(h)
        assert src.numel()==5120*(4 if self.split else 1) and h.numel()==20480
        assert post.dtype==torch.float32 and post.numel()==4 and h.dtype==torch.bfloat16
        self.spec.bind('att_end',[src,h,comb.contiguous(),post.contiguous(),dst],int(self.split))()
        return dst


def configure(model,indexed,split_k):
    from types import SimpleNamespace
    from .a3_mx import calibrate
    model.shared['a3_index_spec']=model.spec if indexed else None
    lut=calibrate().npu()
    model.native_attention=SimpleNamespace(spec=model.spec,luts={lut.device:lut},indexed=indexed,split_k=split_k)


def index_scores(spec,q,keys,gain):
    width=keys.size(1)
    assert q.shape==(1,1,32,128) and keys.shape==(1,width,128) and gain.numel()==32
    assert q.dtype==keys.dtype==gain.dtype==torch.bfloat16
    scores=q.new_empty(1,1,width)
    spec.bind('att_score',[q.contiguous(),keys.contiguous(),gain.contiguous(),scores],width)()
    return scores


def draft_attention(spec,lut,q,kv,sink,table):
    """Flash-1214 DSpark. All five queries see the same unmasked bank."""
    assert q.shape==(1,5,64,512) and q.dtype==kv.dtype==torch.bfloat16
    assert kv.shape==(1,kv.size(1),512) and 5<=kv.size(1)<=133
    assert table.shape==(5,2,32) and table.dtype==torch.float32 and sink.numel()==64
    assert lut.dtype==torch.int16 and lut.numel()>=288
    q=q.contiguous()
    dst=torch.empty_like(q)
    spec.bind('draft_att',[q,kv.contiguous(),sink.float().contiguous(),table.contiguous(),lut,dst],
              lut.numel(),kv.size(1))()
    return dst


def draft_tail(spec,lut,o,table):
    k=o.size(1)
    assert k in (5,7) and o.shape==(1,k,64,512) and o.dtype==torch.bfloat16
    assert table.shape==(k,2,32) and table.dtype==torch.float32
    assert lut.dtype==torch.int16 and lut.numel()>=288
    o=o.contiguous()
    dst=torch.empty_like(o)
    spec.bind('draft_tail7' if k==7 else 'draft_tail',[o,table.contiguous(),lut,dst],lut.numel())()
    return dst


def index_picks6(spec,shared,q,keys,gain,pos,ratio,mode):
    width=(pos+6)//ratio
    pad=(width+127)//128*128
    assert q.shape==(1,6,32,128) and keys.shape==(1,width,128) and gain.numel()==192
    assert q.dtype==keys.dtype==gain.dtype==torch.bfloat16
    assert q.device==keys.device==gain.device and 512<width<=65536 and ratio in (1,2)
    if mode==2:
        tag,mask=shared["a3_blocks6"]
        assert tag==(pos,ratio,pad,q.device)
    else:
        mask=q.new_empty((6,pad//8),dtype=torch.int16)
        if mode==1:
            shared["a3_blocks6"]=((pos,ratio,pad,q.device),mask)
    padded=F.pad(keys,(0,0,0,pad-width)) if width<pad else keys.contiguous()
    dots=q.new_empty((pad//64,192,64),dtype=torch.float32)
    scores=q.new_empty((6,pad))
    picks=q.new_empty((1,6,512),dtype=torch.int32)
    spec.bind("index_pick6",[q.contiguous(),padded,gain.float().contiguous(),dots,scores,
                              mask,picks],pos,ratio,pad,mode)()
    # The attention mask expects invalid entries before the ordered ids.
    return picks.long().sort(-1).values if (pos+1)//ratio<512 else picks.long()
