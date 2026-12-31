"""Compare 36 routed results against the unsharded FP4 path, without a checkpoint."""
import os,torch,torch_npu
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from engine.a3_fp4 import fp4
from engine.a3_moe import ExpertGraphs
from engine.a3_tp8 import TargetTP

torch.manual_seed(41)
torch.npu.set_device(0)
dev=torch.device('npu',0)
checkpoint=os.getenv("CHECK_WEIGHTS")
def make_expert(i):
    if checkpoint:
        import json,struct
        from pathlib import Path
        path=Path(checkpoint)
        files=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        def tensor(name):
            with (path/files[name]).open('rb') as f:
                size,=struct.unpack('<Q',f.read(8))
                lo,hi=json.loads(f.read(size))[name]['data_offsets']
                f.seek(8+size+lo)
                return torch.frombuffer(bytearray(f.read(hi-lo)),dtype=torch.uint8)
        src=[tensor(f'layers.0.ffn.experts.{i}.w{w}.{kind}') for w in (1,3,2) for kind in ('weight','scale')]
    else:
        src=[torch.randint(lo,hi,(2304*5120//k,),dtype=torch.uint8)
         for _ in range(3) for lo,hi,k in [(0,256,2),(117,122,32)]]
    pairs=[torch.cat([src[j],src[j+2]]).to(dev) for j in range(2)]+[v.to(dev) for v in src[4:]]
    return src,pairs
experts=[make_expert(i) for i in range(7)]
rows=[[t.data_ptr() for t in experts[i%7][0]] for i in range(384)]
table=torch.tensor([[t.data_ptr() for t in experts[i%7][1]] for i in range(384)],device=dev,dtype=torch.long)
x=torch.randn(6,5120).bfloat16().to(dev)
# Test repeated routes and both sides of the 18-Cube wave boundary.
unique=int(os.getenv('CHECK_EXPERTS','0'))
assert 0<=unique<=36
ids=(torch.arange(36).view(6,6).remainder(unique) if unique else torch.randint(384,(6,6))).to(dev)
p=torch.rand(6,6).to(dev)
y=torch.zeros_like(x,dtype=torch.float32)
pure=os.getenv('CHECK_PURE')=='1'
if pure: assert os.getenv('CHECK_CHAIN')=='1' and os.getenv('CHECK_REMOTE')=='1'
for sym in ((True,) if pure else (False,True)):
    tp=TargetTP(sym,os.getenv("CHECK_WIRE")=="1",os.getenv("CHECK_KERNEL")=="1",os.getenv("CHECK_REMOTE")=="1")
    e=ExpertGraphs(SimpleNamespace(tp=tp,fp4=True,tables={}))
    def load(d):
        torch.npu.set_device(d)
        tp.load(d,0,rows)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(load,range(8)))
    torch.npu.set_device(0)
    def run(a,b,c):
        return fp4(e.spec,a,table,b,e.lookup[dev],False,(c,e.luts[dev],e.act[dev]),combined=True)
    ref=torch.stack([run(*v) for v in zip(ids.split(1),x.split(1),p.split(1))])
    torch.testing.assert_close(run(ids,x,p).view_as(ref),ref,atol=0,rtol=0)
    sx=torch.randn(6,2304,device=dev,dtype=torch.bfloat16)
    sw=torch.randn(5120,2304,device=dev,dtype=torch.bfloat16)
    shared=torch.nn.functional.linear(sx,sw)
    if checkpoint: shared.zero_()
    expected=shared.float()
    for part in ref.unbind(1):
        expected=expected+part.float()
    merged=fp4(e.spec,ids,table,x,e.lookup[dev],False,(p,e.luts[dev],e.act[dev]),combined=True,shared=shared.clone())
    torch.testing.assert_close(merged,expected.bfloat16(),rtol=0,atol=0)
    print("six rows merged exactly")
    for n in (1,2,3,4,5,6,1,6):
        expected=y[:n]
        for part in ref[:n].unbind(1):
            expected=expected+part.float()
        result=tp.run(e,0,x[:n],ids[:n],p[:n],y[:n])
        err=(result-expected).abs()
        assert result.isfinite().all()
        print('symmetric',sym,'rows',n,'nonzero',err.count_nonzero().item(),'max',err.max().item(),
              'relative L2',(err.norm()/expected.norm()).item())
        torch.testing.assert_close(result,expected,atol=0,rtol=0)
    if os.getenv('CHECK_CHAIN')=='1':
        for d in tp.devices:
            for i in range(1,40): tp.shards[d,i]=tp.shards[d,0]
        tp.pure=pure
        tp.prepare_chain(e)
        packets=[torch.cat([t.contiguous().view(torch.int16).flatten() for t in
                  (x.roll(i,0),ids.roll(i,0),p.roll(i,0),shared.roll(i,0))]) for i in range(40)]
        for _ in range(2):
            tp.start_workers()
            got=[tp.chain_layer(i,v) for i,v in enumerate(packets)]
            tp.assert_healthy()
            if pure:
                # Recover the original route order for packet 39. Every
                # rank stores compacted expert-major FP32 partials.
                groups=[]
                for j,key in enumerate(ids.roll(39,0).flatten().tolist()):
                    if j%6==0: seen=set()
                    k=(key,None if key not in seen else j)
                    seen.add(key)
                    groups.append(k)
                order=sorted(range(36),key=lambda j:groups.index(groups[j]))
                if checkpoint:
                    # Reconstruct W2 from the checkpoint, independent of TP packing.
                    from engine.a3_fp4 import fp4_lookup
                    codes=fp4_lookup()[:256].view(torch.bfloat16).view(256,2).double()
                    cols=torch.arange(0,5120,61)
                    col_ids=ids.roll(39,0).cpu().flatten()[order]%7
                    mats=[]
                    for src,_ in experts:
                        w=src[4].view(5120,-1)[cols].long()
                        s=src[5].view(5120,-1)[cols].long()
                        mats.append(codes[w].flatten(1)*torch.exp2(s.double()-128).repeat_interleave(32,1))
                    mats=torch.stack(mats)
                    for d,v in enumerate(tp.partials):
                        w=mats[:,:,288*d:288*(d+1)][col_ids]
                        prod=w*tp.local_gates[d].cpu().double()[:,None,:]
                        err=(prod.sum(-1)-v.cpu()[:,cols].double()).abs()
                        ratio=(err/(prod.abs().sum(-1)+1e-30)).max().item()
                        print("W2 rank",d,"sample max absolute",err.max().item(),"scaled",ratio)
                        assert ratio<2e-5
                reduced=tp.partials[0].cpu()
                for v in tp.partials[1:]: reduced.add_(v.cpu())
                if tp.pack_routes:
                    packed=tp.output.cpu().view(torch.bfloat16).view(36,8,1280)[:,:,:640]
                    torch.testing.assert_close(packed,reduced.bfloat16().view(36,8,640),atol=0,rtol=0)
                else:
                    torch.testing.assert_close(tp.output.cpu(),reduced,atol=0,rtol=0)
                slots=reduced[torch.argsort(torch.tensor(order))].view(6,6,5120)
                ref7=shared.roll(39,0).cpu().float()
                for part in slots.unbind(1): ref7+=part.bfloat16().float()
                for i,result in enumerate(got):
                    torch.testing.assert_close(result.cpu(),ref7.bfloat16().roll(i-39,0),atol=0,rtol=0)
                diff=ref7.bfloat16().float()-merged.roll(39,0).cpu().float()
                print('40-layer rank-order exact, full-K changed',diff.count_nonzero().item(),
                      'max',diff.abs().max().item(),'relative L2',(diff.norm()/ref7.norm()).item())
                continue
            for i,result in enumerate(got):
                torch.testing.assert_close(result,merged.roll(i,0),atol=0,rtol=0)
            print('40-layer peer chain exact',sym)
        if pure: continue
        from engine.a3_target import finish6
        h=torch.randn(1,6,4,5120,device=dev).bfloat16()
        # Feed the previous BF16 output into the next mixed projection.
        # Distinct gains and weights catch stale addresses or row reuse.
        gains=torch.rand(40,2,1,6,4,device=dev)
        combs=torch.rand(40,1,6,4,4,device=dev).softmax(-1)
        logits=combs+1e-6
        for i in range(40):
            e.spec.bind('balance6',[logits[i],combs[i]])()
        weights=torch.randn(40,24,20480,device=dev)
        refs=[]
        state=h
        for i,comb in enumerate(combs):
            post,pre=gains[i]
            state,raw=finish6(e.spec,state,merged.roll(i,0).view(1,6,5120),post,comb,pre)
            refs.append((state,raw))
        from engine.a3_mx import quant8
        norm=torch.randn(5120,device=dev)
        def mx(z):return quant8(e.spec,e.luts[dev],z)
        qw=torch.cat([mx(t) for t in torch.randn(1792,5120,device=dev).bfloat16().split(128)])
        from engine.a3_target import mix_indices,pack_hc
        scale=torch.randn(3,device=dev)/128
        base=torch.randn(24,device=dev)
        packed={i:pack_hc(weights[i],scale,base) for i in range(1,40) if i not in (1,14)}
        from engine.backbone import _rmsnorm,_rotate
        pn=torch.randn(1792,device=dev)
        rope=torch.randn(6,2,32,device=dev)
        wb=torch.randn(32768,1280,device=dev).bfloat16()
        from engine.a3_target40 import pv_workspace
        work=pv_workspace(dev)
        def matrix(*shape):
            return torch.randn(*shape,device=dev).mul_(.01).bfloat16()
        wa,wo,gate,up=matrix(8,1024,4096),matrix(5120,8192),matrix(2304,5120),matrix(2304,5120)
        router=torch.randn(384,5120,device=dev)
        gb=torch.randn(384,device=dev)
        fold=(wa,wo,packed[2],norm,gate,up,sw,router,gb)
        mi=mix_indices(dev)
        mp=torch.empty(16*6*2592+96,device=dev)
        for fetch,use_w2,cross in ((False,False,False),(True,False,False),(False,True,False),(True,True,False),
                                   (True,False,True),(True,True,True)):
            state=h
            got=[]
            rings=torch.randn(40,1,128,512,device=state.device).bfloat16()
            memory=torch.randn_like(rings[0])
            tp.start_workers()
            for i,v in enumerate(packets):
                post,pre=gains[i]
                mixed=torch.full_like(state,float("nan"),dtype=torch.float32) if cross else combs[i].transpose(-1,-2)@state.float()
                next_w=weights[i+1] if fetch and i+1 not in (1,14,40) else None
                shared_input=(sx.roll(i,0),sw) if use_w2 else None
                transition=(norm,qw) if cross and next_w is not None else None
                gates=transition is not None and use_w2
                if gates: next_w=packed[i+1]
                end=128-i*3
                ratio=1+i%2
                bias=pn.flatten()[:64].float() if gates else None
                hist=(rings[i],memory[:,:end//ratio],end,ratio) if gates and i%3 else None
                z=tp.boundary(i,v[:30936] if use_w2 else v,mixed,post,pre,next_w,shared_input,transition,mix=(state,logits[i] if use_w2 else combs[i],mi,mp) if cross else None,sink=cross and use_w2,hcrms=cross,gates=gates,rotate=gates,history=hist,score_qk=True,bias=bias,normalize=True,pv_work=work,fold=fold,slot=rings[i,:,end-6:end] if hist else None,project=(pn,rope,wb) if gates else None)
                state=z[0]
                got.append(z)
            tp.assert_healthy()
            for i,result in enumerate(got):
                torch.testing.assert_close(result[:2],refs[i],atol=0,rtol=0)
                if len(result)>2:
                    r=refs[i][1].float()
                    nx=(r*torch.rsqrt(r.square().mean(-1,keepdim=True)+1e-20)*norm).bfloat16()
                    flat=refs[i][0].flatten(-2).float()
                    inv=torch.rsqrt(torch.cat([r.mean(-1,keepdim=True) for r in flat.square().split(1,1)],1)+1e-20)
                    ref=torch.nn.functional.linear(flat,weights[i+1])
                    if use_w2:
                        g=(ref*inv).split([4,4,16],-1)
                        b=base.split([4,4,16])
                        pre_g=torch.sigmoid(g[0]*scale[0]+b[0])+1.e-6
                        post_g=2*torch.sigmoid(g[1]*scale[1]+b[1])
                        comb_g=(g[2]*scale[2]+b[2]).view(1,6,4,4).softmax(-1)+1.e-6
                        ref=torch.cat([t.flatten() for t in (pre_g,post_g,comb_g)]).view_as(ref)
                    else:
                        torch.testing.assert_close(result[6],inv,rtol=0,atol=0)
                    torch.testing.assert_close(result[2:5],(nx,flat,ref),atol=0,rtol=0)
                    torch.testing.assert_close(result[5].bfloat16(),torch.nn.functional.linear(mx(nx),qw),atol=0,rtol=0)
                    if use_w2:
                        qr,kv=result[5].bfloat16().split([1280,512],-1)
                        qr=mx(_rmsnorm(qr,pn[:1280],1.e-20))
                        kv=mx(_rotate(_rmsnorm(kv,pn[1280:],1.e-20),rope))
                        torch.testing.assert_close(result[6:8],(qr,kv),atol=0,rtol=0)
                        rot=_rotate(result[8].bfloat16(),rope)
                        torch.testing.assert_close(result[9],rot.float() if i%3 else rot,atol=0,rtol=0)
                        if i%3:
                            ref_gates=result[4].flatten()
                            for row in range(6):
                                n=128-i*3-5+row
                                history=torch.cat([rings[i,0,:n],memory[0,:n//(1+i%2)]])
                                torch.testing.assert_close(result[10][row,:len(history)],history.float(),atol=0,rtol=0)
                                score=torch.bmm(rot[:,row].float(),history.float()[None].transpose(1,2))
                                torch.testing.assert_close(result[11][row,:,:len(history)],score[0],atol=0,rtol=0)
                                ref=torch.cat((score[0]*(512**-0.5),pn.flatten()[:64].float().view(64,1)),-1)
                                torch.testing.assert_close(result[12][row,:ref.numel()].view_as(ref),ref.view(1,1,64,-1).softmax(-1)[0,0],atol=0,rtol=0)
                                prob=ref.view(1,1,64,-1).softmax(-1)[...,:-1].reshape(1,64,len(history))
                                val=torch.bmm(prob,history.float()[None])
                                torch.testing.assert_close(result[13][:,row],val,atol=0,rtol=0,msg=lambda msg:f"n={len(history)} {msg}")
                            # Independent standalone 16-Cube path vs 18-Cube continuation.
                            fh,fx,fq,fp,fy=map(torch.empty_like,result[14][:5])
                            def bf(*shape):return fx.new_empty(*shape)
                            def fl(*shape):return fp.new_empty(*shape)
                            lut=e.luts[dev]
                            operands=[bf(6,32768),wa,fl(6,8192),bf(6,8192),wo,fl(6,5120),
                                fl(6,20480),ref_gates[24:48],ref_gates[:24],fh,bf(6,5120),fl(6,20480),packed[2],
                                fl(107,144),fl(24,144),fp,norm,fx,lut,fq,gate,up,fl(2,6,2304),
                                e.act[dev],bf(6,2304),sw,fy,result[13].bfloat16(),rope,result[0],ref_gates[48:],mi,mp]
                            e.spec.bind('target_mix6',operands,7,lut.numel())()
                            torch.testing.assert_close(result[14][:5],(fh,fx,fq,fp,fy),atol=0,rtol=0)
                            ref=torch.cat([torch.nn.functional.linear(r,router) for r in fx.float().view(6,-1).split(1)])
                            torch.testing.assert_close(result[14][5],ref,atol=0,rtol=0)
                            score=torch.nn.functional.softplus(ref).sqrt()
                            selection=(score+gb).topk(6).indices
                            prob=score.gather(1,selection)
                            prob=prob*1.5/(prob.sum(-1,keepdim=True)+1.e-20)
                            torch.testing.assert_close(result[14][6:],(selection,prob),atol=0,rtol=0)
                        torch.testing.assert_close(result[8].bfloat16().flatten(-2),torch.nn.functional.linear(qr,wb),atol=0,rtol=0)
            print('40-layer recurrent boundary exact',sym,fetch,'W2',use_w2,'transition',cross)
    tp.assert_healthy()
    del tp,e
