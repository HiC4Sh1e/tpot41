"""AgentX native eight-row correctness and timing."""
from hybridrsi.align7 import Align
from engine.k7_replay import K7Replay
plan=model.plan40
chain=plan.chain
lookup=Align(prompts,model)
replay=K7Replay(model,chain.workers,chain.direct_launch)
mxkeep=[]
mxprogram=chain.split_leaders[41].__defaults__[0][-1]
assert mxprogram.stride()==(72,1)
pv_local=[(torch.empty(640*512,device=d),torch.empty(64*641,device=d)) for d in chain.devices]
mxkeep.append(pv_local)
for link,_ in chain.chain_links:
    with torch.npu.device(link.device):
        chain.qparts[link.device][0][42]=377|14848
        base=chain.pv_desc[link.device]
        assert base.numel()==14
        pvmap=torch.cat([base,base.new_tensor([t.data_ptr() for pair in pv_local for t in pair])])
        mxkeep.append(pvmap)
        assert pvmap.data_ptr()%64==0
        link[45]=pvmap.data_ptr()|4|8  # extended descriptor with local PV buffers
        old=chain.wo_parts[link.device][0]
        assert old.numel()==82 and old[41].item()==1 and old.data_ptr()==link[46].item()
        local=torch.empty((8,8192),dtype=torch.bfloat16,device=link.device)
        desc=torch.cat([old,old.new_tensor([local.data_ptr(),mxprogram.data_ptr()])])
        desc[41]=15
        mxkeep.append((desc,local))
        link[46]=desc.data_ptr()
        torch.npu.synchronize()
model.proposal=lookup.bind([2,1,5,26,0])
replay.select(chain,'both')
plan.sweep_mode='lazy'
import statistics
refs={r['ax']:r for r in map(json.loads,open('baseline07.jsonl')) if r['name']=='parallel'}
axes=[0,1,3,5,2,6]
def setopt(mask,ctl):
    for link,_ in chain.chain_links:
        with torch.npu.device(link.device):
            chain.qparts[link.device][0][42]=377|mask
            b=chain.inbox[link.device.index]
            b[129:136].zero_()
            b[129]=ctl
            torch.npu.synchronize()
def trial(name,mask,ctl=0,reverse=False,idx=None):
    setopt(mask,ctl)
    group=[]
    for i in (idx if idx!=None else reversed(range(6)) if reverse else range(6)):
        plan.sweep_log=[]
        test(i)
        r=records[-1].copy()
        ax=axes[i]
        r['sha']=hashlib.sha256(json.dumps(r.pop('token_ids')).encode()).hexdigest()
        print("check",ax,r["tpot_ms"],r["commits"][:15],refs[ax]["commits"][:15],flush=True)
        assert all(refs[ax][k]==r[k] for k in ('sha','commits','prompt_digest'))
        assert plan.sweep_log==[1 for n in r['commits']]
        r.update(ax=ax,passes=plan.sweep_log,mask=mask,ctl=ctl,name=name)
        group.append(r['tpot_ms'])
        with open(os.environ['K7_OUTPUT'],'a') as out: print(json.dumps(r),file=out)
    chain.assert_healthy()
    print('TRIAL',name,mask,ctl,statistics.mean(group),group,flush=True)
    return statistics.mean(group)
mode=os.getenv('K7_HEAD8') or 'stock'
print('CONFIG',mode,args.model,[len(p) for p in prompts],flush=True)
trial('warm',14848,idx=[5])
trial(mode,14848)
trial(mode+'R',14848,reverse=True)
if mode!='stock':
    print('verified head',model.head8.mode,model.head8.calls,flush=True)
    assert model.head8.mode==mode and model.head8.calls>=335
print('K7 PASS',mode,flush=True)
program=chain.split_leaders[41].__defaults__[0][-1]
assert program[40,63].item()==0
ticks=torch.zeros(41*8+40*6,device=program.device,dtype=torch.long)
events=[]
samples=[]
def wrap(obj,key):
    f=getattr(obj,key)
    def timed(*a,**kw):
        x,y=[torch.npu.Event(enable_timing=True) for _ in range(2)]
        x.record()
        r=f(*a,**kw)
        y.record()
        events.append((key,x,y))
        if key=='launch_tile': samples.append(ticks.clone())
        return r
    setattr(obj,key,timed)
for key in ['draft','proposal','verify_eight','forward','draft_start']:
    if getattr(model,key,None):wrap(model,key)
wrap(plan,'launch_tile')
program[40,63]=ticks.data_ptr()|1
try:
    for i,ax in enumerate(axes):
        samples.clear()
        events.clear()
        trial('prof',14848,idx=[i])
        torch.npu.synchronize()
        parts={}
        for k,x,y in events: parts.setdefault(k,[]).append(x.elapsed_time(y))
        rows=torch.stack(samples).cpu()
        assert len(rows)==len(records[-1]['commits'])
        print('PROFILE',ax,{k:(len(v),round(sum(v)/len(rows),4)) for k,v in parts.items()},flush=True)
        Path('latency07_%d.json'%ax).write_text(json.dumps(dict(parts=parts,raw=rows.tolist(),commits=records[-1]['commits'],gaps=records[-1]['gaps'])))
finally:
    program[40,63]=0
    torch.npu.synchronize()
print('K7 PASS latency',flush=True)
