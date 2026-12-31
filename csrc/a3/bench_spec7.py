"""Compare K7 against serial verification on one prefill. Run with PYTHONPATH=.
Use --prompt-ids for a JSON token list. Set A3_CONTEXT
to cover the input, output and seven speculative slots.
"""
import os
import hashlib, json
import statistics
import time

# Bound direct Python launches as well as the batch runner, before importing torch.
if __name__ == "__main__":
    allocation="0,1,2,3,4,5,6,7"
    for key in ("K7_DEVICES","ASCEND_RT_VISIBLE_DEVICES"):
        if os.environ.setdefault(key,allocation)!=allocation:
            raise SystemExit(f"TPOT41 K7 requires devices 0-7, got {key}={os.environ[key]}")
    # Keep direct runs and per-experiment cache directories on the same device lock.
    import fcntl
    from pathlib import Path
    lock_dir = Path(__file__).resolve().parents[2] / "a3_runtime/results/k7cache"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = (lock_dir / "devices.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)

import torch
from engine import a3_stream as stream


def benchmark(model, args, ids):
    if args.draft_width != 7 or not args.draft_cache or args.serial_verify:
        raise ValueError("use --dspark --draft-width 7 --draft-cache without --serial-verify")
    rounds = int(os.getenv("K7_ROUNDS", "5"))
    if not ids or rounds < 1 or args.tokens < 2 or len(ids)+args.tokens+7 > model.cfg.max_seq_len:
        raise ValueError("check prompt, rounds, --tokens and A3_CONTEXT")
    print("K7 devices",os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),flush=True)
    model.start = time.monotonic()
    chunk=int(os.getenv("A3_PREFILL_CHUNK","512"))
    key=(ids,args.model,model.cfg.max_seq_len,chunk,os.getenv("K7_BATCH_PREFILL"),args.fast_draft,args.fp4_moe)
    cache=os.getenv("K7_CACHE")
    if cache:
        cache=os.path.join(cache,hashlib.sha256(json.dumps(key).encode()).hexdigest()+".pt")
    if cache and os.path.isfile(cache):
        anchor,h,r,history,bank,tails=torch.load(cache,map_location="cpu",weights_only=True)
        from engine.backbone import _rope_table
        if ("rope",False) not in model.shared:
            model.shared[("rope",False)]=_rope_table(model.cfg,False,model.rings.device)
        for i,(ring,kv,_) in model.state.items():
            model.state[i]=(ring,kv,None)
        model.rings.copy_(r)
        model.hash.history.copy_(history)
        model.bank.copy_(bank)
        for i,t in tails.items():
            model.state[i]=(*model.state[i][:2],t.npu())
        seed=anchor,h.npu()
    else:
        anchor=stream.prefill_chunks(model,ids,chunk)
        seed=anchor,model.taps[:,-model.cfg.window_size:].clone()
        if cache:
            tails={i:v[2].cpu() for i,v in model.state.items() if v[2] is not None}
            torch.save((anchor,seed[1].cpu(),model.rings.cpu(),model.hash.history.cpu(),
                        model.bank.cpu(),tails),cache+".tmp")
            os.replace(cache+".tmp",cache)
    print("prefix ready",len(ids),anchor,flush=True)
    rings, history = model.rings.clone(), model.hash.history.clone()
    # Restore even speculative suffixes outside the measured decode window.
    bank=model.bank.clone()
    state = {i:(r, kv, None if tail is None else tail.clone())
             for i,(r,kv,tail) in model.state.items()}
    times = []
    def restore():
        model.rings.copy_(rings)
        model.hash.history.copy_(history)
        model.bank.copy_(bank)
        model.state = {i:(r, kv, None if tail is None else tail.clone())
                       for i,(r,kv,tail) in state.items()}
    def diagnose():
        # Isolated reproducer after failure. Never part of a timed run.
        import copy
        trace=copy.copy(args)
        trace.tokens=min(args.tokens,17)
        prior=os.environ.get("K7_TRACE")
        try:
            os.environ["K7_TRACE"]="1"
            for trace.serial_verify in (True,False,False):
                restore()
                print("diagnostic serial",trace.serial_verify,flush=True)
                stream.generate(model,trace,ids,seed=seed)
        finally:
            if prior is None:
                os.environ.pop("K7_TRACE",None)
            else:
                os.environ["K7_TRACE"]=prior

    for run in range(-1, rounds+1):
        restore()
        args.serial_verify = run == -1
        stats = {}
        torch.npu.synchronize()
        output = stream.generate(model, args, ids, seed=seed, metrics=stats)
        if run == -1:
            reference = output, stats["commits"]
            if cache:
                baseline=cache+f".{args.tokens}.{int(args.ignore_eos)}.json"
                if os.path.exists(baseline):
                    with open(baseline) as f:
                        expected=json.load(f)
                    if expected!=list(reference):
                        diagnose()
                        raise AssertionError(f"serial differs from saved baseline: {reference}, expected {expected}")
                elif not args.draft_chain and not args.target_tp8:
                    with open(baseline,"x") as f:
                        json.dump(reference,f)
        elif (output, stats["commits"]) != reference:
            diagnose()
            raise AssertionError(f"K7 mismatch in round {run}: {output}, {stats}, expected {reference}")
        elif run:
            times.append(stats["ms"])
        print("K7 check", run, len(ids), len(output), stats, flush=True)
    print("K7 PASS mean ms/token", statistics.mean(times), "rounds", times)


if __name__ == "__main__":
    def batch(model,args,ids):
        import contextlib
        from pathlib import Path
        names=os.getenv("K7_SAMPLES","").split()
        if not names:
            return benchmark(model,args,ids)
        stage=os.environ["K7_ONLY"]
        base=Path(args.prompt_ids).parent
        for name in names:
            path=base.parent/"batch7"/f"{name}-{stage}.log"
            if path.exists() and "K7 PASS " in path.read_text(errors="replace"):
                continue
            print("begin",stage,name,flush=True)
            sample=json.loads((base/f"{name}.json").read_text())
            with path.open("w") as log,contextlib.redirect_stdout(log):
                args.serial_verify=False
                benchmark(model,args,sample)
                model.resident.tp.assert_healthy()
            print("passed",stage,name,flush=True)
    stream.main(batch)
