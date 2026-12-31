"""Freeze one prompt, collect A5 output under torchrun, and compare with A3 K5."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def digest(ids):
    if not ids or any(type(t) is not int or not 0 <= t < 129280 for t in ids):
        raise ValueError("expected a list of vocabulary token IDs")
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def prompt(tok, size, path=None):
    if path:
        ids = json.loads(Path(path).read_text())
    else:
        body = tok.encode(Path("engine/backbone.py").read_text()).ids
        suffix = tok.encode("\n# Explain how causal attention works in the code above.\n").ids
        prefix = tok.encode("<｜begin▁of▁sentence｜>code context").ids[:1]
        ids = prefix + (body * (1 + size // len(body)))[:size-1-len(suffix)] + suffix
    if not isinstance(ids, list) or len(ids) != size:
        raise ValueError("unexpected prefix length")
    print("prefix sha256", digest(ids), flush=True)
    return ids


def kv_digest(rings, pos, count):
    """Hash committed input rows in time order, independent of ring wrap."""
    import torch
    if tuple(rings.shape)!=(40,1,128,512) or not 1<=count<=6:
        raise ValueError("invalid KV ring shape or commit length")
    if rings.device.type=="npu":
        # A5 enqueues lookahead on a separate stream. Only hash the
        # committed slots, never speculative rows from the following step.
        torch.npu.synchronize()
    rows=torch.cat([rings[:,:,i%128:i%128+1] for i in range(pos,pos+count)],dim=2)
    raw=rows.contiguous().view(torch.uint8).cpu().numpy()
    return [hashlib.sha256(layer.tobytes()).hexdigest() for layer in raw]


def collect(engine, ids, count, check_kv=False):
    layers=[]
    tokens, commits = [], []
    done = False
    base=getattr(engine,"start_pos",0)
    if len(ids)<=base or (hasattr(engine,"stop_pos") and len(ids)+count+16>engine.stop_pos):
        raise ValueError("frozen prompt would be empty or truncated")
    for chunk, final, _ in engine.generate_stream(ids[base:], max_new_tokens=count):
        if done or (not tokens and len(chunk) != 1) or not 1 <= len(chunk) <= 6:
            raise ValueError("expected prefill token followed by K5 rounds")
        if tokens:
            if check_kv:
                layers.append(kv_digest(engine.journal.rings,len(ids)+len(tokens)-1,len(chunk)))
            commits.append(len(chunk))
        tokens.extend(chunk)
        done = final
    if not done or len(tokens) != count:
        raise ValueError("incomplete A5 trace or early EOS")
    digest(tokens)
    result=dict(prefix_sha256=digest(ids), tokens=tokens, commits=commits)
    if check_kv:
        result["kv_sha256"]=layers
    return result


def capture(args):
    import torch
    import torch_npu
    import torch.distributed as dist
    from engine import TPOTEngine
    ids = prompt(None, args.prefix, args.input)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 8:
            raise ValueError("A5 TP8 requires eight ranks")
        # TPOTEngine always prefills a private 1024-token prefix. Replace it
        # during construction so both devices see the very same logical IDs.
        from engine import backbone
        from unittest.mock import patch
        base=backbone.BASE_POS
        if len(ids)<=base:
            raise ValueError("A5 capture requires a suffix after BASE_POS")
        with patch.object(backbone,"_build_base_prefix_ids",return_value=ids[:base]):
            engine = TPOTEngine(args.model, max_seq_len=args.capacity)
        try:
            result = collect(engine, ids, args.tokens, args.kv)
            if dist.get_rank() == 0:
                args.output.write_text(json.dumps(result))
        finally:
            engine.close()
    finally:
        dist.destroy_process_group()


def compare(log, trace, prefix, tokens, repeats):
    from audit_context import audit
    keys = [line.split()[-1] for line in log.read_text(errors="replace").splitlines()
            if line.startswith("prefix sha256 ")]
    if keys != [trace["prefix_sha256"]]:
        raise ValueError("missing or different prompt hash")
    actual = audit(log, prefix, tokens, repeats)
    for name, values in zip(("tokens", "commits"), actual):
        expected = trace[name]
        if expected != values:
            i = next((i for i, pair in enumerate(zip(expected, values)) if pair[0] != pair[1]),
                     min(len(expected), len(values)))
            raise ValueError((name, i, "A5", expected[i:i+1], "A3", values[i:i+1]))
    if "kv_sha256" in trace:
        rows=[s.split()[2:] for s in log.read_text(errors="replace").splitlines()
              if s.startswith("kv sha256 ")]
        expected=trace["kv_sha256"]
        if len(rows)!=len(expected) or len(rows)!=len(trace["commits"]):
            raise ValueError("missing KV steps")
        pos=prefix
        for row,ref,n in zip(rows,expected,trace["commits"]):
            if row[:2]!=[str(pos),str(n)] or len(row)!=42 or len(ref)!=40:
                raise ValueError(("invalid KV step",pos))
            for layer,(a,b) in enumerate(zip(row[2:],ref)):
                if a!=b or len(bytes.fromhex(a))!=32:
                    raise ValueError(("KV mismatch",pos,layer))
            pos+=n
        print("A5/A3 committed KV rows match at all 40 layers")
    print("A5/A3 tokens and commit boundaries match")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["freeze", "capture", "compare"])
    p.add_argument("input", type=Path, help="A3 log for compare, prompt JSON otherwise")
    p.add_argument("--output", type=Path, default=Path("a5-trace.json"))
    p.add_argument("--prefix", type=int, default=16384)
    p.add_argument("--tokens", type=int, default=1000)
    p.add_argument("--capacity", type=int, default=524288)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--model", default="/model")
    p.add_argument("--kv", action="store_true", help="capture committed KV digests")
    args = p.parse_args()
    if args.mode == "freeze":
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(Path(args.model)/"tokenizer.json"))
        args.input.write_text(json.dumps(prompt(tok, args.prefix)))
    elif args.mode == "capture":
        capture(args)
    else:
        compare(args.input, json.loads(args.output.read_text()), args.prefix, args.tokens, args.repeats)
