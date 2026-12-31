"""Reuse resident target weights over three pairs of short greedy prompts."""
from engine import a3_stream
from engine.a3_stream import generate


def repeat(model,args,ids):
    assert args.fp4_moe and 1 < args.tokens <= 128
    first={}
    for trial in range(3):
        for prompt in (args.prompt, "The capital of France is"):
            print("trial",trial,"fp4",prompt,flush=True)
            model.hash.history.fill_(model.hash.pad)
            model.rings.zero_()
            model.bank.zero_()
            for i,(ring,kv,_) in model.state.items():
                model.state[i]=(ring,kv,None)
            tokens=model.tok.encode('<｜begin▁of▁sentence｜>'+prompt).ids
            assert len(tokens)+args.tokens<=512
            got=generate(model,args,tokens)
            assert got==first.setdefault(prompt,got), (trial,prompt,got)


if __name__=="__main__":
    a3_stream.generate=repeat
    a3_stream.main()
