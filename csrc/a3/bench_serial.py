"""Check both cached widths against independent single-row greedy on the same weights."""
from engine import a3_stream as engine
from engine.a3_stream import generate


def compare(m,args,ids):
    assert args.serial_verify and args.draft_cache and args.dspark
    for prompt in (args.prompt,'The capital of France is','def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return'):
        ids=m.tok.encode('<｜begin▁of▁sentence｜>'+prompt).ids
        for width in (0,5,7):
            print('case',width,repr(prompt))
            m.hash.history.fill_(m.hash.pad)
            m.rings.zero_()
            m.bank.zero_()
            for i,(r,kv,_) in m.state.items():
                m.state[i]=(r,kv,None)
            args.dspark=bool(width)
            m.draft_width=width or 5
            got=generate(m,args,ids)
            if not width:
                ref=got
                print('greedy',ref)
            else:
                assert got==ref,(got,ref)
                print('verified',width,len(got),repr(prompt))


if __name__=='__main__':
    engine.generate=compare
    engine.main()
