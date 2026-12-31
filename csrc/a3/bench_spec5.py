"""Compare A5-style K=5 cached DSpark against full-history replay on A3."""
from engine import a3_stream as engine
from engine.a3_stream import generate


def compare(m,args,ids):
    assert args.dspark and args.fp4_moe and args.draft_cache and args.fused_vocab_seed
    assert args.fused_markov_input and args.fused_draft_tail
    for prompt in (args.prompt,'The capital of France is','def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return'):
        ids=m.tok.encode('<｜begin▁of▁sentence｜>'+prompt).ids
        expected=None
        for mode in ('reference','cached','repeat'):
            print('case',mode,repr(prompt))
            m.hash.history.fill_(m.hash.pad)
            m.rings.zero_()
            m.bank.zero_()
            for i,(r,kv,_) in m.state.items():
                m.state[i]=(r,kv,None)
            m.draft_cache=mode!='reference'
            got=generate(m,args,ids)
            if expected is None:
                expected=got
            assert expected==got


if __name__=='__main__':
    engine.generate=compare
    engine.main()
