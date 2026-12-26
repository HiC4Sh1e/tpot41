"""CPU reference for the TP8 L20/C2 history split. Input is native ordered codes.

No alternative dot product, quantizer or approximate tie handling. This is a
correctness oracle, *not* an NPU implementation or a latency benchmark.
"""
import numpy as np


def bounds(pos, ratio, ranks=8):
    """Same 128-record cuts on all six rows, including empty slices."""
    if not 0 <= pos <= 526842 or ratio not in (1, 2) or ranks != 8:
        raise ValueError("requires TP8 and a valid T6 cursor")
    tiles = ((pos+6)//ratio + 127)//128
    return np.arange(9, dtype=np.int64)*tiles//ranks*128


def first_k(scores, ids, k):
    """Rank by descending integer score then ascending logical id, return sorted ids."""
    if len(ids) <= k:
        return ids
    cut = np.partition(scores, len(scores)-k)[len(scores)-k]
    best = ids[scores > cut]
    ties = ids[scores == cut][:k-len(best)]
    return np.sort(np.concatenate([best,ties]))


def select(codes, pos, ratio, *, split=True):
    """Return per-row token IDs and, for L20, the full allowed block set."""
    edges = bounds(pos, ratio)
    if not split:
        edges = np.array([0,edges[-1]])
    if (codes.ndim != 2 or codes.shape[0] != 6 or codes.dtype != np.int32
            or codes.shape[1] < (pos+6)//ratio):
        raise ValueError("bad score plane")
    picks, blocks = [], []
    for row in range(6):
        m = (pos+row+1)//ratio
        score = codes[row,:m]
        if np.any(score<0) or np.any(score>65535):
            raise ValueError("invalid BF16 score code in live range")
        if ratio == 1 and m:
            # Latest block is reserved even for a full final block.
            maxima = np.maximum.reduceat(score, np.arange(0,m,8))
            maxima[-1] = 65536
        for width,k,dest in ((1,512,picks),(8,2048,blocks)):
            if ratio == 2 and width == 8:
                continue
            s = score if width == 1 or not m else maxima
            partials = []
            for start,end in zip(edges[:-1]//width,edges[1:]//width):
                stop = min(end,len(s))
                ids = np.arange(start,stop,dtype=np.int32)
                partials.append(first_k(s[start:stop], ids, k))
            union = np.concatenate(partials)
            dest.append(first_k(s[union],union,k))
    return picks,blocks


def verify(plane, pos, ratio, picks, mask=None):
    ids, used = select(plane, pos, ratio)
    if any(len(x)!=512 for x in ids) or picks.shape!=(6,512):
        raise ValueError("trace audit needs 512 live items")
    diff = [int(np.count_nonzero(a!=b)) for a,b in zip(ids,picks)]
    bdiff=[]
    if ratio == 1:
        if mask is None or mask.shape != (6,(pos+13)//8):
            raise ValueError("need L20 allowed mask")
        bdiff = [int(np.setxor1d(v,np.flatnonzero(m>0)).size) for v,m in zip(used,mask)]
    return {"token_differences":diff,"block_symmetric_difference":bdiff,"ok":not any(diff+bdiff)}
