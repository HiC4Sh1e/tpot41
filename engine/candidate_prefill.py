"""Single-request C1 reindex: keep the original logical width for TopK."""
import torch


def candidate_rows(heads: int, blocks: int, size: int) -> int:
    """Tile the compact product within the same 8M-element dot budget."""
    return max(1, min(16, (1 << 23) // (heads * blocks * size)))


def candidate_scores(q, keys, gain, blocks, size=8):
    """q [1,T,H,D], blocks [1,T,C], unique *logical* blocks for each row.

    Reconstruct the original score plane before causal masking and topk. In
    particular, torch.topk(sorted=False) can depend on the original width.
    """
    batch, rows, heads, d = q.shape
    width = keys.size(1)
    if batch != 1 or size != 8 or width % size or rows > 16:
        raise ValueError("requires one aligned C1 request and a <=16 row tile")
    count = blocks.size(-1)
    ids = blocks.reshape(rows, count).long()
    packed = keys.reshape(-1, size * d).index_select(0, ids.reshape(-1))
    dot = torch.bmm(q[0], packed.view(rows, count*size, d).transpose(1, 2))
    small = (dot.relu_().view(1, rows, heads, count*size) * gain[...,None]).sum(2)
    scores = small.new_full((1,rows,width), -torch.inf)
    # The block dimension uses original coordinates. No candidate-order tie break.
    scores.view(1,rows,-1,size).scatter_(2, blocks.long().unsqueeze(-1).expand(-1,-1,-1,size),
                                      small.view(1,rows,count,size))
    return scores
