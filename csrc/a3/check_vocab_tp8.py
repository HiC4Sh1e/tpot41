"""Compare local argmax lanes with the unsplit kernel and a CPU reference."""
import torch
from engine.a3_spec import SpecA3

spec=SpecA3()
torch.manual_seed(41)
for case in range(3):
    scores=torch.randn(6,129280).bfloat16()
    if case==1:
        scores.zero_()
    if case==2:
        for row,idx in enumerate((0,16127,16128,112895,112896,129279)):
            scores[row,idx]=100
    full=scores.npu()
    base=full.new_empty(6,32,8,dtype=torch.float32)
    spec.bind('vocab_part',[full,base])()
    parts=[]
    for rank,w in enumerate(full.split([16128]*7+[16384],1)):
        part=base.new_empty(6,4,8)
        spec.bind('vocab_rank',[w.contiguous(),part],rank)()
        parts.append(part)
    joined=torch.cat(parts,1).cpu()
    assert torch.equal(joined.view(torch.int32),base.cpu().view(torch.int32))
    for lane,chunk in enumerate(scores.split([4032]*31+[4288],1)):
        values,indices=chunk.float().max(1)
        assert torch.equal(values,joined[:,lane,0])
        assert torch.equal(indices+lane*4032,joined.view(torch.int32)[:,lane,1].long())
    print('exact rank/lane values and global IDs',case,flush=True)
