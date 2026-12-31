"""Compare fused commit and all mutable cache state to three original kernels."""
import os
import torch
import torch_npu
from engine.a3_spec import SpecA3


@torch.inference_mode()
def main():
    torch.npu.set_device(int(os.getenv('TEST_DEVICE','15')))
    torch.set_num_threads(8)
    torch.manual_seed(41)
    spec=SpecA3()
    from engine.a3_mx import calibrate
    from engine.backbone import _quant
    lut=calibrate().npu()
    cap=512
    def rand(n):
        return torch.randn(n).bfloat16().npu()
    journal=rand(6*(40*512+4*640))
    table=torch.arange(256).long().npu()
    saved=table[80:83].clone()
    block=table[10:16].clone()
    inputs=rand((3,6,5120))
    rope=torch.zeros(cap,64,device='npu')
    initial=[rand(40*128*512),rand(5*cap//2*640),table[:3].clone(),rand(3*5120)]
    count=0
    for pos in (0,125,128,505,506):
        for first in range(6):
            target=table[11:17].clone()
            target[first:]+=30
            scores=rand((6,129280))
            scores[:,129279]=100
            scores.scatter_(1,target[:,None],100.)
            assert torch.equal(scores.float().argmax(1),target)
            partial=rope.new_empty(6,32,8)
            spec.bind('vocab_part',[scores,partial])()
            for rem in range(1,7):
                args=(6,cap,pos,pos+rem)
                cursor=torch.tensor([pos],dtype=torch.int32).npu()
                taps=rand((1,6,15360))
                seed=torch.empty_like(taps)
                def prepare(fused):
                    ring,bank,history,tails=state=[x.clone() for x in initial]
                    keep=cursor.new_empty(8)
                    buffers=[ring,bank,journal,history,saved,table,block,cursor,keep,
                             rope,rope[:5],*inputs.unbind(),tails]
                    if fused==3:
                        launch=spec.bind('vocab_seed',buffers+[partial,taps,seed,lut],lut.numel(),*args)
                    elif fused==2:
                        launch=spec.bind('verify_seed',buffers+[target,taps,seed,lut],lut.numel(),*args)
                    elif fused:
                        launch=spec.bind('verify_restore',buffers+[target],*args)
                    else:
                        accepted,log=keep[1:2],cursor.new_empty(6)
                        token,words=block[:1].clone(),torch.empty_like(block)
                        decide=spec.bind('spec_decide',[block,target,cursor,keep,accepted,log],6,pos,pos+rem)
                        restore=spec.bind('graph_journal',buffers,*args,1)
                        publish=spec.bind('spec_publish',[target,cursor,keep,token,words,token,log],6,pos,pos+rem)
                        def launch():
                            decide()
                            restore()
                            publish()
                    launch()
                    n=min(first+1,rem)
                    assert keep[:2].tolist()==[n,min(first,n)]
                    output=keep[2:].tolist()[:n] if fused else words[:n].tolist()
                    assert output==target[:n].tolist()
                    return state
                new=prepare(True)
                seeded=prepare(2)
                torch.testing.assert_close(seed.cpu(),_quant(taps).cpu(),rtol=0,atol=0)
                seed.zero_()
                vocab=prepare(3)
                torch.testing.assert_close(seed.cpu(),_quant(taps).cpu(),rtol=0,atol=0)
                old=prepare(False)
                for i,(a,b) in enumerate(zip(new,old)):
                    assert torch.equal(vocab[i].cpu(),b.cpu()),(pos,first,rem,i)
                    assert torch.equal(seeded[i].cpu(),b.cpu()),(pos,first,rem,i)
                    assert torch.equal(a.cpu(),b.cpu()),(pos,first,rem,i)
                count+=1
        print('position',pos,'passed',count)


if __name__=='__main__':
    main()
