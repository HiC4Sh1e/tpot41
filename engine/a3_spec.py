"""TPOT41 A3 device-side speculative iteration primitives (single-rank full vocab)."""
import ctypes as C
from pathlib import Path
import torch
import torch_npu

class SpecA3:
    def __init__(self):
        self.lib = C.CDLL(str(Path(__file__).resolve().parents[1]/'csrc/a3/build/libspec_a3.so'))

    def bind(self, name, buffers, *params):
        fn = getattr(self.lib, 'run_ag_'+name)
        assert all(x.is_contiguous() and x.device.type=='npu' and x.device.index==torch.npu.current_device() for x in buffers)
        fn.argtypes = [C.c_void_p]*len(buffers)+[C.c_uint]*len(params)+[C.c_void_p]
        args = tuple(x.data_ptr() for x in buffers)+params
        def launch(refs=buffers):
            if fn(*args,torch.npu.current_stream().npu_stream):
                raise RuntimeError(name)
        return launch

class Markov5:
    def __init__(self, directory):
        import json
        from safetensors import safe_open
        path = Path(directory)
        files = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        def read(name):
            k = 'mtp.2.markov_head.'+name+'.weight'
            with safe_open(path/files[k],framework='pt') as f:
                return f.get_tensor(k).to('npu')
        self.embed, self.head = read('embed'), read('head')
        assert self.embed.shape == self.head.shape == (129280,256)

    def __call__(self, token, logits, block, tail_spec=None):
        block[:1].copy_(token)
        assert (logits.size(0)==5 or (tail_spec is None and logits.size(0)==7)) and block.numel()==logits.size(0)+1
        for i in range(logits.size(0)):
            x = torch.index_select(self.embed,0,block[i:i+1])
            bias = torch_npu.npu_linear(x,self.head)
            if i==4 and tail_spec is not None:
                assert logits.shape==(5,129280) and logits.dtype==torch.float32
                assert bias.dtype==torch.bfloat16 and bias.numel()==129280
                partial=logits.new_empty(32,8)
                tail_spec.bind('markov_part',[logits[i],bias,partial])()
                return partial
            torch.argmax(logits[i:i+1]+bias.float(),dim=-1,out=block[i+1:i+2])
