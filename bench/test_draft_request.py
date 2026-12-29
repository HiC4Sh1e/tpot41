"""No NPU required. Test admission and graph buffer ownership with CPU tensors."""
from types import SimpleNamespace as NS
import unittest

import torch

from engine.backbone import TPOTEngine, _draft_request_snapshot, _DRAFT_REQUEST_FIELDS, _init_draft_request
from engine.ops_ffn import draft_schema
from engine.backbone import _draft_request_policy


def example():
    stages=[]
    for i in range(3):
        shapes=draft_schema(5)
        for name,dim in dict(sa=(2,20,128),dsa=(48,128),up=(15,32,576),down=(25,5120)).items():
            shapes[name]=(shapes[name][0],dim)
        v={name:torch.full(shapes[name][1],i+1,dtype=shapes[name][0])
           for name in _DRAFT_REQUEST_FIELDS}
        # Make sure reference weights and the quantizer table are never copied.
        v.update(gate=torch.ones(2),bias=torch.ones(2),table=torch.ones(2))
        stages.append((v,None,None))
    return NS(stages=stages,use_mx4_direct=True)


class DraftAdmission(unittest.TestCase):
    def setUp(self):
        e=self.e=NS(draft_moe=example(),g_cursor=torch.ones(1,dtype=torch.int32),
                    g_token=torch.zeros((1,1),dtype=torch.long),g_tails=torch.ones(3,1,1,5120))
        e._draft_request_seed=_draft_request_snapshot(e.draft_moe)

    def test_restore_preserves_addresses_and_only_selected_fields(self):
        e=self.e
        addresses={(i,k):t.data_ptr() for i,(v,_,_) in enumerate(e.draft_moe.stages) for k,t in v.items()}
        for n in (7168,525312):
            for v,_,_ in e.draft_moe.stages:
                for t in v.values():
                    t.fill_(19)
            TPOTEngine._seed_graph_state(e,n,torch.tensor([[73]]))
            for i,(v,_,_) in enumerate(e.draft_moe.stages):
                for k,t in v.items():
                    self.assertEqual(addresses[i,k],t.data_ptr())
                    self.assertTrue(torch.all(t==(19 if k in ("gate","bias","table") else i+1)))
            self.assertEqual(e.g_cursor.item(),n)
            self.assertEqual(e.g_token.item(),73)
            self.assertFalse(e.g_tails.any())
        self.assertEqual(sum(t.nbytes for stage in e._draft_request_seed for t in stage),7321632)

    def test_lane_uses_own_destinations_and_preserves_odd_tail(self):
        e=self.e
        parent=e.draft_moe
        e.draft_moe=example()
        e.model=NS(layers=[NS(attn=NS(tail=torch.full((1,1,5120),float(i)))) for i in range(40)])
        parent.stages[0][0]["ids"].fill_(-2)
        e.draft_moe.stages[0][0]["ids"].fill_(-1)
        TPOTEngine._seed_graph_state(e,7133,torch.tensor([[9]]))
        self.assertEqual(e.g_tails[:,0,0,0].tolist(),[2,8,14])
        self.assertTrue(torch.all(parent.stages[0][0]["ids"]==-2))
        self.assertTrue(torch.all(e.draft_moe.stages[0][0]["ids"]==1))

    def test_initialize_volatile_fields_and_scale_padding(self):
        model=self.e.draft_moe
        self.assertTrue(_init_draft_request(model,True,"1"))
        for v,_,_ in model.stages:
            for k,t in v.items():
                expected=1 if k in ("gate","bias","table") else 127 if k in ("sa","dsa") else 0
                self.assertTrue(torch.all(t==expected),k)

    def test_auto_requires_known_library(self):
        for layer in (None, NS(lib=NS()), NS(lib=NS(ag_je_draft_scratch_version=lambda: 0)),
                      NS(lib=NS(ag_je_draft_scratch_version=lambda: 2))):
            self.assertEqual(_draft_request_policy(layer, "auto"), "1")
            self.assertEqual(_draft_request_policy(layer, "0"), "0")
        fixed=NS(lib=NS(ag_je_draft_scratch_version=lambda: 1))
        self.assertEqual(_draft_request_policy(fixed, "auto"), "0")
        self.assertEqual(_draft_request_policy(fixed, "1"), "1")
        with self.assertRaises(ValueError):
            _draft_request_policy(fixed, "off")

    def test_sync_kernel_admits_without_ffn_reads_or_copies(self):
        e=self.e
        e._draft_request_seed=()
        # Any access to a scratch stage or snapshot would fail.
        e.draft_moe=object()
        for n in (7168,525312):
            TPOTEngine._seed_graph_state(e,n,torch.tensor([[11]]))
            self.assertEqual((e.g_cursor.item(),e.g_token.item()),(n,11))

    def test_opt_out_and_no_other_modes(self):
        e=self.e
        self.assertFalse(_init_draft_request(e.draft_moe,False,"1"))
        self.assertFalse(_init_draft_request(e.draft_moe,True,"0"))
        with self.assertRaises(ValueError):
            _init_draft_request(e.draft_moe,True,"unexpected")
        e.draft_moe.use_mx4_direct=False
        self.assertFalse(_init_draft_request(e.draft_moe,True,"1"))
        e._draft_request_seed=()
        e.draft_moe.stages[1][0]["shared"].zero_()
        TPOTEngine._seed_graph_state(e,7168,torch.tensor([[7]]))
        self.assertFalse(e.draft_moe.stages[1][0]["shared"].any())
