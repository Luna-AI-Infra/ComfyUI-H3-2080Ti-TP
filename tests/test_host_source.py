"""Exact values, fallback forward, ownership and transactional source backing."""
import gc,importlib,os,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[1]
pkg=types.ModuleType('source_test');pkg.__path__=[str(ROOT/'multistream')];sys.modules[pkg.__name__]=pkg
S=importlib.import_module('source_test.host_source')


class SourceTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform=='linux','reclaimable source mappings require Linux')
    def test_exact_fallback_identity_and_remap_after_parameter_replacement(self):
        model=torch.nn.Sequential(torch.nn.Linear(8,12),torch.nn.LayerNorm(12)).requires_grad_(False)
        x=torch.randn(3,8);expected=model(x);ids=[id(t) for t in model.parameters()]
        values={n:t.clone() for n,t in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder,patch.object(sys,'platform','linux'):
            self.assertGreater(S.offload_decoder(model,folder),0)
            self.assertEqual(ids,[id(t) for t in model.parameters()])
            self.assertTrue(torch.equal(expected,model(x)))
            self.assertEqual(S.offload_decoder(model,folder),0)
            for n,t in model.state_dict().items():self.assertTrue(torch.equal(values[n],t))
            p=next(model.parameters());p.data=p.clone()
            self.assertGreater(S.offload_decoder(model,folder),0)
            self.assertTrue(torch.equal(expected,model(x)))
            del p,model;gc.collect()
        self.assertFalse(torch.cuda.is_initialized())

    @unittest.skipUnless(sys.platform=='linux','reclaimable source mappings require Linux')
    def test_failed_write_leaves_sources_unchanged(self):
        model=torch.nn.Linear(8,12).requires_grad_(False)
        pointers=[t.data_ptr() for t in model.parameters()]
        with tempfile.TemporaryDirectory() as folder,patch.object(sys,'platform','linux'):
            with patch.object(S,'flush',side_effect=OSError('scratch write failed')):
                with self.assertRaisesRegex(OSError,'scratch write failed'):S.offload_decoder(model,folder)
            self.assertEqual(pointers,[t.data_ptr() for t in model.parameters()])
            self.assertFalse(hasattr(model,'_h3_host_source_backing'))

    def test_rejects_training_and_shared_storage_before_allocating(self):
        with patch.object(S,'allocate') as allocate:
            with self.assertRaisesRegex(ValueError,'inference-only'):S.offload_decoder(torch.nn.Linear(2,2),'unused')
            model=torch.nn.Module();raw=torch.ones(4)
            model.a=torch.nn.Parameter(raw,requires_grad=False);model.b=torch.nn.Parameter(raw,requires_grad=False)
            with self.assertRaisesRegex(ValueError,'aliased'):S.offload_decoder(model,'unused')
            allocate.assert_not_called()


if __name__=='__main__':unittest.main()
