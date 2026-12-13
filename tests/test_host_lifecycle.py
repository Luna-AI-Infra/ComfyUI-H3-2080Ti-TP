"""CPU ownership tests; no model downloads or CUDA initialization."""
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType('lifecycle_test')
pkg.__path__ = [str(ROOT / 'multistream')]
sys.modules[pkg.__name__] = pkg
H = importlib.import_module('lifecycle_test.host_lifecycle')
spec = importlib.util.spec_from_file_location('memory_policy_test', ROOT / 'scripts/host_memory.py')
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


class LifecycleTests(unittest.TestCase):
    def test_visual_source_release_keeps_gpu_bytes_forward_and_second_image_reuse(self):
        comfy=types.ModuleType('comfy');comfy.__path__=[];mm=types.ModuleType('comfy.model_management')
        with patch.dict(sys.modules,{'comfy':comfy,'comfy.model_management':mm}):
            Q=importlib.import_module('lifecycle_test.qwen_stream')
        visual=torch.nn.Linear(4,3);transformer=types.SimpleNamespace(visual=visual)
        entry=types.SimpleNamespace(nranks=1,bytes=0,visual_pack=None)
        session=Q.Session(transformer,entry);session.devices=[torch.device('cpu')]
        x=torch.randn(2,4);expected=visual(x).detach();identity=id(visual.weight);events=[]
        class Ready:
            def record(self,stream):events.append('record')
            def synchronize(self):
                self_outer.assertIsNotNone(entry.visual_pack.host);events.append('copy_done')
        self_outer=self
        with patch.dict(os.environ,{'H3_HOST_MEMORY_PROFILE':'compact','H3_HOST_QWEN_RELEASE_VISION':'1'}),patch.object(Q,'allocate',side_effect=lambda n,**kw:torch.empty(n,dtype=torch.uint8)),patch.object(torch.cuda,'Event',side_effect=Ready),patch.object(torch.cuda,'current_stream',return_value=object()),patch.object(H,'trim_idle_pinned',side_effect=lambda:events.append('trim')),patch.object(Q,'Pack',wraps=Q.Pack) as build:
            first=session.visual(visual.forward,x);second=session.visual(visual.forward,x)
            self.assertTrue(torch.equal(first,expected));self.assertTrue(torch.equal(second,expected))
            self.assertEqual(build.call_count,1);self.assertIsNone(entry.visual_pack.host)
            self.assertEqual(id(visual.weight),identity);self.assertEqual(events,['record','copy_done','trim'])
            Q.CACHE=entry;session.visual_buffer=None
            with patch.object(Q,'trim_idle_pinned'):self.assertEqual(Q.release_completed(entry,session),0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_failed_visual_copy_fence_does_not_release_cpu_source(self):
        source=torch.ones(32,dtype=torch.uint8);pack=types.SimpleNamespace(host=source)
        def failed():raise RuntimeError('copy fence failed')
        with patch.object(H,'trim_idle_pinned') as trim:
            with self.assertRaisesRegex(RuntimeError,'copy fence failed'):
                H.release_pack_after_copy(pack,types.SimpleNamespace(synchronize=failed))
            trim.assert_not_called()
        self.assertIs(pack.host,source)

    def test_layer_sources_do_not_pack_all_layers_and_match_eager_bytes(self):
        # The reusable pack builder is the same on both paths. CUDA comm is
        # stubbed only because this test exercises CPU storage ownership.
        comfy=types.ModuleType('comfy');comfy.__path__=[]
        mm=types.ModuleType('comfy.model_management')
        norm=types.ModuleType('comfy.ldm.common_dit');norm.rms_norm=lambda *a:None
        rope=types.ModuleType('comfy.text_encoders.llama');rope.apply_rope=lambda *a:None
        comm=types.ModuleType('lifecycle_test.tp_comm');comm.PeerExchange=object
        with patch.dict(sys.modules,{'comfy':comfy,'comfy.model_management':mm,
                'comfy.ldm.common_dit':norm,'comfy.text_encoders.llama':rope,
                'lifecycle_test.tp_comm':comm}):
            Q=importlib.import_module('lifecycle_test.qwen_stream')
            T=importlib.import_module('lifecycle_test.qwen_tp')
        layers=[]
        for i in range(5):
            layer=torch.nn.Module();layer.self_attn=torch.nn.Module();layer.mlp=torch.nn.Module()
            layer.self_attn.merged_qkv=False;layer.self_attn.num_heads=4;layer.self_attn.num_kv_heads=2
            layer.mlp.merged_mlp=False
            for name in T.PROJECTIONS:
                owner,field=name.split('.')
                setattr(getattr(layer,owner),field,torch.nn.Linear(8,16,bias=False))
            layer.norm=torch.nn.LayerNorm(8);layers.append(layer)
        transformer=types.SimpleNamespace(model=types.SimpleNamespace(layers=layers))
        for nranks in (1,2):
            for rank in range(nranks):
                with patch.object(T,'Pack',wraps=Q.Pack) as build:
                    lazy=T.LayerSources(transformer,rank,nranks)
                    build.assert_not_called()
                with patch.object(Q,'allocate',side_effect=lambda n,**kw:torch.empty(n,dtype=torch.uint8)):
                    for i in (0,4):
                        pack=lazy[i];values=pack.bind(pack.host)
                        for name,spec in T.layer_items(layers[i],rank,nranks):
                            self.assertTrue(torch.equal(Q.native(values[name]),spec.cpu))
                        self.assertLessEqual(pack.host.numel(),lazy.capacity)
                    self.assertEqual(lazy.logical_bytes,5*lazy.capacity)
        self.assertFalse(torch.cuda.is_initialized())

    def test_budget_policy(self):
        for total, free, expected in [(64,56,'compact'), (128,120,'compact'),
                (256,90,'compact'), (160,128,'speed'), (256,200,'speed'),
                (None,None,'compact')]:
            report = dict(effective_total_bytes=None if total is None else total*2**30,
                          effective_available_bytes=None if free is None else free*2**30)
            self.assertEqual(M.select_lifecycle(report,'auto'),expected)
            self.assertEqual(M.select_lifecycle(report,'speed'),'speed')
        with self.assertRaises(ValueError): M.select_lifecycle({},'oops')

    def test_release_only_after_session_closed(self):
        # Import without requiring a ComfyUI installation on the test host.
        comfy = types.ModuleType('comfy'); comfy.__path__ = []
        mm = types.ModuleType('comfy.model_management')
        with patch.dict(sys.modules, {'comfy':comfy, 'comfy.model_management':mm}):
            Q = importlib.import_module('lifecycle_test.qwen_stream')
        entry = types.SimpleNamespace(bytes=24,packs=[[torch.arange(6)]],visual_pack=None)
        Q.CACHE = entry
        active = types.SimpleNamespace(banks=[object()],visual_buffer=None)
        with patch.object(Q,'trim_idle_pinned') as trim:
            with self.assertRaisesRegex(RuntimeError,'before copy streams close'):
                Q.release_completed(entry,active)
            self.assertIs(Q.CACHE,entry); trim.assert_not_called()
            active.banks = []
            self.assertEqual(Q.release_completed(entry,active),24)
            self.assertIsNone(Q.CACHE); self.assertEqual(entry.packs,[])
            trim.assert_called_once()
            with self.assertRaisesRegex(RuntimeError,'ownership changed'):
                Q.release_completed(entry,active)

    def test_trim_releases_only_allocator_idle_cache(self):
        with patch.object(torch._C,'_host_emptyCache',create=True) as trim:
            H.trim_idle_pinned(); trim.assert_called_once_with()
        self.assertFalse(torch.cuda.is_initialized())

    def test_private_discard_keeps_packed_bytes_and_input_model(self):
        import copy
        user = torch.nn.Sequential(torch.nn.Linear(9,12),torch.nn.LayerNorm(12))
        source = {k:v.clone() for k,v in user.state_dict().items()}
        private = copy.deepcopy(user)
        packs = {k:v.clone() for k,v in private.state_dict().items()}
        expected = sum(v.numel()*v.element_size() for v in private.state_dict().values())
        self.assertEqual(H.discard_private_blocks(private),expected)
        self.assertTrue(all(v.is_meta for v in private.state_dict().values()))
        for k,v in user.state_dict().items():
            self.assertTrue(torch.equal(v,source[k])); self.assertTrue(torch.equal(v,packs[k]))
        self.assertEqual(private[0].weight.shape,(12,9))


if __name__ == '__main__': unittest.main()
