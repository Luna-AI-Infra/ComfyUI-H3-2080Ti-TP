"""CPU parity of the actual staged VAE pack, including fields across chunks."""
import ast,gc,importlib,os,sys,types,unittest,weakref,copy
from pathlib import Path
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[1]
pkg=types.ModuleType('segmented_test');pkg.__path__=[str(ROOT/'multistream')];sys.modules[pkg.__name__]=pkg
S=importlib.import_module('segmented_test.segmented_host')

class SegmentedTests(unittest.TestCase):
    def make(self,n,**kw):return S.SegmentedHost(n,pin_memory=False,maximum=256,**kw)
    def test_real_sizes_avoid_rounding_without_large_allocations(self):
        sizes=(2430346768,2417623936)
        for n in sizes:
            chunks=list(S.chunk_sizes(n))
            self.assertEqual(sum(chunks),n)
            self.assertTrue(all(x<=2**30 and not x & (x-1) for x in chunks))
        self.assertEqual(sum(2**((n-1).bit_length()) for n in sizes)-sum(sizes),3741963888)
    def test_actual_pack_fields_boundaries_and_forward(self):
        tree=ast.parse((ROOT/'multistream/vae_staging.py').read_text())
        fields=('qw','qb','ow','ob','fw','fb','dw','db','n1','n2','s1','s2','qscale')
        ns=dict(copy=copy,FIELDS=fields,SegmentedHost=lambda n:self.make(n),segmented_enabled=S.enabled,
                allocate=lambda n,**kw:torch.empty(n,dtype=torch.uint8),write_field=S.write_field,flush=lambda h:None)
        exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='Pack'],type_ignores=[]),'actual_pack','exec'),ns)
        blocks=[types.SimpleNamespace(**{f:torch.arange(195,dtype=torch.float32).reshape(15,13)+i for f in fields}) for i in (0,1)]
        boundaries=[('bias',torch.arange(15,dtype=torch.float32))]
        with patch.dict(os.environ,{'H3_HOST_VAE_SEGMENTED':'0'}):a=ns['Pack'](blocks,boundaries)
        with patch.dict(os.environ,{'H3_HOST_VAE_SEGMENTED':'1','H3_HOST_MEMORY_PROFILE':'compact','H3_HOST_PACK_STORAGE':'pinned','H3_HOST_VAE_PACK_STORAGE':'inherit'}):b=ns['Pack'](blocks,boundaries)
        out=torch.empty(b.host.numel(),dtype=torch.uint8);S.copy_pack(b.host,out)
        before=a.bind(a.host);after=b.bind(out)
        for ref,actual in zip(before[0],after[0]):
            for f in fields:self.assertTrue(torch.equal(getattr(ref,f),getattr(actual,f)))
        self.assertTrue(torch.equal(before[1]['bias'],after[1]['bias']))
        x=torch.ones(3,13)
        self.assertTrue(torch.equal(torch.nn.functional.linear(x,before[0][0].qw,before[1]['bias']),torch.nn.functional.linear(x,after[0][0].qw,after[1]['bias'])))
        again=torch.empty_like(out);S.copy_pack(b.host,again);self.assertTrue(torch.equal(out,again))
        self.assertFalse(torch.cuda.is_initialized())
    def test_ranges_padding_and_noncontiguous_source(self):
        h=self.make(777);v=torch.arange(48,dtype=torch.float32).reshape(6,8).t()
        h.write(252,v);out=torch.empty(800,dtype=torch.uint8);out.fill_(91);h.copy_into(out)
        self.assertTrue(torch.equal(out[252:444],v.contiguous().view(-1).view(torch.uint8)))
        self.assertTrue(bool((out[:252]==0).all()));self.assertTrue(bool((out[777:]==91).all()))
        with self.assertRaises(ValueError):h.write(700,v)
        with self.assertRaises(ValueError):h.copy_into(torch.empty(776,dtype=torch.uint8))
    def test_allocation_failure_propagates_without_retry(self):
        calls=[]
        def alloc(n,**kw):
            calls.append(n)
            if len(calls)==2:raise RuntimeError('allocation failed')
            return torch.empty(n,dtype=torch.uint8)
        with patch.object(S,'allocate',side_effect=alloc):
            with self.assertRaisesRegex(RuntimeError,'allocation failed'):self.make(700)
        self.assertEqual(calls,[256,256])
    def test_view_lifetime_uses_normal_torch_storage(self):
        h=self.make(777);view=h.chunks[0][:];refs=[weakref.ref(c) for c in h.chunks]
        del h;gc.collect();self.assertIsNotNone(refs[0]());self.assertTrue(all(r() is None for r in refs[1:]))
        view.fill_(17);del view;gc.collect();self.assertIsNone(refs[0]())
    def test_policies_reject_disk_and_invalid_values(self):
        for policy in ('disk','hybrid'):
            with patch.dict(os.environ,{'H3_HOST_VAE_SEGMENTED':'1','H3_HOST_MEMORY_PROFILE':'compact','H3_HOST_PACK_STORAGE':policy}):
                with self.assertRaises(ValueError):S.enabled()
        with patch.dict(os.environ,{'H3_HOST_VAE_SEGMENTED':'invalid'}):
            with self.assertRaises(ValueError):S.enabled()
        for args in [(-1,256),(1,255),(1,0)]:
            with self.assertRaises(ValueError):list(S.chunk_sizes(*args))

if __name__=='__main__':unittest.main()
