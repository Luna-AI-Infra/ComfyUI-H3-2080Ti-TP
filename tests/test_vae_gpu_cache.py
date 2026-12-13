"""CPU byte/forward parity and transactional ownership; CUDA copies are stubbed."""
import ast,gc,importlib,os,sys,threading,types,unittest,weakref
from pathlib import Path
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[1]
pkg=types.ModuleType('gpu_cache_test');pkg.__path__=[str(ROOT/'multistream')];sys.modules[pkg.__name__]=pkg
G=importlib.import_module('gpu_cache_test.vae_gpu_cache')

class Pack:
    def __init__(self,rank,events):
        self.rank=rank;self.events=events;self.host=torch.zeros(64,dtype=torch.uint8)
        self.host[:60].view(torch.float32).copy_(torch.arange(15,dtype=torch.float32)+rank)
    def bind(self,buffer):
        self.events.append('bind'+str(self.rank))
        return [types.SimpleNamespace(weight=buffer[:48].view(torch.float32).reshape(3,4))],{'bias':buffer[48:60].view(torch.float32)}

class Stream:
    def __init__(self,name,events):self.name=name;self.events=events
    def synchronize(self):self.events.append('sync'+self.name)

def entry():
    events=[];packs=[Pack(r,events) for r in (0,1)];buffers=[torch.zeros(1024,dtype=torch.uint8) for _ in packs]
    for b,p in zip(buffers,packs):b[:64].copy_(p.host)
    return types.SimpleNamespace(packs=packs,gpu=buffers,streams=[Stream('old'+str(r),events) for r in (0,1)],ready=[object(),object()],views=None,boundaries=None,cached_gpu=False),events

class CacheTests(unittest.TestCase):
    def staging_contract(self):
        # Execute the actual owner methods without importing the full ComfyUI
        # app. No duplicated implementation and no GPU initialization.
        tree=ast.parse((ROOT/'multistream/vae_staging.py').read_text())
        selected=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('Entry','obtain','donate')]
        env=dict(threading=threading,torch=torch,os=os,LOCK=threading.RLock(),ENTRIES={},log=types.SimpleNamespace(info=lambda *a:None))
        exec(compile(ast.Module(body=selected,type_ignores=[]),'vae_staging_contract','exec'),env)
        return env

    def test_cached_donation_skips_dropped_cpu_packs_and_error_cleanup_invalidates(self):
        ns=self.staging_contract();e=ns['Entry'].__new__(ns['Entry']);events=[]
        e.lock=threading.RLock();e.cpu_future=types.SimpleNamespace(done=lambda:True,result=lambda:None)
        e.cached_gpu=True;e.invalidated=False;e.decoding=False
        e.gpu=[object(),object()];e.packs=[types.SimpleNamespace(host=None),types.SimpleNamespace(host=None)]
        e.streams=[Stream('0',events),Stream('1',events)]
        ns['ENTRIES']['same']=e
        self.assertFalse(ns['donate']('same',0,object(),0))
        with patch.dict(os.environ,{'H3_HOST_RECLAIM_IDLE_VAE':'0'}):e.release_gpu()
        self.assertTrue(e.invalidated);self.assertFalse(e.cached_gpu);self.assertEqual(e.gpu,[None,None])
        ns['key_for']=lambda *a:('same',Path('unused'));created=object();ns['Entry']=lambda *a:created
        self.assertIs(ns['obtain'](object(),'mode'),created)

    def test_new_decoder_cannot_evict_live_lease_but_can_replace_idle_gpu_cache(self):
        ns=self.staging_contract();calls=[]
        old=types.SimpleNamespace(cpu_future=types.SimpleNamespace(done=lambda:True),decoding=False,
            gpu=[object(),object()],cached_gpu=False,release_gpu=lambda:calls.append('release'))
        ns['ENTRIES']['old']=old;ns['key_for']=lambda *a:('new',Path('unused'))
        created=object();ns['Entry']=lambda *a:created
        with self.assertRaisesRegex(RuntimeError,'still in use'):ns['obtain'](object(),'mode')
        self.assertFalse(calls)
        old.cached_gpu=True;self.assertIs(ns['obtain'](object(),'mode'),created)
        self.assertEqual(calls,['release'])

    def test_completed_compaction_preserves_bytes_and_forward_before_releasing_hosts(self):
        e,events=entry();original=[b[:64].clone() for b in e.gpu];refs=[weakref.ref(p.host) for p in e.packs]
        x=torch.arange(8,dtype=torch.float32).reshape(2,4)
        expected=[torch.nn.functional.linear(x,b[:48].view(torch.float32).reshape(3,4),b[48:60].view(torch.float32)) for b in original]
        def copy(source,n,rank):
            self.assertTrue(all(p.host is not None for p in e.packs))
            return source[:n].clone(),Stream('new'+str(rank),events),object()
        with patch.dict(os.environ,{'H3_HOST_VAE_KEEP_GPU':'1','H3_HOST_MEMORY_PROFILE':'compact'}),patch.object(G,'_exact_buffer',side_effect=copy),patch.object(G,'trim_idle_pinned',side_effect=lambda:events.append('trim')):
            self.assertTrue(G.retain(e,lambda d:8*2**30))
        gc.collect();self.assertTrue(all(r() is None for r in refs))
        self.assertTrue(e.cached_gpu);self.assertEqual([b.numel() for b in e.gpu],[64,64])
        for r in (0,1):
            self.assertTrue(torch.equal(e.gpu[r],original[r]))
            bias=e.gpu[r][48:60].view(torch.float32)
            self.assertTrue(torch.equal(torch.nn.functional.linear(x,e.views[r][0].weight,bias),expected[r]))
        self.assertLess(events.index('syncnew1'),events.index('bind0'));self.assertEqual(events[-1],'trim')
        self.assertFalse(torch.cuda.is_initialized())

    def test_second_copy_failure_never_commits_or_releases_cpu_sources(self):
        e,events=entry();before=list(e.gpu)
        def copy(source,n,rank):
            if rank==1:raise RuntimeError('copy failed')
            return source[:n].clone(),Stream('new0',events),object()
        with patch.dict(os.environ,{'H3_HOST_VAE_KEEP_GPU':'1','H3_HOST_MEMORY_PROFILE':'compact'}),patch.object(G,'_exact_buffer',side_effect=copy),patch.object(G,'trim_idle_pinned') as trim:
            with self.assertRaisesRegex(RuntimeError,'copy failed'):G.retain(e,lambda d:8*2**30)
            trim.assert_not_called()
        self.assertTrue(all(x is y for x,y in zip(e.gpu,before)));self.assertFalse(e.cached_gpu)
        self.assertTrue(all(p.host is not None for p in e.packs))

    def test_reserve_check_declines_before_any_allocation(self):
        e,_=entry()
        with patch.dict(os.environ,{'H3_HOST_VAE_KEEP_GPU':'1','H3_HOST_MEMORY_PROFILE':'compact'}),patch.object(G,'_exact_buffer') as alloc,patch.object(G,'trim_idle_pinned') as trim:
            self.assertFalse(G.retain(e,lambda d:0 if d.index==1 else 8*2**30))
            alloc.assert_not_called();trim.assert_not_called()
        self.assertTrue(all(p.host is not None for p in e.packs))

    def test_default_off_and_cached_reuse_do_not_copy_again(self):
        e,_=entry()
        with patch.dict(os.environ,{'H3_HOST_VAE_KEEP_GPU':'0'}),patch.object(G,'_exact_buffer') as alloc:
            self.assertFalse(G.retain(e,lambda d:0));alloc.assert_not_called()
        e.cached_gpu=True
        for p in e.packs:p.host=None
        with patch.dict(os.environ,{'H3_HOST_VAE_KEEP_GPU':'1','H3_HOST_MEMORY_PROFILE':'compact'}),patch.object(G,'_exact_buffer') as alloc:
            self.assertTrue(G.retain(e,lambda d:0));alloc.assert_not_called()
            e.gpu[1]=None
            with self.assertRaisesRegex(RuntimeError,'Incomplete'):G.retain(e,lambda d:0)

    def test_invalid_policies_rejected(self):
        e,_=entry()
        with patch.dict(os.environ,{'H3_HOST_VAE_KEEP_GPU':'bad'}):
            with self.assertRaises(ValueError):G.retain(e,lambda d:0)
        with patch.dict(os.environ,{'H3_HOST_VAE_KEEP_GPU':'1','H3_HOST_MEMORY_PROFILE':'speed'}):
            with self.assertRaisesRegex(ValueError,'compact'):G.retain(e,lambda d:0)

if __name__=='__main__':unittest.main()
