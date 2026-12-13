"""CPU byte parity, padding and mapping lifetimes; no CUDA initialization."""
import ctypes,errno,gc,importlib,os,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
try:import torch
except ImportError:torch=None
ROOT=Path(__file__).resolve().parents[1]

@unittest.skipIf(torch is None or sys.platform!='linux','Torch/Linux CPU test')
class HostPackTests(unittest.TestCase):
    def test_hybrid_budget_spill_and_view_release(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{
                'H3_HOST_PACK_STORAGE':'hybrid','H3_HOST_PACK_DIR':folder,
                'H3_HOST_PACK_RAM_GIB':str(8192/2**30)}):
            x=self.H.allocate(8192,pin_memory=False)
            self.assertEqual(self.H._ram_bytes,8192)
            y=self.H.allocate(1,pin_memory=False)
            z=self.H.allocate(32,pin_memory=False,component='qwen')
            self.assertEqual(len(list(Path(folder).glob('*.bin'))),2)
            x.fill_(7);view=x[:];del x;gc.collect()
            self.assertEqual(self.H._ram_bytes,8192)
            self.assertTrue(bool((view==7).all()))
            del view;gc.collect();self.assertEqual(self.H._ram_bytes,0)
            w=self.H.allocate(8192,pin_memory=False)
            self.assertEqual(self.H._ram_bytes,8192)
            del w,y,z;gc.collect()
            self.assertEqual(self.H._ram_bytes,0)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_hybrid_allocation_error_is_not_retried(self):
        with patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'hybrid','H3_HOST_PACK_RAM_GIB':'1'}):
            with patch.object(torch,'empty',side_effect=RuntimeError('allocation failed')) as alloc:
                with self.assertRaisesRegex(RuntimeError,'allocation failed'):self.H.allocate(16)
                self.assertEqual(alloc.call_count,1)
            self.assertEqual(self.H._ram_bytes,0)

    @classmethod
    def setUpClass(cls):
        p=types.ModuleType('host_pack_test');p.__path__=[str(ROOT/'multistream')];sys.modules[p.__name__]=p
        cls.H=importlib.import_module('host_pack_test.host_pack')
        cls.C=importlib.import_module('host_pack_test.canonical_pack').CanonicalPack

    def test_values_flush_and_view_lifetime(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'disk','H3_HOST_PACK_DIR':folder}):
            x=self.H.allocate(8192);self.H.zero_storage(x);self.assertTrue(bool((x==0).all()))
            x[255:512]=17;self.H.flush(x,255,512)
            file=next(Path(folder).glob('*.bin'));self.assertEqual(file.read_bytes()[255:512],bytes([17])*257)
            view=x[255:512];del x;gc.collect()
            self.assertTrue(file.exists());self.assertTrue(bool((view==17).all()))
            del view;gc.collect();self.assertFalse(file.exists())
        self.assertFalse(torch.cuda.is_initialized())

    def test_canonical_padding_and_fields_match(self):
        def make(i):
            linear=lambda:types.SimpleNamespace(weight=torch.arange(15,dtype=torch.int8).reshape(3,5)+i,scale=torch.tensor([.5]),bias=torch.arange(3,dtype=torch.float32),lora_down=None,lora_up=None)
            return types.SimpleNamespace(**{n:linear() for n in ('qkv','out','fc1','fc2','adaln')},**{n:torch.arange(3,dtype=torch.float32)+i for n in ('n1','n2','qn','kn')})
        with patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'pinned'}):reference=self.C(2,make,pin_memory=False)
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'disk','H3_HOST_PACK_DIR':folder}):
            actual=self.C(2,make);self.assertTrue(torch.equal(reference.host,actual.host))
            group=actual.groups([(0,2)])[0];bound=group.bind(group.host)
            self.assertTrue(torch.equal(bound[1].fc1.weight,make(1).fc1.weight))
            del actual,group,bound;gc.collect();self.assertFalse(list(Path(folder).iterdir()))

    def test_flush_validates_range_and_propagates_io_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            x=self.H.allocate(8192,storage='disk',directory=folder)
            with patch.object(self.H,'_sync_mapping') as sync:
                for start,stop in [(-1,10),(10,9),(0,8193)]:
                    with self.assertRaises(ValueError):self.H.flush(x,start,stop)
                self.H.flush(x,123,123);sync.assert_not_called()
                self.H.flush(x,5000,6000)
                sync.assert_called_once_with(x.data_ptr()+4096,1904)
            def failed(*args):
                ctypes.set_errno(errno.EIO);return -1
            with patch.object(self.H,'_msync',side_effect=failed):
                with self.assertRaises(OSError) as error:self.H.flush(x)
                self.assertEqual(error.exception.errno,errno.EIO)

    def test_native_sync_binding_releases_gil_and_uses_pointer_width(self):
        with tempfile.TemporaryDirectory() as folder:
            x=self.H.allocate(4096,storage='disk',directory=folder)
            x.fill_(29);self.H.flush(x)
            self.assertEqual(next(Path(folder).glob('*.bin')).read_bytes(),bytes([29])*4096)
            fn=self.H._msync
            self.assertFalse(fn._flags_ & ctypes._FUNCFLAG_PYTHONAPI)
            self.assertEqual(fn.argtypes,[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int])

    def test_metadata_pass_reads_values_only_once(self):
        calls=[]
        def make(i,device='cpu'):
            calls.append((i,device))
            linear=lambda:types.SimpleNamespace(weight=torch.full((3,5),i,dtype=torch.int8,device=device),scale=torch.ones(1,device=device),bias=None,lora_down=None,lora_up=None)
            return types.SimpleNamespace(**{n:linear() for n in ('qkv','out','fc1','fc2','adaln')},
                **{n:torch.ones(3,device=device) for n in ('n1','n2','qn','kn')})
        with patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'pinned'}):
            expected=self.C(3,make,pin_memory=False)
            calls.clear()
            actual=self.C(3,make,pin_memory=False,layout_block=lambda i:make(i,'meta'))
        self.assertEqual(calls,[(i,'meta') for i in range(3)]+[(i,'cpu') for i in range(3)])
        self.assertTrue(torch.equal(actual.host,expected.host))

    def test_requires_explicit_directory_and_space(self):
        with patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'disk'},clear=True):
            with self.assertRaisesRegex(ValueError,'H3_HOST_PACK_DIR'):self.H.allocate(32)
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'disk','H3_HOST_PACK_DIR':folder}):
            with patch.object(self.H.shutil,'disk_usage',return_value=types.SimpleNamespace(free=0)):
                with self.assertRaisesRegex(RuntimeError,'space'):self.H.allocate(32)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_unknown_mode_rejected(self):
        with patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'typo'}):
            with self.assertRaises(ValueError):self.H.allocate(32)

    def test_only_vae_component_uses_explicit_disk_policy(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'pinned','H3_HOST_VAE_PACK_STORAGE':'disk','H3_HOST_PACK_DIR':folder}):
            vae=self.H.allocate(8192,component='vae');self.assertIn(id(vae),self.H._mappings)
            backbone=self.H.allocate(8192,pin_memory=False);self.assertNotIn(id(backbone),self.H._mappings)
            del vae,backbone;gc.collect();self.assertFalse(list(Path(folder).iterdir()))

    def test_reclaim_keeps_mapping_values_pointer_and_views(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'H3_HOST_PACK_STORAGE':'disk','H3_HOST_PACK_DIR':folder}):
            x=self.H.allocate(8192);x.fill_(37);view=x[128:1024];ptr=x.data_ptr()
            self.assertTrue(self.H.reclaim(x));self.assertEqual(x.data_ptr(),ptr)
            self.assertTrue(bool((view==37).all()))
            self.assertTrue(list(Path(folder).glob('*.bin')))
            del view,x;gc.collect();self.assertFalse(list(Path(folder).iterdir()))

if __name__=='__main__':unittest.main()
