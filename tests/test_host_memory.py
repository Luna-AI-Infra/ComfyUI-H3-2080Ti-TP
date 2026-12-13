"""CPU-only effective-limit tests: inherited budgets can be below physical RAM."""
import importlib.util,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('host_memory',ROOT/'scripts/host_memory.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
G=2**30

class MemoryTests(unittest.TestCase):
    def test_registration_preserves_options_and_refuses_conflicts(self):
        untouched={'PYTORCH_ALLOC_CONF':'max_split_size_mb:128'}
        self.assertEqual(M.configure_pinning(untouched),{'mode':'inherited'})
        self.assertEqual(untouched,{'PYTORCH_ALLOC_CONF':'max_split_size_mb:128'})
        env={'H3_HOST_PIN_MODE':'register','PYTORCH_CUDA_ALLOC_CONF':'max_split_size_mb:128'}
        self.assertEqual(M.configure_pinning(env),{'mode':'register','register_threads':8})
        self.assertEqual(env['PYTORCH_ALLOC_CONF'],env['PYTORCH_CUDA_ALLOC_CONF'])
        self.assertIn('max_split_size_mb:128',env['PYTORCH_ALLOC_CONF'])
        first=env['PYTORCH_ALLOC_CONF'];M.configure_pinning(env);self.assertEqual(env['PYTORCH_ALLOC_CONF'],first)
        for bad in ({'H3_HOST_PIN_MODE':'bad'},
                    {'H3_HOST_PIN_MODE':'register','H3_HOST_REGISTER_THREADS':'0'},
                    {'H3_HOST_PIN_MODE':'register','H3_HOST_REGISTER_THREADS':'3'},
                    {'H3_HOST_PIN_MODE':'register','PYTORCH_ALLOC_CONF':'pinned_use_cuda_host_register:False'},
                    {'H3_HOST_PIN_MODE':'register','PYTORCH_ALLOC_CONF':'a','PYTORCH_CUDA_ALLOC_CONF':'b'}):
            with self.assertRaises(ValueError):M.configure_pinning(bad)
    def test_auto_capacity_policy(self):
        for total, available, expected in [(64,56,'disk'),(256,70,'disk'),(96,80,'pinned'),(256,200,'pinned'),(None,None,'disk')]:
            report=dict(effective_total_bytes=None if total is None else total*G,
                        effective_available_bytes=None if available is None else available*G)
            self.assertEqual(M.select_pack_storage(report,'auto'),expected)
            self.assertEqual(M.select_pack_storage(report,'pinned'),'pinned')
            self.assertEqual(M.select_pack_storage(report,'disk'),'disk')
        with self.assertRaises(ValueError):M.select_pack_storage({},'invalid')

    def test_lifecycle_auto_respects_available_memory_and_explicit_override(self):
        for total,available,expected in [(256,200,'speed'),(256,80,'compact'),(128,100,'compact'),(64,56,'compact'),(160,128,'speed'),(None,None,'compact')]:
            report=dict(effective_total_bytes=None if total is None else total*G,effective_available_bytes=None if available is None else available*G)
            self.assertEqual(M.select_lifecycle(report,'auto'),expected)
            self.assertEqual(M.select_lifecycle(report,'speed'),'speed')
            self.assertEqual(M.select_lifecycle(report,'compact'),'compact')

    def fixture(self,folder,membership='0::/parent/child'):
        p=Path(folder)/'proc';c=Path(folder)/'cgroup';(p/'self').mkdir(parents=True)
        (p/'meminfo').write_text('MemTotal: 67108864 kB\nMemAvailable: 58720256 kB\n')
        (p/'self/cgroup').write_text(membership+'\n');c.mkdir()
        return p,c

    def test_inherited_limit_and_parent_usage(self):
        with tempfile.TemporaryDirectory() as f:
            p,c=self.fixture(f);(c/'parent/child').mkdir(parents=True)
            (c/'parent/memory.max').write_text(str(4*G));(c/'parent/memory.current').write_text(str(3*G))
            (c/'parent/child/memory.max').write_text('max')
            r=M.inspect(p,c);self.assertEqual(r['effective_total_bytes'],4*G)
            self.assertEqual(r['effective_available_bytes'],G)
            with self.assertRaisesRegex(RuntimeError,'cgroup'):M.check_startup(r)

    def test_unlimited_is_not_zero(self):
        with tempfile.TemporaryDirectory() as f:
            p,c=self.fixture(f,'0::/');(c/'memory.max').write_text('max')
            r=M.inspect(p,c);self.assertEqual(r['effective_total_bytes'],64*G)
            self.assertIsNone(r['cgroup_limit_bytes']);M.check_startup(r)

    def test_v1_limit(self):
        with tempfile.TemporaryDirectory() as f:
            p,c=self.fixture(f,'4:memory:/worker');(c/'memory/worker').mkdir(parents=True)
            (c/'memory/worker/memory.limit_in_bytes').write_text(str(12*G))
            self.assertEqual(M.inspect(p,c)['effective_total_bytes'],12*G)

    def test_namespace_root(self):
        with tempfile.TemporaryDirectory() as f:
            p,c=self.fixture(f);(c/'memory.max').write_text(str(6*G))
            self.assertEqual(M.inspect(p,c)['effective_total_bytes'],6*G)

    def test_no_escape(self):
        with tempfile.TemporaryDirectory() as f:
            p,c=self.fixture(f,'0::/../../unrelated')
            self.assertIsNone(M.inspect(p,c)['cgroup_limit_bytes'])

if __name__=='__main__':unittest.main()
