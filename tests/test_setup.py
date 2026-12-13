"""CPU-only regressions for installation failures; no model downloads or CUDA."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SetupTests(unittest.TestCase):
    def test_auto_memory_preset_preserves_original_gpu_and_math_policy(self):
        old=json.loads((ROOT/'configs/performance.json').read_text())
        new=json.loads((ROOT/'configs/performance-memory-auto.json').read_text())
        self.assertEqual(new['comfyui_args'],old['comfyui_args'])
        self.assertTrue(all(new['environment'][k]==v for k,v in old['environment'].items()))
        env=new['environment']
        self.assertEqual(env['H3_HOST_MEMORY_PROFILE'],'auto')
        self.assertEqual(env['H3_HOST_PACK_STORAGE'],'pinned')
        self.assertEqual(env['H3_HOST_SOURCE_STORAGE'],'original')
        for key in ('H3_HOST_VAE_KEEP_GPU','H3_HOST_QWEN_RELEASE_VISION','H3_HOST_VAE_SEGMENTED'):
            self.assertEqual(env[key],'0')

    def test_segmented_policy_rejects_invalid_combinations_before_torch(self):
        launcher=script('launch_comfyui')
        for profile,storage,flag,vae in [('speed','pinned','1','inherit'),('compact','pinned','bad','inherit'),('compact','disk','1','inherit'),('compact','pinned','1','disk')]:
            with tempfile.TemporaryDirectory() as folder:
                (Path(folder)/'main.py').write_text('# fixture');config=Path(folder)/'cfg.json'
                config.write_text(json.dumps({'environment':dict(H3_HOST_MEMORY_PROFILE=profile,H3_HOST_PACK_STORAGE=storage,H3_HOST_VAE_SEGMENTED=flag,H3_HOST_VAE_PACK_STORAGE=vae,H3_HOST_PACK_DIR=folder)}))
                with patch.dict(os.environ),patch.object(sys,'argv',['launcher','--comfyui',folder,'--config',str(config)]):
                    with self.assertRaisesRegex(ValueError,'Segmented|SEGMENTED|Disk VAE'):launcher.main()

    def test_visual_release_policy_rejects_invalid_or_speed_before_torch(self):
        launcher=script('launch_comfyui')
        for profile,release in [('speed','1'),('compact','invalid')]:
            with tempfile.TemporaryDirectory() as folder:
                (Path(folder)/'main.py').write_text('# fixture');config=Path(folder)/'cfg.json'
                config.write_text(json.dumps({'environment':{'H3_HOST_MEMORY_PROFILE':profile,'H3_HOST_QWEN_RELEASE_VISION':release}}))
                with patch.dict(os.environ),patch.object(sys,'argv',['launcher','--comfyui',folder,'--config',str(config)]):
                    with self.assertRaisesRegex(ValueError,'compact|RELEASE_VISION'):launcher.main()

    def test_gpu_vae_retention_policy_rejects_invalid_or_speed_before_torch(self):
        launcher=script('launch_comfyui')
        for profile,keep in [('speed','1'),('compact','invalid')]:
            with tempfile.TemporaryDirectory() as folder:
                (Path(folder)/'main.py').write_text('# fixture');config=Path(folder)/'cfg.json'
                config.write_text(json.dumps({'environment':{'H3_HOST_MEMORY_PROFILE':profile,'H3_HOST_VAE_KEEP_GPU':keep}}))
                with patch.dict(os.environ),patch.object(sys,'argv',['launcher','--comfyui',folder,'--config',str(config)]):
                    with self.assertRaisesRegex(ValueError,'compact|KEEP_GPU'):launcher.main()

    def test_compact_cache_choice_and_explicit_override(self):
        launcher=script('launch_comfyui')
        torch=types.SimpleNamespace(_C=types.SimpleNamespace(_host_emptyCache=lambda:None),
            backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace())))
        for flags,cli in (([],[]),(['--cache-lru','16'],[]),(['--cache-ram','2','4'],[]),
                          (['--cache-classic'],['--cache-none']),(['--cache-ram','2','4'],['--cache-lru','16'])):
            with self.subTest(flags=flags),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);(root/'main.py').write_text('# fixture');config=root/'config.json'
                config.write_text(json.dumps({'environment':{'H3_HOST_MEMORY_PROFILE':'compact'},'comfyui_args':flags}))
                before=Path.cwd()
                def check(*a,**kw):
                    self.assertEqual('--cache-classic' in sys.argv,not flags and not cli)
                    self.assertIn('--disable-pinned-memory',sys.argv)
                    if cli:self.assertIn(cli[0],sys.argv)
                try:
                    with patch.dict(sys.modules,{'torch':torch}),patch.dict(os.environ):
                        with patch.object(sys,'argv',['launcher','--comfyui',folder,'--config',str(config)]+cli),patch.object(sys,'path',list(sys.path)):
                            with patch.object(launcher.runpy,'run_path',side_effect=check):launcher.main()
                finally:os.chdir(before)

    def test_compact_rejects_full_preload_and_disabled_mmap_before_torch(self):
        launcher=script('launch_comfyui')
        for extra,expected in [({'ram_weights':{'paths':[]}},'RAM weight preload'),
                ({'comfyui_args':['--disable-mmap']},'mmap source weights')]:
            with self.subTest(extra=extra),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);(root/'main.py').write_text('# fixture')
                config=root/'config.json'
                config.write_text(json.dumps(dict(environment={'H3_HOST_MEMORY_PROFILE':'compact'},**extra)))
                with patch.dict(os.environ),patch.object(sys,'argv',
                        ['launcher','--comfyui',folder,'--config',str(config)]):
                    with self.assertRaisesRegex(ValueError,expected):launcher.main()

    def test_disk_preset_requires_directory_before_torch(self):
        launcher = script('launch_comfyui')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'main.py').write_text('# fixture')
            config = root / 'config.json'
            config.write_text(json.dumps({'environment': {'H3_HOST_PACK_STORAGE': 'disk'},
                                          'comfyui_args': ['--disable-pinned-memory']}))
            with patch.dict(os.environ):
                os.environ.pop('H3_HOST_PACK_DIR', None)
                with patch.object(sys, 'platform', 'linux'), patch.object(sys, 'argv',
                        ['launcher', '--comfyui', folder, '--config', str(config)]):
                    with self.assertRaisesRegex(ValueError, 'H3_HOST_PACK_DIR'):
                        launcher.main()

    def test_disk_preset_rejects_ram_preload(self):
        launcher = script('launch_comfyui')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'main.py').write_text('# fixture')
            config = root / 'config.json'
            config.write_text(json.dumps({'environment': {'H3_HOST_PACK_STORAGE': 'disk'},
                'comfyui_args': ['--disable-pinned-memory'], 'ram_weights': {'paths': []}}))
            with patch.dict(os.environ, {'H3_HOST_PACK_DIR': folder}):
                with patch.object(sys, 'platform', 'linux'), patch.object(sys, 'argv',
                        ['launcher', '--comfyui', folder, '--config', str(config)]):
                    with self.assertRaisesRegex(ValueError, 'RAM weight preload'):
                        launcher.main()

    def test_prebuilt_rejects_tampered_archive(self):
        installer = script('install_prebuilt')
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / 'bad.tar.gz'
            archive.write_bytes(b'not the pinned release')
            with patch.object(installer.platform, 'system', return_value='Linux'):
                with patch.object(installer.platform, 'machine', return_value='x86_64'):
                    with patch.object(sys, 'argv', ['installer', '--archive', str(archive)]):
                        with self.assertRaisesRegex(RuntimeError, 'Archive SHA256 mismatch'):
                            installer.main()

    def test_default_launch_uses_speed_preset(self):
        launcher = script('launch_comfyui')
        config = json.loads((ROOT / 'configs/performance.json').read_text())
        torch = types.SimpleNamespace(backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace())))
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'main.py').write_text('# fixture', encoding='utf-8')
            before = Path.cwd()
            def check(*args, **kwargs):
                self.assertEqual(sys.argv, ['main.py'] + config['comfyui_args'] + ['--port', '8189'])
                for key, value in config['environment'].items():
                    self.assertEqual(os.environ[key], value)
                self.assertNotIn('ram_weights', config)
            try:
                with patch.dict(sys.modules, {'torch': torch}), patch.dict(os.environ):
                    with patch.object(sys, 'path', list(sys.path)):
                        with patch.object(sys, 'argv', ['launcher', '--comfyui', folder, '--', '--port', '8189']):
                            with patch.object(launcher.runpy, 'run_path', side_effect=check):
                                launcher.main()
            finally:
                os.chdir(before)

    def test_hybrid_launcher_budget_and_original_pinning(self):
        launcher=script('launch_comfyui')
        import host_memory
        torch=types.SimpleNamespace(backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace())))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'main.py').write_text('# fixture')
            config=root/'config.json'
            config.write_text(json.dumps({'environment':{'H3_HOST_PACK_STORAGE':'hybrid'},'comfyui_args':[]}))
            before=Path.cwd()
            def check(*args,**kwargs):
                self.assertEqual(os.environ['H3_HOST_PACK_RAM_GIB'],'16.0')
                self.assertEqual(os.environ['H3_HOST_PACK_STORAGE'],'hybrid')
                self.assertIn('--disable-pinned-memory',sys.argv)
            try:
                with patch.dict(sys.modules,{'torch':torch}),patch.dict(os.environ,{'H3_HOST_PACK_DIR':folder}):
                    with patch.object(sys,'platform','linux'),patch.object(sys,'path',list(sys.path)):
                        with patch.object(host_memory,'inspect',return_value={'effective_total_bytes':64*2**30,'effective_available_bytes':56*2**30}):
                            with patch.object(sys,'argv',['launcher','--comfyui',folder,'--config',str(config)]):
                                with patch.object(launcher.runpy,'run_path',side_effect=check):launcher.main()
            finally:os.chdir(before)

    def test_missing_task_weights_fail(self):
        verifier = script('verify_models')
        for task in ('fl2va', 'ref2va'):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as folder:
                with patch.object(sys, 'argv', ['verify_models', '--comfyui', folder, '--task', task]):
                    with contextlib.redirect_stdout(io.StringIO()) as output:
                        with self.assertRaises(SystemExit) as error:
                            verifier.main()
                    self.assertEqual(error.exception.code, 1)
                    self.assertEqual(output.getvalue().count('MISSING'), 5)
                    other = 'ref2va' if task == 'fl2va' else 'fl2va'
                    self.assertNotIn(other, output.getvalue())

    def test_ram_install_sees_only_comfyui_arguments(self):
        launcher = script('launch_comfyui')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'main.py').write_text('# fixture', encoding='utf-8')
            config = root / 'config.json'
            config.write_text(json.dumps({'ram_weights': {'paths': []},
                                          'comfyui_args': ['--preview-method', 'none']}))
            expected = ['main.py', '--preview-method', 'none', '--port', '8189']
            def check_argv(*args, **kwargs):
                self.assertEqual(sys.argv, expected)
            options = types.ModuleType('comfy.options')
            options.enable_args_parsing = check_argv
            comfy = types.ModuleType('comfy')
            comfy.options = options
            ram = types.ModuleType('ram_weights')
            ram.preload = check_argv
            ram.install = check_argv
            resource = types.ModuleType('resource')
            resource.RLIMIT_MEMLOCK = 0
            resource.RLIM_INFINITY = -1
            resource.getrlimit = lambda _: (-1, -1)
            torch = types.SimpleNamespace(backends=types.SimpleNamespace(
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace())))
            modules = {'torch': torch, 'comfy': comfy, 'comfy.options': options,
                       'ram_weights': ram, 'resource': resource}
            before = Path.cwd()
            try:
                with patch.dict(sys.modules, modules), patch.object(sys, 'path', list(sys.path)):
                    with patch.object(sys, 'argv', ['launcher', '--comfyui', folder,
                                                   '--config', str(config), '--', '--port', '8189']):
                        with patch.object(launcher.runpy, 'run_path', side_effect=check_argv):
                            launcher.main()
            finally:
                os.chdir(before)


if __name__ == '__main__':
    unittest.main()
