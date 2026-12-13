"""Portable opt-in launcher. RAM model/report paths resolve relative to ComfyUI."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--comfyui', required=True, type=Path)
    ap.add_argument('--config', type=Path,
                    default=Path(__file__).resolve().parents[1] / 'configs/performance.json',
                    help='Launch preset (default: bundled configs/performance.json; build kernels first)')
    args, remaining = ap.parse_known_args()
    if remaining[:1] == ['--']:
        remaining = remaining[1:]
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding='utf-8'))
    cache_flags=('--cache-classic','--cache-lru','--cache-none','--cache-ram','--high-ram')
    if any(flag in remaining for flag in cache_flags):
        # A caller can override the preset's mutually-exclusive cache choice.
        values=config.get('comfyui_args',[]);filtered=[];index=0
        while index<len(values):
            flag=values[index];index+=1
            if flag not in cache_flags:filtered.append(flag);continue
            if flag=='--cache-lru':index+=1
            elif flag=='--cache-ram':
                while index<len(values) and not values[index].startswith('--'):index+=1
        config['comfyui_args']=filtered
    for name, value in config.get('environment', {}).items():
        if not name.startswith('H3_'):
            raise ValueError('Only H3_ environment settings are accepted')
        os.environ[name] = str(value)
    root = args.comfyui.resolve()
    if not (root / 'main.py').is_file():
        raise ValueError('--comfyui must point to a ComfyUI checkout')
    from host_memory import inspect, check_startup, select_pack_storage, select_lifecycle, configure_pinning
    pinning=configure_pinning(os.environ)
    print('[H3 host pinning] '+json.dumps(pinning),flush=True)
    memory = inspect()
    print('[H3 host memory] ' + json.dumps(memory), flush=True)
    check_startup(memory)
    profile = select_lifecycle(memory, os.environ.get('H3_HOST_MEMORY_PROFILE', 'speed'))
    os.environ['H3_HOST_MEMORY_PROFILE'] = profile
    print('[H3 host lifecycle] selected=' + profile, flush=True)
    keep_vae=os.environ.get('H3_HOST_VAE_KEEP_GPU','0')
    if keep_vae not in ('0','1'):raise ValueError('H3_HOST_VAE_KEEP_GPU must be 0 or 1')
    if keep_vae=='1' and profile!='compact':
        raise ValueError('GPU-only VAE cache requires compact host profile')
    release_visual=os.environ.get('H3_HOST_QWEN_RELEASE_VISION','0')
    if release_visual not in ('0','1'):raise ValueError('H3_HOST_QWEN_RELEASE_VISION must be 0 or 1')
    if release_visual=='1' and profile!='compact':
        raise ValueError('Vision pack release requires compact host profile')
    vae_storage=os.environ.get('H3_HOST_VAE_PACK_STORAGE','inherit')
    source_storage=os.environ.get('H3_HOST_SOURCE_STORAGE','original')
    if vae_storage not in ('inherit','disk') or source_storage not in ('original','file'):
        raise ValueError('Invalid host VAE pack/source storage policy')
    if vae_storage=='disk':
        if sys.platform!='linux' or not os.environ.get('H3_HOST_PACK_DIR'):
            raise ValueError('Disk VAE packs require Linux and H3_HOST_PACK_DIR')
    if source_storage=='file':
        if os.environ.get('H3_HOST_SOURCE_FLUSH','per_tensor') not in ('per_tensor','batch'):
            raise ValueError('H3_HOST_SOURCE_FLUSH must be per_tensor or batch')
        if profile!='compact' or sys.platform!='linux' or not os.environ.get('H3_HOST_SOURCE_DIR'):
            raise ValueError('File VAE sources require compact Linux mode and H3_HOST_SOURCE_DIR')
    if profile == 'compact':
        if config.get('ram_weights'):
            raise ValueError('compact host-memory profile cannot use RAM weight preload')
        if '--disable-mmap' in config.get('comfyui_args', []) + remaining:
            raise ValueError('compact profile requires reclaimable mmap source weights')
        if '--disable-pinned-memory' not in config.get('comfyui_args', []) + remaining:
            config.setdefault('comfyui_args', []).append('--disable-pinned-memory')
        if not any(flag in config.get('comfyui_args', []) + remaining for flag in cache_flags):
            # Tested Comfy RAM-pressure cache treats charged file pages as used
            # and its inactive target is 100% RAM. It can discard live-model
            # cache objects between nodes, forcing hot jobs to repack everything.
            # Classic removes obsolete workflow keys without that heuristic.
            config.setdefault('comfyui_args', []).append('--cache-classic')
    requested = os.environ.get('H3_HOST_PACK_STORAGE', 'pinned')
    pack_mode = select_pack_storage(memory, requested)
    os.environ['H3_HOST_PACK_STORAGE'] = pack_mode
    segmented=os.environ.get('H3_HOST_VAE_SEGMENTED','0')
    if segmented not in ('0','1'):raise ValueError('H3_HOST_VAE_SEGMENTED must be 0 or 1')
    if segmented=='1' and (profile!='compact' or pack_mode!='pinned' or vae_storage!='inherit'):
        raise ValueError('Segmented VAE packs require compact pinned RAM storage')
    print('[H3 host packs] requested=%s selected=%s (startup policy, not a capacity guarantee)' % (requested, pack_mode), flush=True)
    if requested == 'auto' and pack_mode == 'disk':
        config.setdefault('comfyui_args', [])
        if '--disable-pinned-memory' not in config['comfyui_args'] + remaining:
            config['comfyui_args'].append('--disable-pinned-memory')
    if pack_mode == 'hybrid':
        # Reserve 40GiB of currently available budget for source models,
        # preparation temporaries and non-pack allocations. Heuristic only.
        available = memory.get('effective_available_bytes') or 0
        budget = max(0, min(32, available / 2**30 - 40))
        os.environ['H3_HOST_PACK_RAM_GIB'] = str(budget)
        print('[H3 host packs] backbone RAM cap=%.3f GiB; Qwen/VAE packs=disk' % budget, flush=True)
        if '--disable-pinned-memory' not in config.get('comfyui_args', []) + remaining:
            config.setdefault('comfyui_args', []).append('--disable-pinned-memory')
    if pack_mode in ('disk', 'hybrid'):
        if sys.platform != 'linux':
            raise ValueError('Disk host packs currently require Linux')
        if not os.environ.get('H3_HOST_PACK_DIR'):
            raise ValueError('Disk packs require explicit H3_HOST_PACK_DIR')
        if config.get('ram_weights'):
            raise ValueError('Disk-pack memory mode cannot be combined with RAM weight preload')
        if '--disable-pinned-memory' not in config.get('comfyui_args', []) + remaining:
            raise ValueError('Disk-pack memory mode requires --disable-pinned-memory for original weights')
    os.chdir(root)
    sys.path.insert(0, str(root))
    # ComfyUI imports can parse argv during RAM-loader installation.
    sys.argv = ['main.py'] + config.get('comfyui_args', []) + remaining
    import torch
    if profile == 'compact' and not hasattr(torch._C, '_host_emptyCache'):
        raise RuntimeError('compact profile needs PyTorch host allocator cache release support')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation'):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    # Opt-in only: this loader was used in the RAM-resident experiments.
    ram = config.get('ram_weights')
    if ram:
        import resource
        paths = [root / p for p in ram['paths']]
        required = sum(p.stat().st_size for p in paths)
        soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft != resource.RLIM_INFINITY and soft < required:
            raise RuntimeError('RAM weights need a sufficient memlock limit; see docs/INSTALL.md')
        from ram_weights import preload, install
        report = Path(ram.get('report', 'h3-ram-report.json'))
        preload(paths, report)
        import comfy.options
        comfy.options.enable_args_parsing()
        install()
    runpy.run_path(str(root / 'main.py'), run_name='__main__')


if __name__ == '__main__':
    main()
