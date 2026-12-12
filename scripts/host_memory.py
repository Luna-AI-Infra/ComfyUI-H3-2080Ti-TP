"""Host RAM and inherited cgroup budgets, without importing torch."""
from pathlib import Path
import re


def configure_pinning(env):
    """Opt-in host registration; preserve unrelated CUDA allocator settings."""
    mode=env.get('H3_HOST_PIN_MODE','inherited')
    if mode=='inherited':return {'mode':mode}
    if mode!='register':raise ValueError('H3_HOST_PIN_MODE must be inherited or register')
    threads=int(env.get('H3_HOST_REGISTER_THREADS','8'))
    if not 1<=threads<=128 or threads&(threads-1):
        raise ValueError('H3_HOST_REGISTER_THREADS must be a power of two in 1..128')
    primary=env.get('PYTORCH_ALLOC_CONF','');legacy=env.get('PYTORCH_CUDA_ALLOC_CONF','')
    if primary and legacy and primary!=legacy:raise ValueError('Conflicting PyTorch allocator environment aliases')
    config=primary or legacy
    for key,value in [('pinned_use_cuda_host_register','True'),('pinned_num_register_threads',str(threads))]:
        found=re.search(r'(?:^|,)\s*'+key+r'\s*:\s*([^,]+)',config)
        if found:
            if found.group(1).strip().lower()!=value.lower():raise ValueError('Conflicting '+key+' in allocator settings')
        else:config+=(',' if config else '')+key+':'+value
    env['PYTORCH_ALLOC_CONF']=config
    if legacy:env['PYTORCH_CUDA_ALLOC_CONF']=config
    return {'mode':mode,'register_threads':threads}


def _number(path):
    try:
        text = path.read_text().strip()
        value = int(text)
        return value if 0 <= value < 2**60 else None
    except (OSError, ValueError):
        return None


def inspect(proc=Path('/proc'), cgroups=Path('/sys/fs/cgroup')):
    total = available = None
    try:
        mem = {k: int(v.split()[0]) * 1024 for k, v in
               (line.split(':', 1) for line in (proc / 'meminfo').read_text().splitlines())}
        total, available = mem.get('MemTotal'), mem.get('MemAvailable')
    except (OSError, ValueError):
        try:
            import psutil
            m = psutil.virtual_memory()
            total, available = m.total, m.available
        except ImportError:
            pass
    limits, remaining = [], []
    source = None
    try:
        memberships = (proc / 'self/cgroup').read_text().splitlines()
    except OSError:
        memberships = []
    root = cgroups.resolve()
    for line in memberships:
        parts = line.split(':', 2)
        if len(parts) != 3:
            continue
        v2 = parts[0] == '0' and not parts[1]
        if not v2 and 'memory' not in parts[1].split(','):
            continue
        base = root if v2 else root / 'memory'
        leaf = (base / parts[2].lstrip('/')).resolve()
        if not leaf.is_relative_to(base):
            continue
        if not leaf.exists():
            # A cgroup namespace may expose the process's group as its root.
            leaf = base
        source = 'cgroup_v2' if v2 else 'cgroup_v1'
        while leaf.is_relative_to(base):
            limit = _number(leaf / ('memory.max' if v2 else 'memory.limit_in_bytes'))
            usage = _number(leaf / ('memory.current' if v2 else 'memory.usage_in_bytes'))
            if limit is not None:
                limits.append(limit)
                if usage is not None:
                    remaining.append(max(0, limit - usage))
            if leaf == base:
                break
            leaf = leaf.parent
    cap = min(limits) if limits else None
    free = min(remaining) if remaining else None
    def minimum(*values):
        known = [x for x in values if x is not None]
        return min(known) if known else None
    return dict(host_total_bytes=total, host_available_bytes=available,
                cgroup_limit_bytes=cap, cgroup_available_bytes=free,
                effective_total_bytes=minimum(total, cap),
                effective_available_bytes=minimum(available, free),
                cgroup_source=source)


def select_pack_storage(report, requested):
    """Startup heuristic, not a workflow memory guarantee; never retry an OOM."""
    if requested not in ('pinned', 'disk', 'hybrid', 'auto'):
        raise ValueError('H3_HOST_PACK_STORAGE must be pinned, disk, hybrid or auto')
    if requested != 'auto':
        return requested
    total = report.get('effective_total_bytes')
    available = report.get('effective_available_bytes')
    # Leave headroom beyond the observed 64GiB preparation failure. Unknown
    # budgets take the capacity path instead of assuming unlimited memory.
    return ('pinned' if total is not None and available is not None
            and total >= 96 * 2**30 and available >= 80 * 2**30 else 'disk')


def select_lifecycle(report, requested):
    if requested not in ('speed', 'compact', 'auto'):
        raise ValueError('H3_HOST_MEMORY_PROFILE must be speed, compact or auto')
    if requested != 'auto':
        return requested
    total = report.get('effective_total_bytes')
    available = report.get('effective_available_bytes')
    # Capacity heuristic, not a certified minimum. Include busy 128GiB hosts.
    return ('speed' if total is not None and available is not None
            and total >= 160 * 2**30 and available >= 128 * 2**30 else 'compact')


def check_startup(report):
    cap = report['effective_total_bytes']
    if cap is not None and cap < 8 * 2**30:
        raise RuntimeError(
            'H3 effective host-memory budget is only %.2f GiB. Check the launcher/service/container '
            'and inherited cgroup limits before loading weights. A child process or setsid does not '
            'escape its parent cgroup. This startup floor is not a full-workflow RAM requirement.'
            % (cap / 2**30))
