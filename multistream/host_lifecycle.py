"""Opt-in phase ownership. Never evict an active CUDA transfer or source model."""
import os
import torch


def compact():
    mode = os.environ.get('H3_HOST_MEMORY_PROFILE', 'speed')
    if mode not in ('speed', 'compact'):
        raise ValueError('Launch through launch_comfyui.py to resolve auto host-memory profile')
    return mode == 'compact'


def trim_idle_pinned():
    # Dropping a Tensor alone leaves its pages in PyTorch's pinned allocator.
    # Called only after Qwen Session.close has synchronized its copy streams.
    # The allocator releases unused blocks, never live/pending allocations.
    trim = getattr(torch._C, '_host_emptyCache', None)
    if trim is None:
        raise RuntimeError('compact profile needs PyTorch host allocator cache release support')
    trim()


