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


def discard_private_blocks(blocks):
    """Called ONLY on the private staged VAE after both packs are complete.

    Module metadata is kept; Entry.decode supplies every transformer weight
    from its packs. The user's input VAE is never passed to this function.
    """
    nbytes = sum(t.numel() * t.element_size() for t in
                 list(blocks.parameters()) + list(blocks.buffers()))
    blocks.to_empty(device='meta')
    return nbytes


def release_pack_after_copy(pack,ready):
    """Keep layout metadata/GPU consumers; free CPU bytes only after H2D ends."""
    if pack.host is None:return 0
    ready.synchronize()
    size=pack.host.numel()*pack.host.element_size()
    pack.host=None
    trim_idle_pinned()
    return size


