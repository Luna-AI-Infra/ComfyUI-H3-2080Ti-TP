"""Optional exact GPU VAE packs in place of retained CPU pinned duplicates.

Only called after decode/consumer completion. No checkpoint or math changes.
"""
import os
import torch
from .host_lifecycle import compact,trim_idle_pinned
from .log import log


def _exact_buffer(source,nbytes,rank):
    with torch.cuda.device(rank):
        buffer=torch.empty(nbytes,dtype=torch.uint8,device=rank)
        stream=torch.cuda.Stream(device=rank)
        with torch.cuda.stream(stream):
            buffer.copy_(source[:nbytes],non_blocking=True)
            ready=torch.cuda.Event();ready.record(stream)
        return buffer,stream,ready


def retain(entry,free_bytes):
    """Commit both GPU copies before releasing any CPU pack; propagate errors."""
    policy=os.environ.get('H3_HOST_VAE_KEEP_GPU','0')
    if policy not in ('0','1'):raise ValueError('H3_HOST_VAE_KEEP_GPU must be 0 or 1')
    if policy=='0':return False
    if not compact():raise ValueError('GPU-only VAE cache requires compact host profile')
    if entry.cached_gpu:
        if any(b is None for b in entry.gpu):raise RuntimeError('Incomplete cached VAE GPU lease')
        return True
    if any(b is None for b in entry.gpu) or not entry.packs:
        raise RuntimeError('GPU VAE retention requires completed staged shards')
    sizes=[p.host.numel() for p in entry.packs]
    # No catch/retry on allocation errors. Decline BEFORE allocating if either
    # card cannot compact an oversized donated slot with 2GiB working reserve.
    if any(b.numel()>n and free_bytes(torch.device('cuda',r))<n+2*2**30
           for r,(b,n) in enumerate(zip(entry.gpu,sizes))):
        log.info('[H3 VAE GPU cache] admission declined before allocation; CPU packs retained')
        return False
    for stream in entry.streams:
        if stream is not None:stream.synchronize()
    staged=[(_exact_buffer(b,n,r) if b.numel()>n else (b,entry.streams[r],entry.ready[r]))
            for r,(b,n) in enumerate(zip(entry.gpu,sizes))]
    for _,stream,_ in staged:
        if stream is not None:stream.synchronize()
    bound=[p.bind(b) for p,(b,_,_) in zip(entry.packs,staged)]
    entry.gpu=[v[0] for v in staged];entry.streams=[v[1] for v in staged];entry.ready=[v[2] for v in staged]
    entry.views=[v[0] for v in bound];entry.boundaries=bound[0][1]
    # Templates/layout remain for rebinding; only the redundant CPU bytes go.
    for pack in entry.packs:pack.host=None
    entry.cached_gpu=True
    trim_idle_pinned()
    log.info('[H3 VAE GPU cache] released CPU pack bytes=%d; retained exact GPU GiB=%s',
             sum(sizes),[round(n/2**30,4) for n in sizes])
    return True
