"""VAE CPU power-of-two chunks, preserving the contiguous GPU layout.

Uses ordinary Torch pinned tensors and their async-copy lifetime tracking.
No custom CUDA registration, disk fallback, math or GPU residency changes.
"""
import os
import torch
from .host_pack import allocate

def chunk_sizes(nbytes,maximum=2**30):
    if nbytes<0 or maximum<=0 or maximum & (maximum-1):
        raise ValueError('Nonnegative size and power-of-two maximum required')
    while nbytes:
        size=min(maximum,1 << (nbytes.bit_length()-1))
        yield size
        nbytes-=size

def enabled():
    value=os.environ.get('H3_HOST_VAE_SEGMENTED','0')
    if value not in ('0','1'):raise ValueError('H3_HOST_VAE_SEGMENTED must be 0 or 1')
    if value=='1':
        if os.environ.get('H3_HOST_MEMORY_PROFILE','speed')!='compact':
            raise ValueError('Segmented VAE packs require compact host profile')
        if os.environ.get('H3_HOST_PACK_STORAGE','pinned')!='pinned' or os.environ.get('H3_HOST_VAE_PACK_STORAGE','inherit')!='inherit':
            raise ValueError('Segmented VAE packs require pinned RAM storage')
    return value=='1'

class SegmentedHost:
    def __init__(self,nbytes,pin_memory=True,maximum=2**30):
        self.size=nbytes
        self.chunks=[allocate(n,pin_memory=pin_memory,component='vae',storage='pinned') for n in chunk_sizes(nbytes,maximum)]
        for chunk in self.chunks:chunk.zero_()
    def numel(self):return self.size
    def write(self,start,value):
        raw=value.detach().contiguous().reshape(-1).view(torch.uint8)
        if start<0 or start+raw.numel()>self.size:raise ValueError('Field outside host pack')
        offset=0
        for chunk in self.chunks:
            lo=max(start,offset);hi=min(start+raw.numel(),offset+chunk.numel())
            if lo<hi:chunk[lo-offset:hi-offset].copy_(raw[lo-start:hi-start])
            offset+=chunk.numel()
    def copy_into(self,destination):
        if destination.dtype!=torch.uint8 or destination.ndim!=1 or destination.numel()<self.size or not destination.is_contiguous():
            raise ValueError('Expected sufficiently large contiguous uint8 destination')
        offset=0
        for chunk in self.chunks:
            destination[offset:offset+chunk.numel()].copy_(chunk,non_blocking=True)
            offset+=chunk.numel()

def write_field(host,start,size,dtype,shape,value):
    if isinstance(host,SegmentedHost):host.write(start,value)
    else:host[start:start+size].view(dtype).view(shape).copy_(value)

def copy_pack(host,destination):
    if isinstance(host,SegmentedHost):host.copy_into(destination)
    else:destination[:host.numel()].copy_(host,non_blocking=True)
