"""Optional reclaimable backing for superseded, CPU-only VAE decoder sources.

Preserves Parameter identity and exact dtype/bytes, including native fallback.
No checkpoint is modified. Uses a process-private scratch file, not swap.
"""
import os
import torch
from .host_pack import allocate,flush


def offload_decoder(module,directory):
    flush_mode=os.environ.get('H3_HOST_SOURCE_FLUSH','per_tensor')
    if flush_mode not in ('per_tensor','batch'):
        raise ValueError('H3_HOST_SOURCE_FLUSH must be per_tensor or batch')
    items=list(module.named_parameters())+list(module.named_buffers())
    old=getattr(module,'_h3_host_source_backing',None)
    signature=tuple((n,id(t),t.data_ptr(),tuple(t.shape),tuple(t.stride()),str(t.dtype),str(t.device)) for n,t in items)
    seen={};layout=[];size=0
    for name,t in items:
        if t.device.type!='cpu' or t.layout!=torch.strided or (t.requires_grad and torch.is_grad_enabled()):
            raise ValueError('VAE source backing requires offloaded, inference-only CPU tensors')
        if not t.is_contiguous() or hasattr(t,'_qdata'):
            raise ValueError('VAE source backing supports contiguous unquantized tensors only')
        # Do not silently change tied-storage semantics for unfamiliar models.
        key=(t.untyped_storage() if hasattr(t,'untyped_storage') else t.storage()).data_ptr()
        lo=t.storage_offset()*t.element_size();hi=lo+t.numel()*t.element_size()
        if any(lo<end and begin<hi for begin,end in seen.get(key,[])):
            raise ValueError('VAE source backing does not support aliased parameter storage')
        seen.setdefault(key,[]).append((lo,hi));size=(size+255)//256*256
        count=t.numel()*t.element_size();layout.append((name,t,size,count));size+=count
    if not size or (old and old['signature']==signature):return 0
    host=allocate(size,component='source',storage='disk',directory=directory)
    # Finish all copying/I/O before changing any source Parameter. A failed
    # scratch write leaves the input model untouched and propagates normally.
    for _,t,start,count in layout:
        host[start:start+count].view(t.dtype).view(t.shape).copy_(t)
        if flush_mode=='per_tensor':flush(host,start,start+count)
    if flush_mode=='batch':flush(host)
    with torch.no_grad():
        for _,t,start,count in layout:t.data=host[start:start+count].view(t.dtype).view(t.shape)
    module._h3_host_source_backing=dict(host=host,signature=tuple(
        (n,id(t),t.data_ptr(),tuple(t.shape),tuple(t.stride()),str(t.dtype),str(t.device)) for n,t in items))
    return size
