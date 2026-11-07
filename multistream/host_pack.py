"""Explicit host-pack storage: original pinned RAM or reclaimable disk mappings.

Disk mode changes storage and transfer scheduling, not tensor values/dtypes.
Each mapping is private to this process; it is not a persistent cache format.
"""
import mmap,os,shutil,sys,tempfile,weakref
from pathlib import Path
import torch

_mappings={}


def _cleanup(key,path):
    _mappings.pop(key,None)
    try:os.unlink(path)
    except FileNotFoundError:pass


def allocate(nbytes,pin_memory=True):
    mode=os.environ.get('H3_HOST_PACK_STORAGE','pinned')
    if mode not in ('pinned','disk'):
        raise ValueError('H3_HOST_PACK_STORAGE must be pinned or disk')
    if mode=='pinned' or not nbytes:
        return torch.empty(nbytes,dtype=torch.uint8,pin_memory=pin_memory)
    if sys.platform!='linux':
        raise ValueError('Disk host packs currently require Linux')
    folder=os.environ.get('H3_HOST_PACK_DIR')
    if not folder:
        raise ValueError('Disk host packs require explicit H3_HOST_PACK_DIR')
    folder=Path(folder).expanduser().resolve();folder.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(folder).free<nbytes+2*2**30:
        raise RuntimeError('Insufficient host-pack disk space including 2GiB reserve')
    fd,path=tempfile.mkstemp(prefix='h3-host-pack-',suffix='.bin',dir=folder)
    try:
        os.ftruncate(fd,nbytes)
        mapping=mmap.mmap(fd,nbytes,access=mmap.ACCESS_WRITE)
        tensor=torch.frombuffer(mapping,dtype=torch.uint8,count=nbytes)
    except BaseException:
        os.unlink(path);raise
    finally:os.close(fd)
    key=id(tensor);_mappings[key]=(weakref.ref(tensor),mapping,path)
    weakref.finalize(tensor,_cleanup,key,path)
    return tensor


def zero_storage(tensor):
    if id(tensor) not in _mappings:
        tensor.zero_()
    # A newly created, truncated file already reads as zero, including padding.


def flush(tensor,start=0,stop=None):
    row=_mappings.get(id(tensor))
    if row is None:return
    stop=tensor.numel() if stop is None else stop
    begin=start//mmap.ALLOCATIONGRANULARITY*mmap.ALLOCATIONGRANULARITY
    if stop>begin:row[1].flush(begin,stop-begin)
