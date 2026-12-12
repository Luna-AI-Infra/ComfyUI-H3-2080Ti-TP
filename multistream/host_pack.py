"""Explicit host-pack storage: original pinned RAM or reclaimable disk mappings.

Disk mode changes storage and transfer scheduling, not tensor values/dtypes.
Each mapping is private to this process; it is not a persistent cache format.
"""
import mmap,os,shutil,sys,tempfile,weakref,threading,math
from pathlib import Path
import torch

_mappings={}
_ram_bytes=0
_ram_lock=threading.RLock()


def _release_ram(nbytes):
    global _ram_bytes
    with _ram_lock:_ram_bytes-=nbytes


def _ram_budget():
    value=float(os.environ.get('H3_HOST_PACK_RAM_GIB','0'))
    if not math.isfinite(value) or value<0:
        raise ValueError('H3_HOST_PACK_RAM_GIB must be finite and nonnegative')
    return int(value*2**30)


def _cleanup(key,path):
    _mappings.pop(key,None)
    try:os.unlink(path)
    except FileNotFoundError:pass


def allocate(nbytes,pin_memory=True,component='backbone',storage=None,directory=None):
    global _ram_bytes
    mode=storage or os.environ.get('H3_HOST_PACK_STORAGE','pinned')
    if storage is None and component=='vae':
        vae_mode=os.environ.get('H3_HOST_VAE_PACK_STORAGE','inherit')
        if vae_mode not in ('inherit','disk'):raise ValueError('H3_HOST_VAE_PACK_STORAGE must be inherit or disk')
        if vae_mode=='disk':mode='disk'
    if mode not in ('pinned','disk','hybrid'):
        raise ValueError('H3_HOST_PACK_STORAGE must be pinned, disk or hybrid')
    if mode=='hybrid':
        budget=_ram_budget()
        with _ram_lock:
            if component=='backbone' and nbytes and _ram_bytes+nbytes<=budget:
                # Reserve under the same lock: concurrent VAE/Qwen preparation
                # must not over-admit packs. Views retain the base allocation.
                _ram_bytes+=nbytes
                try:tensor=torch.empty(nbytes,dtype=torch.uint8,pin_memory=pin_memory)
                except BaseException:
                    _ram_bytes-=nbytes
                    raise  # Never retry a CUDA allocation failure on disk.
                weakref.finalize(tensor,_release_ram,nbytes)
                return tensor
        mode='disk'
    if mode=='pinned' or not nbytes:
        return torch.empty(nbytes,dtype=torch.uint8,pin_memory=pin_memory)
    if sys.platform!='linux':
        raise ValueError('Disk host packs currently require Linux')
    folder=directory or os.environ.get('H3_HOST_PACK_DIR')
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


def reclaim(tensor):
    """Drop idle clean file pages, only AFTER all consuming copy streams close."""
    row=_mappings.get(id(tensor))
    if row is None:return False
    row[1].flush()
    row[1].madvise(mmap.MADV_DONTNEED)
    fd=os.open(row[2],os.O_RDONLY)
    try:os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
    finally:os.close(fd)
    return True
