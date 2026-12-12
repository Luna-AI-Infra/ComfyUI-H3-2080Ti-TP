# Experimental source backing; not a validated inference profile

This separate prototype branch adds optional `H3_HOST_SOURCE_DIR` to compact
staged VAE loading. It copies the original CPU decoder's exact values/dtypes to
a process-private writable file mapping and rebinds its existing Parameters.
The original checkpoint is never modified. The native decoder remains callable;
small CPU tests preserve forward output, Parameter identity, repeated remapping
and failed-write atomicity. Overlapping source storage and gradient-mode writes
are rejected. GPU/real-model capacity and throughput are **not validated**.

This is a possible way to reclaim superseded FP32 VAE sources while preserving
fallback semantics. It requires Linux and a deliberately chosen scratch directory
with space for the mapped decoder plus 2GiB reserve; a second live mapping may
temporarily coexist after external parameter replacement. Normal ownership
releases scratch files, while SIGKILL can leave files requiring manual inspection.
It is neither checkpoint deletion nor SSD swap. Slow storage adds preparation
and fallback read costs. No production preset enables it.

Keep this prototype separate from the measured phase-ownership candidate until
real checkpoint bytes, encoder/native-decode fallback, queue reuse and end-to-end
GPU inference have passed. It was prepared before a subsequent GPU-test monitor
timeout; no recovery or retry is authorized by this prototype.
