# Host memory and launcher limits

The default performance workflow retains CPU copies in addition to model files:
approximately 14.4GiB of Qwen packs, 31.9GiB of backbone packs and decoder packs,
plus original model objects, temporary conversions and activations. The exact
peak depends on task, precision, cache lifecycle and the ComfyUI version.
Checkpoint file sizes and a large host's loss of MemAvailable are not a measured
minimum RAM requirement. The conservative preset is not a low-host-memory mode.

## Experimental phase ownership (E107)

### Experimental SSD-backed VAE storage (E108)

`performance-memory-ssd.json` forces compact lifecycle and registered host
allocation. Supply explicit Linux SSD scratch directories through
`H3_HOST_SOURCE_DIR` and `H3_HOST_PACK_DIR`. `H3_HOST_SOURCE_STORAGE=file`
preserves the original CPU VAE decoder's exact FP32 values in a private writable
mapping instead of anonymous RAM; existing Parameters retain their identity.
The input encoder and native decoder fallback remain structurally available.
`H3_HOST_VAE_PACK_STORAGE=disk` separately backs prepared decoder packs by files.
Backbone and streamed Qwen packs retain their original fast pinned path.
`H3_HOST_SOURCE_FLUSH=per_tensor` remains the source-backing default. Explicit
`batch` copies all original decoder tensors, then flushes the complete mapping
once before rebinding Parameters. This tests avoiding hundreds of synchronous
flushes during cold preparation. CPU fixture byte/identity and failed-write
transaction tests passed; real-checkpoint I/O timing and GPU integration are
pending. Batch mode can retain more dirty pages temporarily and is not a
measured speed or capacity guarantee. Unset it to roll back.
Linux flush uses a typed `ctypes.CDLL` `msync(MS_SYNC)` call, releasing the GIL
while retaining synchronous completion and I/O errors. CPython 3.11's original
`mmap.flush` holds the GIL during `msync`; a large SSD write can starve Python
monitoring threads. Both source flush modes use the corrected binding, as does
idle-page reclamation. CPU tests cover file bytes, range validation, pointer
width, errno propagation and failed-write atomicity. This is a responsiveness
fix, not permission to increase monitoring timeouts or a proven speed gain.

`H3_HOST_VAE_KEEP_GPU=1` is a separate opt-in compact-mode cache policy. After
a successful decode and completed consuming/copy streams, both GPU byte packs
are retained and CPU pack storage is released, including idle pinned-allocator
blocks. Oversized donated backbone buffers are first copied into exact-length
GPU buffers; copy failure commits neither rank and preserves CPU sources.
Compaction is declined before allocation if either rank cannot preserve a 2GiB
working reserve. Allocation errors propagate; no retry or precision fallback.
The observed two ~2.25GiB packs reserve 8GiB on this host allocator; the policy
targets that CPU duplicate, at ~2.3GiB live GPU memory per rank between requests.
This changes capacity available to later samplers; it is not a universal preset.
Idle GPU caches can be replaced by a different decoder. Errors/cancellation
release GPU leases and invalidate absent CPU sources; a new explicit invocation
rebuilds the entry. Native original source/fallback remains available. No
automatic failed-workload retry is added. CPU exact-byte/forward and ownership
tests pass; real GPU throughput/capacity are unverified. Unset the flag and
restart to roll back; the original off policy and math defaults are unchanged.

Independent `H3_HOST_QWEN_RELEASE_VISION=1` requires compact mode and releases
only the vision CPU pack once an explicit CUDA event confirms H2D completion.
Its layout metadata and existing GPU buffer still serve subsequent reference
images in that session. A new session without a GPU buffer rebuilds CPU sources
from the original parameters if needed; failures propagate without retry.
This targets ~2GiB of transient pinned allocator reserve during the 50 language
layers, without changing source Parameters or tensor values. CPU tests execute
the real visual forward twice, check original parameter identity, and verify
that a failed completion fence cannot release sources. GPU timing/capacity are
pending. The flag defaults to off; unset it and restart to roll back.
`H3_HOST_RECLAIM_IDLE_VAE=1` releases clean idle mapped pages after source
rebinding and after prepared-pack consuming copy streams have synchronized.
It preserves the mapping and bytes; later access faults pages back from SSD.
The SSD preset enables it; its standalone fallback is off.

This addresses both retained superseded sources and power-of-two host allocator
rounding (two approximately 2.25GiB VAE packs otherwise reserve 8GiB in total).
Neither switch changes arithmetic, quantization or accumulation. Pageable file
H2D can reduce overlap or add I/O: throughput must be measured. Source copies
finish before rebinding; training-mode, quantized and overlapping-storage
sources are rejected. Increment cache generation after external changes.

Allow roughly 14GiB scratch for the measured decoder plus prepared packs,
with at least 2GiB free reserve and additional output space. A GPU/CPU fallback
that replaces Parameters can require remapping and more temporary disk space.
Scratch is process-owned, not a reusable checkpoint or SSD swap. Normal owners
remove files; after SIGKILL inspect only the stopped process's scratch files.
Nine Linux pack and three source CPU tests passed. A real checkpoint's
9,694,139,648-byte decoder was mapped and reclaimed with every tensor's SHA256,
shape, dtype and Parameter identity unchanged; repeated preparation reused the
mapping. No CUDA was initialized. This does not establish real-model GPU native
fallback, transfer overlap, throughput or full-video parity. Roll back by selecting the balanced preset, removing the VAE
storage switches/directories and restarting. No production default uses this.

### Opt-in host registration (E108)

`performance-memory-register.json` adds `H3_HOST_PIN_MODE=register` and
`H3_HOST_REGISTER_THREADS=8` before Torch imports. PyTorch allocates ordinary
host memory, prefaults pages in parallel, then registers it with CUDA. The
result remains pinned and uses the same asynchronous copies, tensor bytes and
GPU arithmetic. No driver, power limit or numerical setting is changed.

Two real preparation runs stopped at a roughly 16GiB host allocation when an
NVML process query exceeded 10 seconds. Allocation logs associate the timeout
with that call; they do not by themselves establish the internal driver cause.
This explicit alternative tests whether moving page preparation outside the
CUDA allocation path reduces the stall. The monitor timeout is not relaxed.
See [PyTorch's allocator documentation](https://docs.pytorch.org/docs/main/notes/cuda.html).

CPU configuration/override checks and the real 40GiB pinned-reserve probe passed.
The probe's two approximately 16GiB allocations took 3.934/3.428 seconds with
20GiB anonymous pressure under a 64GiB limit; per-buffer 8KiB DMA to both GPUs
was exact. Cold/hot1 complete videos took 589.795/225.583 seconds, but hot2
stopped with GPU1 Xid13/43 and a CUDA illegal instruction. This is not a stable
queue or no-slowdown certification. See [sanitized evidence](validation/E108-ssd-memory.json).
Existing allocator options are preserved;
conflicting aliases or explicit pinned options are rejected. Thread counts are
restricted to powers of two in 1..128. Default mode is `inherited`; rollback selects the balanced
preset and unsets host-pin options before restarting. Do not enable this inside
an already initialized Torch process.

`configs/performance-memory-balanced.json` opts into an `auto` lifecycle profile.
It retains the fast pinned backbone packs and existing GPU slots/prefetch.
Compact Qwen builds at most two layer packs per rank instead of retaining all
50 layers. A CPU source lease is reused only after its H2D ready event completes;
GPU slot reuse still waits on consumer events. The same packed fields and math
are used. Metadata scanning does not allocate the complete Qwen pack bank.
After encoding and copy-stream shutdown it releases Qwen packs and returns
unused pinned allocations to PyTorch's host allocator. Source Qwen parameters
and encoded outputs remain intact; changed prompts can encode again, with a
new pack preparation cost. ComfyUI output-cache hits need no re-encoding.

Before importing Torch, the launcher selects `compact` for unknown budgets,
effective total below 160GiB, or available memory below 128GiB. Larger idle hosts
select `speed` and retain cross-job packs. These thresholds are heuristics,
not measured minimum requirements. Set `H3_HOST_MEMORY_PROFILE=compact` or
`speed` in a custom launch JSON to force a policy. The original performance
preset continues to default to `speed`.

Compact mode disables pinning of original model weights and rejects whole-file
RAM preload and `--disable-mmap`. It requires the tested PyTorch host-allocator
cache-release API; unsupported versions fail clearly. It does not alter tensor
values, quantization, LoRA, attention, accumulation precision or sampler settings.
No disk scratch is required for this preset. Changing prompts can cost more
preparation time; GPU throughput and 64GB full-generation capacity remain to be
measured. No OOM retry or automatic precision fallback is added.

The balanced preset explicitly selects ComfyUI's `--cache-classic`. In the
tested release the default RAM-pressure cache's inactive headroom is 100% of
effective RAM, and charged file-cache pages reduce its available-memory reading.
This can evict reusable model objects and turn a hot request into another full
load/pack. Classic cleans obsolete workflow keys and retains current inputs.
The compact launcher supplies it only if no cache option was explicitly given;
an explicit caller choice wins. Large intermediate outputs still consume RAM:
this is not an unbounded-queue or arbitrarily-large-video capacity guarantee.

Source checkpoints must remain available. On a slow/network volume, demand
reading during layer preparation can dominate encoding; an SSD source is
preferable. Measure changed-prompt encoding separately from sampler throughput.

Compact canonical backbone preparation uses a meta-device layout pass, then a
single value-copy pass per rank. This avoids materializing and rereading every
shard just to measure offsets. Actual CPU fields are still shape/dtype-checked
against the layout before copying; packed bytes and GPU execution stay unchanged.

After both staged VAE packs finish, compact mode discards only the private
decoder's superseded transformer-weight storage, retaining shape/dtype metadata
on the meta device. Original user VAE weights and boundary weights remain
available. Decode must use the completed staging packs, as before. Precision is
unchanged; CPU pack parity is separate from full GPU generation validation.

Rollback: stop the test server, select the original `performance.json`, unset
`H3_HOST_MEMORY_PROFILE` and restart. Active CUDA transfers are never evicted.

## Check the effective budget first

`python scripts/doctor.py --comfyui ../..` reports physical memory, available
memory and inherited Linux cgroup limits. A process can see a 64GB host while
its service or container permits only 4GiB. Inspect the minimum limit through
the ancestor hierarchy, not just the leaf group's `memory.max`.

The launcher prints this report before importing PyTorch and rejects an
effective budget below 8GiB. This is a startup guard for clearly undersized
scopes, not a claim that 8GiB or any larger amount can run a complete H3 job.
The E103 CPU-only VAE load reproduced a 4GiB, no-swap cgroup OOM kill; the
user's installation report also recorded a 4GiB service scope.

Launch through a service/container configured with the intended budget, then
check again from the actual ComfyUI process. `subprocess.Popen` and
`start_new_session=True` do not themselves escape an inherited cgroup. Do not
remove system-wide limits or disable the OOM killer.

## Why common workarounds may not work

- Disabling RAM preload does not disable Qwen/backbone/VAE CPU packing.
- `packed_cache=false` disables reuse across requests, not construction of the
  full CPU pack for this request. It also changes ownership/pinning policy.
- More GPU groups primarily change GPU slots, not the full CPU-master size.
- Smaller frames reduce activation memory, but do not shrink model weights.
- Swap can avoid some anonymous-memory kills at substantial cost; it is not
  extra physical RAM and cannot establish a matched performance baseline.

For a host OOM, preserve the exit status, cgroup `memory.events`, service journal
and stage. Exit 137 alone proves SIGKILL, not necessarily an OOM. Distinguish
`oom-kill` from CUDA OOM, allocator retries and a monitor that terminated a job.

Reference: [Linux cgroup v2 memory controller](https://docs.kernel.org/admin-guide/cgroup-v2.html).

## Experimental disk-backed host packs

`H3_HOST_PACK_STORAGE=pinned` remains the unchanged speed default. Explicit
`disk` mode stores backbone, Qwen and staged VAE packs in writable shared file
mappings. Completed pack ranges are flushed, allowing the kernel to reclaim
clean file pages instead of retaining all pack bytes in anonymous/pinned RAM.
Weights, quantization, layout and arithmetic policies are unchanged. Pageable
transfers and storage I/O can make this mode much slower; speed records from
the pinned mode do not apply.

On Linux, select an explicit scratch directory with substantial free space:

```bash
H3_HOST_PACK_DIR=~/.cache/h3-host-packs python scripts/launch_comfyui.py \
  --comfyui ../.. --config configs/performance-disk-packs.json -- --port 8189
```

The graph's performance settings remain explicit and unchanged. The preset
disables ComfyUI's pinning of original weights and refuses RAM preload. It
does not change the TP direct-peer requirement. Disk allocations require the
next pack's size plus 2GiB free space; this is not a reservation for the entire
run. Allow roughly 60GiB for host packs, with additional headroom for other
files. Slower/network-backed storage particularly penalizes first-time packing.
Keep scratch files outside source checkouts. Relative scratch paths are
resolved from the ComfyUI root after the launcher changes directory.

Each file belongs to the current process and is not a persistent cache to share
between servers. Normal tensor/cache destruction removes it only after views
are released. A SIGKILL/OOM can leave files: stop the affected server, identify
only its `h3-host-pack-*.bin` files in the selected scratch directory, and clean
those deliberately. Do not remove model weights or files of another process.

CPU tests verify canonical packed bytes, padding, mapping flushes and view
lifetimes. Real-model CPU preparation completed under 56GiB/no swap, with 16 selected-field
exact checks; the public baseline was killed during rank-1 preparation at 64GiB.
This does not establish complete-generation capacity, GPU parity or performance.
Rollback is to stop the experimental server, select `configs/performance.json`,
remove the two host-pack variables and restart. The default preset is unchanged.

E103 also reproduced an OOM kill during rank-1 CPU preparation under a 64GiB/no-swap limit. The disk candidate completed real-model CPU preparation under 56GiB/no swap and passed 16 selected-field exact checks. This used the existing native-H3 GGUF compatibility patch; it did not run GPU inference or validate a physical 64GB machine. Three ignored ModelPatcher destructor exceptions occurred at interpreter shutdown after the checks. See [validation evidence](validation/E103-host-memory.json).

Anonymous memory at the rank-0 ready point fell from about 57.69GiB to 22.91GiB.
This is not total RAM usage: reclaimable file pages still filled the 56GiB budget.
The successful transient service was garbage-collected after exit; post-exit
default/infinite unit properties are not the active run limits.


Opt-in startup memory policy: use `configs/performance-auto-memory.json` with
`H3_HOST_PACK_DIR` set to an explicit Linux scratch directory. Before importing
Torch, the launcher chooses pinned packs only when the effective total budget
is at least 96GiB and current effective available memory at least 80GiB;
otherwise it selects disk packs and disables original-weight pinning.
These are conservative policy thresholds, not measured minimum RAM requirements.
Unknown budgets select disk. Missing scratch, unsupported platform, or RAM preload
fails clearly; there is no silent fallback, OOM retry, live migration or GPU
precision change. The decision is made once at startup; later memory pressure
can still cause OOM. Launch without this preset to restore the pinned default.
CPU policy tests cover constrained/unknown budgets and threshold boundaries;
the auto launcher has not completed full GPU generation validation.


### Experimental bounded hybrid packs

`configs/performance-hybrid-memory.json` requires the same explicit Linux scratch
directory as disk mode. The launcher gives backbone packs a RAM cap of
`max(0, min(32, effective_available_GiB - 40))` at startup. Qwen and staged VAE
packs use disk; whole backbone allocations fit in RAM only while their combined
live bytes remain below that cap. Excess allocations use disk before any RAM
allocation is attempted. No CUDA failure is caught and retried. A view keeps its
RAM reservation until the underlying storage is released. Original weights are
not pinned, and RAM preload is rejected. Math, precision and tensor layouts stay
unchanged. The 40GiB reserve is a heuristic, not a proven inference memory bound.
At 56GiB available this permits about 16GiB of packs (one current TP rank), not
both 31.9GiB; insufficient budget safely selects all disk packs. Admission is by
allocation order, not measured kernel hotness. This is opt-in: the original
speed default and existing auto preset remain unchanged. CPU storage/budget
checks do not establish GPU parity, full-generation capacity or a speedup.
Rollback: stop the candidate process, select the original preset, unset host-pack
variables and restart. Scratch is process-private, not a reusable model cache.

## E108 measured file-backed status

The optional policy completed two 480p/5s requests under a64GiB/no-swap quota,
but failed the third with GPU1 Xid13/43. Anonymous peak fell by about16.6GiB
versus the earlier observed run; hot E2E was294.549s, so it is NOT recommended
as a speed preset or a certified64GB solution. Original source files and video
outputs are retained. Native GPU fallback, longer/higher-resolution capacity,
and a matched roomy speed control remain unvalidated. See sanitized E108 JSON.

## 2026-12-13 acceptance update

The GIL-safe source-flush baseline `37d8d86` completed ten full requests. Hot
E2E under 128GiB was 133.192/136.474s for 480p/5s, 279.081s for 480p/10s and
297.027s for 1280×736/5s. Under 64GiB, 480p/5s took 248.950/272.095s.
Encoding reread about 16.66GB per request at 64GiB and dominated the slowdown.
All ten had no new observed Xid/OOM/retry; this is not long-term stability or
physical-64GB certification.

GPU retention `773c4a1` released measured pinned reserve from 40 to 32GiB and
preserved all pack bytes, but hot1 step 3 triggered GPU1 Xid13/43 and an illegal
instruction. The last sample was 51°C with 8026MiB free, allocator retry/OOM 0;
the cause remains unresolved. No valid complete hot time is available. Keep it
off. Vision release `f219fd9` has only CPU validation; 60GiB, mixed-size and
event profiling were not submitted after the fault. Same-latent decoder
differences and subjective quality remain separate and unresolved. See
[current sanitized evidence](validation/E108-memory-chain-20261213.json).
### Experimental segmented VAE host packs (CPU validation only)

`H3_HOST_VAE_SEGMENTED=1` (default `0`) requires `H3_HOST_MEMORY_PROFILE=compact`, `H3_HOST_PACK_STORAGE=pinned`, and `H3_HOST_VAE_PACK_STORAGE=inherit`. Restart to change it. CPU packs use power-of-two pinned chunks of at most 1GiB, copied into the original contiguous GPU layout on the existing copy stream. Tensor dtypes, computation, GPU residency and precision options are unchanged; no disk fallback is added. For the measured two pack sizes, requested chunk bytes total 4.515GiB instead of an 8GiB power-of-two allocator request, a potential 3.485GiB saving. This is size accounting, not measured GPU allocator/E2E performance. CPU tests exercise actual Pack construction/binding, cross-chunk fields, forward parity, repeated copies, ownership and failure propagation. More H2D calls may affect performance; GPU acceptance and physical-64GB/no-reread validation remain pending. Disable with `H3_HOST_VAE_SEGMENTED=0` and restart. Generic diagnostics must iterate `pack.host.chunks` rather than assuming a single CPU Tensor; GPU packs stay contiguous.

## Memory presets and compatibility

The original default launcher preset, performance math settings, reference workflows and GPU residency/group/slot settings are retained. Do not copy reduced-power or fixed-group diagnostic settings from a fault investigation into a normal setup. The default VAE GPU-retention policy is off, matching the original release; the failed experimental cache is never selected automatically.

To select host lifecycle from effective RAM, including inherited container/service limits, explicitly use:

```bash
python scripts/launch_comfyui.py --comfyui /path/to/ComfyUI --config configs/performance-memory-auto.json
```

| Effective memory at startup | Auto host lifecycle | Notes |
|---|---|---|
| Total at least 160GiB and available at least 128GiB | speed | Original source/cache lifetime |
| 64GB, 128GB, busy larger hosts, or unknown budget | compact | Bounded Qwen CPU packs, private VAE source release and phase cleanup; not a certified capacity limit |

The auto preset keeps pinned RAM packs, original CPU VAE sources and the original GPU policy. It does not auto-enable SSD mappings, GPU VAE retention, vision early release or segmented VAE packs. Keeping sources in RAM still needs enough memory: 64GB without weight rereads or a throughput penalty is not certified. The completed 64GiB experiment used explicit file-backed original VAE sources, so its result cannot be attributed to this new RAM-only preset. Model checkpoint mmap/page-cache reads may still occur even with swap disabled.

For manual control, copy the preset and set `H3_HOST_MEMORY_PROFILE` to `speed` or `compact`. Select `performance-memory-register.json` only to opt into registered-host allocation, or `performance-memory-ssd.json` with explicit scratch paths to opt into disk storage. Experimental `H3_HOST_VAE_SEGMENTED=1` and `H3_HOST_QWEN_RELEASE_VISION=1` remain independent, default-off CPU-validated options; review HOST_MEMORY.md before enabling. Config environment entries take precedence over inherited environment variables; edit a copied JSON for overrides. Restart after changing policy. To restore the original release behavior, select `configs/performance.json` in a fresh process with experimental H3_HOST_* variables unset. Presets do not alter driver, power limits or unrelated services.
