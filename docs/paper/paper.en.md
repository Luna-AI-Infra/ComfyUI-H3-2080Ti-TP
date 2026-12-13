# MiniMax H3 on Dual RTX 2080 Ti GPUs

## Tensor Parallelism, Reusable Host Packs and Explicit Precision Trade-offs

Luna-AI-Infra | Engineering experiment report | 25 October 2026

## Abstract

This report documents an experimental ComfyUI implementation for MiniMax H3 on two RTX 2080 Ti GPUs with 22 GB VRAM each. The work combines TP2 execution, event-driven peer exchange, grouped weight streaming, canonical CPU pack reuse, Qwen streaming, staged VAE decode, and optional SM75 kernels. A matched combined configuration reduced a five-second video's complete request time from 115.734 to 110.617 seconds. In a separate length-changing sequence, canonical caching reduced preparation from 62.234 seconds to approximately 0.5 seconds while avoiding repacking. Successful outputs include five-, ten- and fifteen-second 480p videos. These observations are not additive speedups or guarantees of unchanged quality. Precision changes have local error measurements, some faster candidates were withdrawn, and repeated-job CUDA failures remain unresolved.

## 1. Scope and contributions

Host-memory diagnostic update (7 November 2026): a CPU-only E103 load reproduced a 4GiB cgroup OOM kill. Physical RAM, inherited service limits, model storage and retained CPU packs must be distinguished; see [host-memory diagnosis](../HOST_MEMORY.md). The launcher's 8GiB rejection floor is not a complete-generation memory requirement or a 64GB validation. Historical performance measurements below are unchanged.

An opt-in disk-backed pack implementation now preserves packed tensor storage values while allowing file-page reclamation. CPU layout/lifetime checks passed; real-model CPU preparation validation has completed; see the scope update below. It is a storage/scheduling change, not a new precision policy or a measured speed improvement. The pinned speed preset remains the default.

The objective is practical execution on an older dual-socket DDR3 host with limited per-GPU memory. The contribution is a set of integrated engineering changes and documented trade-offs, rather than a new video model or a claim of state-of-the-art inference speed.

- A dedicated two-GPU H3 runtime with integer linear layers, chunked peer exchange and bounded grouped weight residency.
- Canonical immutable host packs that can serve multiple GPU groupings without repacking the model after a length change.
- Separate optimizations for the Qwen encoder, reference encoders and video VAE, exposed through ComfyUI nodes and explicit process settings.
- Attributed CUDA sources, portable build/launch helpers and a record retaining unsuccessful as well as successful experiments.

The implementation is based on Comfy-H3-MultiStream. Its added TP2 path is distinct from the inherited general MultiStream path. The measured domain is two SM75 GPUs with direct peer access; arbitrary GPU counts, newer architectures and multi-process concurrent rendering are outside the demonstrated scope.

This is an engineering report, not a peer-reviewed study. Most complete-generation results are individual observations on one host. The public package is a new source export; historical speed records are not automatically a performance validation of every packaging change.

<!-- pagebreak -->

## 2. Experimental environment and models

| Component | Verified configuration |
|---|---|
| Host | Supermicro X9DAi; two Xeon E5-2620 v2 at 2.10 GHz; 12 physical cores / 24 threads total |
| Memory | 4 x 64 GB DDR3; 256 GB installed; configured 1066 MT/s; two NUMA nodes |
| GPUs | Two RTX 2080 Ti, 22 GB each; NVLink, NV2 topology |
| System | Ubuntu 22.04.5 LTS; Linux 5.15.0-191-generic; NVIDIA driver 595.91.07 |
| Runtime | Python 3.11.16; PyTorch 2.11.0+cu130; PyTorch CUDA runtime 13.0 |
| Kernel builds | CUDA Toolkit 12.8; CUTLASS 3.8.0 for tuned INT8 FC2 |
| ComfyUI | 0.42.0; runtime base 46aad33e4d4c0696582611bf450dd93742fa9090 |
| Dependencies | comfy-kitchen 0.2.39; comfy-aimdo 0.5.6; gguf 0.19.0; frontend 1.57.1 |

The recorded application HEAD 8b21928 adds deployment documentation to the runtime base. The recorded final H3 runtime is 4369debd. No ComfyUI-core functional patch or GPU-unlock mechanism is required by this public package. Earlier experiments used earlier H3 implementation commits, identified in their reports.

| Asset | Tested representation |
|---|---|
| Main diffusion model | Full, unpruned FL2VA or Ref2VA INT8 ConvRot; original AdaLN structure |
| Conditioning encoder | H3-specific Qwen3-VL-32B GGUF, Q4_K_M; 50-layer variant |
| Video / audio VAE | FP16 video checkpoint / FP32 audio checkpoint |
| Turbo adapter | Larry v4 step600 EMA, BF16 checkpoint storage, runtime FP32 increment at strength 1 |

FL2VA and Ref2VA are different task variants. The encoder's Q4_K_M storage does not mean that the diffusion transformer is four-bit. Model filenames, exact bytes, SHA256 and revision-pinned author download URLs are supplied in the repository manifest; weights are not redistributed.

## Measurement contract

Complete request latency is ComfyUI history execution_start to execution_success. It includes conditioning, preparation, sampling, VAEs and saving, but excludes queueing, process startup and one-time RAM preload. Cold first-request packing, hot cache reuse and separate profiler captures are labeled independently. Failed runs have no successful end-to-end latency. Nested ranges are not added to their parent scopes.

<!-- pagebreak -->

## 3. Weight residency and canonical host caching

The main runtime streams contiguous groups through two GPU slots per rank. Copy streams and CUDA events connect prefetch with the last consumer of a slot. Event-driven peer exchange transfers activation chunks directly between the cards. These changes target movement and scheduling; they are separate from quantization or sparse attention.

Canonical packing retains one immutable CPU master per rank. A new token count can change the GPU grouping while creating views of the same host layout. The alternative grouped layout could repack the weights after a grouping change. Cache keys include model identity, relevant tensor state, adapter information and an explicit generation number. Out-of-band tensor mutations still require manual invalidation.

### E60: a successful length-changing sequence

| Request | End-to-end | Preparation | CPU pack |
|---|---:|---:|---:|
| Text-only 5 s, cold | 216.657 s | 62.234 s | 58.015796 s |
| Text-only 10 s, cache hit | 235.156 s | 0.504 s | 0.000006 s |
| Text-only 5 s, warm return | 123.774 s | 0.506 s | 0.000006 s |

All three used 864 x 480, 24 fps, seed 231058, Larry 8-step Euler/simple, full FL2VA INT8 and Kitchen 50%. The second request has more tokens and is not expected to be faster than the first purely because it is warm. Group-view creation took approximately 5.5-6.7 ms. A microsecond CPU-pack hit means that packing was skipped, not that complete preparation was free.

![E60 stage totals](../figures/e60-stage-times.png)

Figure 1. Mutually exclusive host-stage totals, with residual time placed at the end. This is a stacked stage breakdown, not an exact GPU event trace. Preparation is inside the sampler scope and is not added again.

Relative to historical E58 observations, the 10-second request used 24.6% less time and the 5-second return 31.1% less. Different cache histories and single observations prevent assigning the entire difference causally to canonical packing. Cache HIT and eliminated repacking are the direct observations.

<!-- pagebreak -->

## 4. Complete-video measurements

| Experiment | Output / request state | Complete request |
|---|---|---:|
| E52 baseline | FL2VA 5 s, warm | 115.734 s |
| E52 combined | Same scene/seed, warm | 110.617 s |
| E57 | FL2VA 15 s, first request after RAM preload | 501.450 s |
| E60 | FL2VA text-only 10 s, canonical cache hit | 235.156 s |
| E60 | FL2VA text-only 5 s, warm return | 123.774 s |
| E65 | Ref2VA 5 s, two references, cold | 256.894 s |
| E75 | Ref2VA 5 s, two references, cold, stock GPU state | 223.048 s |

All entries use 864 x 480 and 24 fps, with output frame counts of 120, 240 or 360 for five, ten or fifteen seconds. They differ in task, model variant and cache state; they are not one leaderboard of equivalent inputs. E57 uses first/last-frame references, while E60 is text-only.

### The matched E52 combination

The final combination retained original main-transformer internal outputs and enabled chunk4096, tuned FC2, offset routing, vector VAE activation fusion and local FP16 VAE FFN accumulation. Runtime LoRA remained FP32. Request latency decreased by 4.42%, or 1.046x, in one run per setting. Video VAE time decreased from 18.922 to 16.692 seconds. Because several settings changed together, this does not isolate each contribution or establish losslessness.

The initial all-enabled combination changed internal linear outputs to FP16. It produced non-finite values at main block18 FC2 and was withdrawn. Its fast step timing must not be counted as a successful result.

### Capacity and startup are separate

E57 delivered 360 video frames with audio. The first request included CPU packing; the 937.343-second RAM preload happened before the request and is excluded from 501.450 seconds. Five selected weight files consumed about 54.8 GiB before CPU packed copies and other runtime allocations. Recorded peak GPU usage was 19.477 / 17.135 GiB and minimum available host RAM about 89.5 GiB. This was not a second hot-run benchmark.

The bundled videos are E52 five seconds, E60 ten seconds and E57 fifteen seconds. They demonstrate completed outputs, not a blinded perceptual quality evaluation. Private historical reference inputs are omitted, so those input-dependent examples cannot be reproduced byte-for-byte from the public assets alone.

<!-- pagebreak -->

## 5. Local kernels and precision effects

| Scope | Baseline to candidate | Interpretation |
|---|---|---|
| E22 early same-input single/TP2 block | 238.039 to 176.618 ms | 1.348x; older chunk2048 implementation, not today's default |
| E29 same-input single/TP2 FP32 VAE | 105.816 to 57.684 s | 1.834x; second decode, loading excluded, numerical differences |
| E39 real TP2 VAE block | Mixed 41.364 to FP16 17.546 ms | 2.358x at block scope; different precision |
| E44 original-output TP2 main block | 223.272 to 220.378 ms | 1.013x; smaller than selected isolated GEMM gains |
| E51 B4 VAE FFN, GPU0/1 | 7.658/7.407 to 5.376/5.355 ms | About 1.38-1.42x, local FP16 accumulation |
| E65 FP32 eight-image reference fixture | 3.776 to 1.426 s | 2.647x; fixture outputs elementwise equal |

E39 measures a real B4/T1797/C2048 block including two P2P reductions, thread dispatch, casting and synchronization; it is not a full decoder. The normal comparison used interleaved repeated samples without a profiler. E44's integer checks establish local INT32 results for the tested shapes, not full-video equality.

![E44 FC2 sweep and block context](../figures/e44-fc2-tuning.png)

Figure 2. Only the original-output-precision whole-block comparison is shown: 223.272 versus 220.378 ms. The modest 1.013x effect is not an isolated-GEMM speedup. Split-K and asynchronous candidates were not promoted based on isolated speed alone.

E51 changed both accumulation and FC2 output rounding. Relative RMSE around 0.42% was measured for the real local FFN. It is not an accumulator-only ablation, a complete-VAE error bound or an assertion that the resulting video is perceptually unchanged. INT8 main GEMMs accumulate in INT32 before rescaling; a FP32 output tensor must not be confused with FP16 multiplication plus FP32 Tensor Core accumulation.

<!-- pagebreak -->

## 6. Overlap evidence and failure-driven exclusions

![E52 independent CUDA-event capture](../figures/e52-transfer-overlap.png)

Figure 3. Final-group compute-stream spans and decoder uploads from a separate event-capture run. Stream spans include waits; they are not kernel-active utilization. The capture's elapsed time is not the normal 110.617-second performance result. Overlapping copy/compute time cannot be added twice as a wall-clock saving.

Important exclusions retained in the record:

- FP16 runtime Larry increment caused audio NaNs in a full run. The recommended presets retain FP32 increments.
- Main internal FP16 outputs failed in E52. The final performance configuration keeps original outputs.
- Some half-precision long-video reference-DP cases were faster but numerically mismatched. Default gating was retained rather than labeling them validated acceleration.
- E58's 720p five-second attempt failed with an illegal instruction. The following 720p ten-second request was not submitted. Failed elapsed time is not a generation result.
- Historical stock-state E61/E64 and repeated E73 requests recorded illegal-instruction/Xid errors. The root cause is unresolved; a recent cold request's success is not a reliability cure.

E75's stock-state Ref2VA request completed in 223.048 seconds. An exploratory modified-state cold observation was 222.385 seconds, with stable-step medians 10.205 / 10.200 seconds respectively. Individual observations show no meaningful main-sampling advantage, but are not statistical equivalence tests. No GPU-unlock mechanism is distributed or required.

The evidence supports useful local and workflow-level optimizations while also showing that latency, precision and reliability must be evaluated separately.

<!-- pagebreak -->

## 7. Explicit defaults and deployment controls

| Setting | Source default | Performance preset |
|---|---|---|
| Attention / keep fraction | Sage / Kitchen keep0.5 if selected | Kitchen INT8 / 0.5 |
| Chunk / residency | 2048 / three_groups | 4096 / auto_tokens in API |
| CPU packs | packed_cache false, canonical layout | packed_cache true, canonical |
| Tuned FC2 | vendor | sm75_tuned |
| Main SwiGLU | joint | joint |
| Shared-KV / index plan | off / baseline | on / offset |
| Main internal output | original | original |
| Qwen execution | original | stream_tp2 |
| VAE policy / activation fusion | tp2_fp16 / off | tp2_fp16 / vector |
| VAE FFN accumulation | fp32 | fp16, explicitly approximate |
| Decoder staging / final-step prefetch | false / false | true / true in paired graph |
| RAM loader | absent | optional separate launch configuration |

The public launcher now defaults to the performance preset when --config is omitted; build its libraries and use the paired workflows. This deployment choice is not a new performance measurement. Node inputs and process settings are separate. The conservative preset remains an explicit diagnostic option, not an all-FP32 quality reference. Source fallbacks differ from the recommended deployment.

The public launcher disables global TF32/reduced-precision reduction/global FP16 accumulation. The local half-accumulation backend is independent. Pipeline/decode precision and cache-generation settings must match. Final-step decoder donation is validated only for the eligible Euler, zero-final-sigma, single-condition configuration.

ComfyUI integration is through custom nodes, with no model weights bundled. The source export adds portable kernel paths, build scripts and a configurable RAM launcher. E77 rebuilt all six C-ABI libraries and passed small dual-SM75 checks: exact integer FC2 results and selected SwiGLU/vector outputs; finite local half-accumulation outputs. These are packaging/kernel smoke tests, not a fresh complete-video validation.

Use the native serial queue. Three concurrently submitted lightweight control jobs completed serially. E60 supplies a successful three-render sequence, but unattended heavy-job stability remains open. After a fatal GPU error, do not assume ordinary queue continuation restores a valid CUDA context.

<!-- pagebreak -->

## 8. Reproducibility, limitations and conclusions

Reproduction requires the correct FL2VA/Ref2VA checkpoint, H3 Qwen variant, LoRA, VAE policy, backend, sampler, seed, size/frame count, process settings and cache history. The public repository provides exact model hashes/download revisions, editor/API examples, presets and attributed native sources. Selected historical reports are redacted and are not byte-identical raw logs; original source-report hashes preserve provenance without publishing private machine paths.

Limitations include a single host, mostly single full-video observations, limited seeds/scenes, incomplete perceptual ablation, input references omitted for privacy, empirical planner bounds, unvalidated hardware/software combinations and unresolved repeated-job CUDA errors. The public launcher's relocated RAM setup still needs a complete model-run regression. Performance numbers in this report refer to their recorded historical implementations, not every public packaging revision.

The strongest direct observations are successful low-memory TP2 generation, eliminated CPU repacking across a length-changing sequence, small original-precision whole-block gains from tuned kernels, and explicit precision/performance trade-offs in the VAE. A 110.617-second five-second-video result is meaningful only with its cache state, task and precision combination stated. Local speedups cannot be multiplied into a promised end-to-end gain, and local equality cannot establish lossless complete video.

## References and experiment provenance

- [1] Comfy-H3-MultiStream, upstream source and attribution: https://github.com/martonsagi/Comfy-H3-MultiStream
- [2] ComfyUI, H3 runtime base: https://github.com/Comfy-Org/ComfyUI
- [3] MiniMax H3 checkpoint collection: https://huggingface.co/Comfy-Org/MiniMax-H3
- [4] H3 Q4_K_M encoder: https://huggingface.co/leejet/MiniMax-H3-GGUF
- [5] Larry MiniMax H3 Turbo LoRA: https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora
- [6] Sparse Kitchen dependency: https://github.com/Zironic/H3-Optimizations
- [7] NVIDIA CUTLASS: https://github.com/NVIDIA/cutlass
- [8] This release: https://github.com/Luna-AI-Infra/ComfyUI-H3-2080Ti-TP

E52 implementation eb7ab3c; E57 implementation 1d1a3ba; E60 recorded source bb1fd3c above canonical implementation b1c39d2; E75 runtime 4369debd. The public source export starts fresh Git history and does not redistribute private historical commit/email metadata. The experiment IDs link the tables and figures to the sanitized reports included in docs/experiments.

E103 also reproduced an OOM kill during rank-1 CPU preparation under a 64GiB/no-swap limit. The disk candidate completed real-model CPU preparation under 56GiB/no swap and passed 16 selected-field exact checks. This used the existing native-H3 GGUF compatibility patch; it did not run GPU inference or validate a physical 64GB machine. Three ignored ModelPatcher destructor exceptions occurred at interpreter shutdown after the checks. See [validation evidence](../validation/E103-host-memory.json).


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

### E107: phase ownership (12 December 2026)

An opt-in memory-balanced profile releases completed Qwen CPU packs after synchronized stream closure and discards superseded transformer weights only in the private staged VAE. Source user models, backbone pinned packs, GPU prefetch and precision are preserved. CPU ownership and policy tests passed; latest-candidate generation and throughput validation stopped at a monitor failure. The startup auto thresholds are policy heuristics, not certified minimum RAM requirements. See [host memory](../HOST_MEMORY.md).

### E107 validation status (12 December 2026)

Variant f93cbe2 completed one 5-second 480p request under a 64GiB/no-swap cgroup: 1007.990s cold E2E including NAS reads and initial packing, 10.26–10.91s for each packed 50-block execution, and 17.885s video VAE. It closed 15.525GiB of owned Qwen packs and discarded 4.502GiB of private VAE sources, with no OOM or new Xid. This is not physical-64GB certification or a warm-throughput claim.

Candidate 6ee8bfa bounds language-pack capacity to 0.576GiB versus 14.412GiB, uses meta layout scanning and an explicit cache policy. Actual conditioning SHA256 matches the completed variant. Initial-noise records were empty and do not establish noise parity. Its independent monitor stopped during backbone preparation when a GPU-process query exceeded 10 seconds; full sampling and warm throughput remain unmeasured. No automatic retry, publishing or default change followed. See [sanitized validation](../validation/E107-host-lifecycle.json).


### E108: SSD and constrained-memory follow-up (12 December 2026)

With all five checkpoints on a verified local SSD, the explicit registered-pinned allocator (39074f0) completed cold and first hot 5-second 480p requests under a 64GiB/no-swap cgroup: **589.795s / 225.583s E2E**. Hot conditioning, sampler and video VAE took 107.959 / 91.103 / 16.924 seconds. The next hot request stopped with GPU1 Xid13/43 and a CUDA illegal instruction; no allocator OOM/retry was observed. This is not queue-stability or physical-64GB certification. No matched speed-profile, longer-video or higher-resolution result is available. Optional exact file-backed VAE policies have two complete GPU videos but failed repeated-request acceptance; they are not defaults. Old empty noise/sampler records do not prove parity or finite intermediate latents; real decoded float-media checks remain valid. See [sanitized results](../validation/E108-ssd-memory.json).


### Experimental source flush batching

Explicit `H3_HOST_SOURCE_FLUSH=batch` replaces per-tensor source flushes with
one completed-mapping flush before Parameter rebinding. The default remains
`per_tensor`; CPU byte/identity/failure-atomicity fixtures passed. Real-model
I/O timing and GPU acceptance are pending. Dirty-page residency can increase;
no throughput improvement or capacity reduction is established.

The subsequent Linux flush fix calls typed synchronous `msync` through
`ctypes.CDLL`, releasing the Python GIL during SSD writes. Completed-write and
error semantics remain intact, and monitoring thresholds are unchanged. CPU
file-byte, binding, range and failure tests pass; GPU integration is pending.

An independent compact-mode candidate, `H3_HOST_VAE_KEEP_GPU=1`, retains exact
prepared VAE GPU shards after successful decoding and releases their CPU packs.
Oversized donated buffers are compacted before the transactional ownership
change, with a 2GiB pre-allocation reserve per GPU. It targets the observed 8GiB
CPU pinned reserve at approximately 2.3GiB retained VRAM per rank. Byte/forward,
failure and lease CPU tests pass, but GPU acceptance and throughput are pending.
It is off by default and does not change precision or retry failed workloads.

`H3_HOST_QWEN_RELEASE_VISION=1` is a separate compact-mode scheduling candidate:
after the vision H2D event completes, CPU pack bytes are released while GPU data
and layout remain for repeated reference images. CPU forward/reuse/identity and
failed-fence tests pass; reducing the observed ~2GiB transient pinned reserve
and real GPU performance still require validation. It is off by default.

### E108: measured file-backed follow-up

Candidate `06f50f3` completed cold/hot1 videos under a 64GiB/no-swap quota in **764.122 / 294.549 seconds**. Sampled anonymous peak fell from 63.247 to 46.667GiB, but low-loss end-to-end speed was not achieved: hot conditioning/sampler/video VAE took 159.434 / 107.655 / 17.895 seconds. Hot2 again stopped at its fifth step with GPU1 Xid13/43 and an illegal instruction. Passing four short resident dense-Flash/no-LoRA block diagnostics does not certify production Kitchen/LoRA/streaming reuse. The corrected collector proves nonempty noise/conditioning parity across three requests, eight finite callbacks per success and four before failure; both completed media decode. Same-input repeats differ: sampled raw-frame PSNR 21.530dB, audio RMSE 0.005296. The cause is unresolved; do not claim lossless output or subjective quality. This optional policy is not a speed default; matched speed/long/high-resolution tests remain unrun. See [sanitized evidence](../validation/E108-ssd-memory.json).

### 2026-12-13 measured memory-chain update

At 200W per GPU, `37d8d86` completed ten requests. Hot E2E under 128GiB was
133.192/136.474s for 480p/5s, 279.081s for 480p/10s and 297.027s for
1280×736/5s. Under 64GiB, 480p/5s took 248.950/272.095s: encoding took
124.432/145.537s with about 16.66GB physical SSD reads, while sampler/VAE stayed
at 96–99/18s. The low-loss 64GB goal is not achieved. Application quotas do not
certify a physical small host, and different sizes/groups do not establish
strict speed ratios.

GPU VAE retention `773c4a1` preserved every CPU/staged/compacted pack byte and
reduced measured host allocator reserve from 40 to 32GiB. Its cold video
succeeded with extra SHA and identical-latent decode overhead, but hot1 step 3
failed with GPU1 Xid13/43 and an illegal instruction. The last GPU1 sample was
51°C with 8026MiB free, allocator retry/OOM 0. Hardware, driver and code/lifetime
causes remain unresolved. There is no complete hot measurement or queue
acceptance; keep it off. Same-latent repeat RMSE 0.00600054, relative RMSE
0.00960034 and maximum error 0.869579 do not establish lossless VAE output. The
720p control had exact final latents/audio but nonexact decoded video
(eight-frame PSNR 51.645dB), so attribution requires further controls. Vision
release `f219fd9`, 60GiB and event traces remain GPU-untested. No precision or
default change, or automatic retry, followed the fault. See
[sanitized measurements](../validation/E108-memory-chain-20261213.json).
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
