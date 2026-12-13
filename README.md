# MiniMax H3 for Dual RTX 2080 Ti + NVLink

[简体中文](README.zh-CN.md) · [Install](docs/INSTALL.md) · [Models](docs/MODELS.md) · [Settings](docs/SETTINGS.md) · [Experiments](docs/RESULTS.md)

For an installation agent: follow [the step-by-step setup and success checks](docs/AGENT_SETUP.md) and [AGENTS.md](AGENTS.md).

**An RTX 2080 Ti / SM75 acceleration project for ComfyUI, measured on two 22 GB cards connected by NVLink.**

| Historical same-input TP comparison | Before: one GPU | After: two GPUs with TP | Speedup |
|---|---:|---:|---:|
| Qwen warm streaming encode, including preparation/release · E36 | 5.305 s | 2.570 s | **2.064×** |
| Attention routing + quantization + kernel, same Kitchen backend · E21 | 60.307 ms | 30.981 ms | **1.947×** |
| Complete video VAE decode, FP32 on both paths · E29 | 105.816 s | 57.684 s | **1.834×** |
| Early full transformer block, INT8/Kitchen50, chunk2048 · E22 | 238.039 ms | 176.618 ms | **1.348×** |

These measure **TP at the stated scopes**, not a single-GPU versus dual-GPU complete-video speedup. E36 uses warm CPU packs on both paths. E21 uses CUDA-event time, taking the slower TP rank. E22 uses the project's same-operator single-GPU implementation, with weights already resident; it predates the current chunk4096/tuned-FC2/joint/offset default and is not a fresh measurement of it. E29 excludes model loading and reports the second decode. Qwen/VAE outputs are not identical. [Configuration audit, inputs, timing boundaries and numerical differences](docs/TP-COMPARISON.md).

With the broader optimized pipeline, the fastest recorded successful **5-second 864×480 video took 110.617 seconds** (E52, warm, distilled 8-step configuration). That is a complete-request result with additional optimizations and precision choices, not the TP-only comparison above.

### What tensor parallelism does

TP splits large layer weights into two shards. **Both RTX 2080 Ti cards compute different parts of the same layer at the same time**, then exchange the required activations or partial results. This uses both cards' compute resources for one generation. Grouped streaming and CPU caches stage the weight shards within the available VRAM.

**NVLink provides the high-bandwidth GPU-to-GPU connection needed to make these frequent exchanges practical on this setup.** The implementation uses direct peer copies and CUDA events; it avoids routing those transfers through CPU memory. The measured platform has an `NV2` link. A link-disabled comparison was not measured, and other interconnects are unvalidated. This repository targets **dual RTX 2080 Ti 22 GB / SM75**, not generic multi-GPU hardware or stock 11 GB cards.

This experimental custom-node pack builds on [Comfy-H3-MultiStream](https://github.com/martonsagi/Comfy-H3-MultiStream). Its development target is a Supermicro X9DAi with **2 × Xeon E5-2620 v2, 256 GB DDR3, and 2 × RTX 2080 Ti 22 GB connected by NVLink**. It does not require a GPU unlock or a modified ComfyUI core.

**Speed-first by default:** the launcher selects `configs/performance.json` when `--config` is omitted. Pair it with the bundled performance workflows after installing the required operators. This enables tuned FC2, joint SwiGLU, shared-KV/offset routing and local FP16 VAE FFN accumulation. RAM preload stays opt-in. Failed internal-FP16-output and FP16-LoRA candidates are excluded.

## What this project adds

**Host-memory capacity matters.** The speed workflow retains CPU packs even without RAM preload; checkpoint sizes are not its RAM requirement. The launcher now reports physical and inherited cgroup budgets before loading weights. A 4GiB scope was reproduced killing a CPU VAE load. See [host-memory diagnosis](docs/HOST_MEMORY.md); 64GB complete-generation support is not established by this check.

An explicit experimental `performance-disk-packs.json` preset moves host packs into reclaimable disk mappings without changing precision. It requires a scratch directory and trades speed for host-memory capacity; the default performance preset stays pinned. See its validation scope and rollback in the host-memory guide.

E107 adds an opt-in `performance-memory-balanced.json` profile: keep fast pinned
backbone packs and GPU prefetch, release completed Qwen packs, and discard
superseded weights in the private staged VAE. Auto selection accounts for cgroup
limits and available memory; it needs no extra disk pack copies. The original
input models/precision remain intact. Latest-candidate full generation and throughput
validation stopped at a monitor failure; see [policy, limits and rollback](docs/HOST_MEMORY.md).

- **TP2 for the H3 transformer:** INT8 ConvRot linear layers, direct event-driven GPU-to-GPU exchange, chunked activation communication, and grouped double-buffered weight streaming.
- **Reuse instead of repacking:** immutable canonical CPU packs survive changes in token count; `auto_tokens` chooses bounded GPU groups/slots. This helps repeated jobs with different video lengths.
- **Faster conditioning:** Qwen H3 GGUF CPU streaming/TP2, plus a separate reference-encoder DP node for eligible multi-reference inputs.
- **VAE optimization:** selectable FP32/mixed/FP16 TP2 policies, optional SwiGLU fusion, optional local FP16 FFN accumulation, and decoder prefetch during the final eligible Euler step.
- **SM75 kernels:** tuned INT8 FC2 GEMM, joint main/LoRA SwiGLU, shared-KV/offset Sparse Kitchen paths, with source, build scripts and a [checksum-pinned Linux prebuilt release](docs/PREBUILT.md).
- **An optional RAM-resident loader:** keep a selected weight set in locked host RAM. This is a separate launch option, not a requirement for using the nodes.

The TP2 path is distinct from the inherited general MultiStream path. This fork's published performance results cover **two SM75 GPUs with direct peer access**, not arbitrary multi-GPU hardware.

## A few measured results

All rows use 864 × 480, 24 fps, Larry v4 step600 EMA, 8 Euler/simple steps and INT8 ConvRot H3. These are different runs/configurations, **not one cumulative speedup comparison**.

| Experiment | Output | Cache / task | Complete request time | Effective output fps |
|---|---|---|---:|---:|
| E52 | 5 s / 120 frames | FL2VA, warm combined configuration | **110.617 s** | **1.085** |
| E60 | 5 s / 120 frames | FL2VA text-only, RAM-preloaded, warm return after a length change | **123.774 s** | **0.970** |
| E60 | 10 s / 240 frames | FL2VA text-only, RAM-preloaded, canonical CPU cache hit | **235.156 s** | **1.021** |
| E57 | 15 s / 360 frames | FL2VA first/last-frame conditioning, first request after RAM preload | **501.450 s** | **0.718** |
| E75 | 5 s / 120 frames | Ref2VA, two references, RAM-preloaded, cold request, stock GPUs | **223.048 s** | **0.538** |

Request time is ComfyUI `execution_start → execution_success`, including conditioning, sampling, VAE and video saving, excluding queueing/server startup/weight preload. Most rows are single observations. The matched E52 comparison was **115.734 → 110.617 s (1.046×)**; precision-changing options were part of that combination. See [results and limitations](docs/RESULTS.md).

Effective fps is saved frames divided by complete request time, not playback fps or sampling-only throughput. For speed-oriented use, **E60 provides the strongest short-sequence evidence: 5 s cold → 10 s → 5 s all succeeded**, with cache reuse across length changes. E52 is the fastest recorded successful warm 5-second run here; E57/E75 are successful individual requests. None establishes long unattended queue stability. [Which profile to use, exact settings and stability evidence](docs/SPEED.md).

![Canonical CPU cache and stage times](docs/figures/e60-stage-times.png)

### Example outputs

Click a preview to open its audio/video file. Media container metadata has been removed; private input reference assets and model weights are not included.

| 5-second output · E52 · 110.617 s | 10-second output · E60 · 235.156 s | 15-second output · E57 · 501.450 s |
|---|---|---|
| [![5 seconds](examples/images/e52-480p-5s.jpg)](examples/videos/e52-480p-5s.mp4) | [![10 seconds](examples/images/e60-480p-10s.jpg)](examples/videos/e60-480p-10s.mp4) | [![15 seconds](examples/images/e57-480p-15s.jpg)](examples/videos/e57-480p-15s.mp4) |

## Install and connect

Install this repository into `ComfyUI/custom_nodes/ComfyUI-H3-2080Ti-TP`. **Remove/disable the original MultiStream copy first**: both packs register the same node identifiers.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Luna-AI-Infra/ComfyUI-H3-2080Ti-TP.git
git clone https://github.com/city96/ComfyUI-GGUF.git
git -C ComfyUI-GGUF checkout 373048b8403a7820620065210a691263d4da0a61
python -m pip install -r ComfyUI-GGUF/requirements.txt
cd ComfyUI-H3-2080Ti-TP
# Use the Python environment that runs ComfyUI.
python scripts/bootstrap_backends.py
python scripts/install_prebuilt.py
python scripts/doctor.py --comfyui ../..
```

These commands assume an existing working **Linux ComfyUI environment**, with its dependencies installed and two P2P-capable CUDA GPUs. They are not a fresh OS installer. The pinned Sparse Kitchen source includes a prebuilt Linux library; a toolkit/compiler is needed when rebuilding it or enabling this pack's additional native kernels. If GGUF is already installed, inspect its version instead of cloning over it. Use the same Python for every command. `doctor.py` reports capabilities; a zero exit status does not certify readiness.

Place the exact model variants from [the model manifest and download links](docs/MODELS.md) into ComfyUI's model folders. Staying in this plugin directory:

```bash
# Text-only / first-last-frame example; use --task ref2va for reference tasks.
python scripts/verify_models.py --comfyui ../.. --task fl2va
python scripts/launch_comfyui.py --comfyui ../.. -- --port 8189
# In another terminal, with the same Python and plugin working directory:
python scripts/run_workflow.py --url http://127.0.0.1:8189 --workflow workflows/api/t2va-480p-5s.json
```

The verifier fails if any required asset is missing or mismatched; it reads about 55 GiB. The workflow check does not submit a video. The default performance preset requires the six libraries installed above; [download checksums, CUDA12 runtime requirements and source-build alternative](docs/PREBUILT.md) are documented. `--config configs/conservative.json` is an explicit diagnostic fallback, not the recommended speed profile; graph-side fusion/backend settings must also be adjusted. See [the complete installation guide](docs/INSTALL.md). Node registration alone does not validate backend library loading or GPU execution.

Typical graph:

```text
H3 loader → runtime Larry LoRA → H3 Tensor Parallel → H3 Load Pipeline → native sampler
Qwen GGUF loader → H3 Qwen Execution → native H3 conditioning / H3 Reference to Video DP
native sampler → H3 TP VAE Decode → native audio/video save nodes
```

Use [UI examples](workflows/ui/) in the editor and [API examples](workflows/api/) for HTTP submissions. Their format and validation status are documented in [workflows/README.md](workflows/README.md). A workflow alone does not carry process environment settings.

For reference-image generation, use the [Ref2VA editor workflow and walkthrough](workflows/REF2VA.md), with two bundled [CC0 robot reference images](examples/reference/). It defaults to `match` reference sizing and includes a matching API graph. Import/export and native graph validation passed; this new input pair has no measured generation time yet.

The tested host is **ComfyUI 0.42.0**, runtime-equivalent to upstream [`46aad33e4d4c0696582611bf450dd93742fa9090`](https://github.com/Comfy-Org/ComfyUI/commit/46aad33e4d4c0696582611bf450dd93742fa9090). The recorded deployment HEAD only adds documentation. For agents: identify the existing Python environment → check duplicate node packs → build selected backends/kernels → verify required model hashes → start an isolated server → check a graph with `scripts/run_workflow.py` → submit one requested test with `--submit`.

### Tested model downloads

| Component | Exact tested variant | Download |
|---|---|---|
| FL2VA main model | Full, unpruned INT8 ConvRot | [Checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors) |
| Ref2VA main model | Full, unpruned INT8 ConvRot; choose for reference tasks | [Checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors) |
| H3 Qwen3-VL-32B | H3-specific GGUF **Q4_K_M**, not a generic chat model | [Checkpoint](https://huggingface.co/leejet/MiniMax-H3-GGUF/blob/main/qwen3vl_32b_minimax_h3-Q4_K_M.gguf) |
| Video VAE | FP16 checkpoint | [Checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_fp16.safetensors) |
| Audio VAE | FP32 checkpoint | [Checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors) |
| Larry Turbo LoRA | **v4 step600 EMA**, runtime FP32 increment | [Checkpoint](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/blob/main/minimax_h3_turbo_v4_step600_ema.safetensors) |

FL2VA and Ref2VA are alternatives for different tasks. Storage dtype/quantization is distinct from compute/accumulation precision. [Pinned URLs, placement and SHA256](configs/models.json) are provided for reproducibility; weights are not bundled.

## Defaults and quality tradeoffs

**The recommended default is the performance launcher plus the bundled workflows.** Source fallbacks for manually created nodes or direct `main.py` startup are different: Sage attention, chunk 2048, three groups/two slots, FP32 VAE FFN accumulation, and joint SwiGLU enabled. They do not automatically reproduce the advertised speed profile. The conservative preset is an explicit troubleshooting option, not an all-FP32 quality reference.

The performance preset selects Kitchen 50%, chunk 4096, canonical packed caching in the paired API graph, tuned FC2, joint fusion, offset routing, and local FP16 VAE FFN accumulation. Main transformer internal output remains `original`, runtime LoRA remains FP32. See [the full defaults/overrides table](docs/SETTINGS.md).

Sparse attention, quantization, FP16 VAE computation, local FP16 accumulation and distilled 8-step sampling can change outputs. Local parity checks are not an end-to-end losslessness claim. The `linears_fp16` internal-output experiment produced non-finite values and is not a recommended preset.

## Validated environment

| Component | Measured setup |
|---|---|
| Mainboard / CPU | Supermicro X9DAi; 2 × Xeon E5-2620 v2 @ 2.10 GHz; 12 cores / 24 threads total |
| RAM | 4 × 64 GB DDR3, 256 GB installed; 1066 MT/s configured; two NUMA nodes |
| GPU / interconnect | 2 × RTX 2080 Ti with 22 GB VRAM each; NVLink (`NV2` topology) |
| OS / kernel | Ubuntu 22.04.5 LTS; Linux 5.15.0-191-generic |
| NVIDIA driver | 595.91.07; no unlock required |
| Python / PyTorch | 3.11.16 / 2.11.0+cu130; PyTorch CUDA runtime 13.0 |
| Native kernel compiler | CUDA toolkit 12.8; CUTLASS 3.8.0 for tuned FC2 |
| ComfyUI | 0.42.0; tested commit `8b219284fd56145c21fa7522c9ebb85125b80d08` |
| Additional packages | comfy-kitchen 0.2.39; comfy-aimdo 0.5.6; gguf 0.19.0; frontend 1.57.1 |

These are tested versions, not a guarantee for every newer release. [Exact dependency commits](docs/INSTALL.md) and [checkpoint hashes](configs/models.json) are included.

## Queue support and current limits

Use the standard ComfyUI queue: multiple clients can submit jobs, and a single worker executes them serially. One TP2 render uses both GPUs. This is not concurrent two-video serving or multi-process GPU isolation.

Three concurrently submitted lightweight control jobs passed queue testing. E60 completed a sequence of different-length renders, but other repeated H3 runs have produced CUDA illegal instructions/Xid errors. A recent stock-state cold Ref2VA request passed; sustained heavy-job stability and fatal-CUDA-error recovery remain unresolved. Stop processing after a fatal GPU error; do not assume the next queued render is safe. See [known issues](docs/KNOWN_ISSUES.md).

## Experiment paper and provenance

- [English experiment paper (PDF)](docs/paper/H3-TP-Experiments.en.pdf)
- [中文实验论文（PDF）](docs/paper/H3-TP-Experiments.zh-CN.pdf)
- [Detailed results](docs/RESULTS.md) and [selected sanitized original reports](docs/experiments/)
- [Upstream attribution](docs/ATTRIBUTION.md), [LICENSE](LICENSE), [NOTICE](NOTICE)

This repository preserves upstream attribution but starts a new public Git history so private developer paths and author-email history are not published. Selected reports are redacted exports, not byte-identical raw logs. Models are distributed by their respective authors under their own terms and are not bundled here.

E103 also reproduced an OOM kill during rank-1 CPU preparation under a 64GiB/no-swap limit. The disk candidate completed real-model CPU preparation under 56GiB/no swap and passed 16 selected-field exact checks. This used the existing native-H3 GGUF compatibility patch; it did not run GPU inference or validate a physical 64GB machine. Three ignored ModelPatcher destructor exceptions occurred at interpreter shutdown after the checks. See [validation evidence](docs/validation/E103-host-memory.json).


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

### E107 validation status (12 December 2026)

Variant f93cbe2 completed one 5-second 480p request under a 64GiB/no-swap cgroup: 1007.990s cold E2E including NAS reads and initial packing, 10.26–10.91s for each packed 50-block execution, and 17.885s video VAE. It closed 15.525GiB of owned Qwen packs and discarded 4.502GiB of private VAE sources, with no OOM or new Xid. This is not physical-64GB certification or a warm-throughput claim.

Candidate 6ee8bfa bounds language-pack capacity to 0.576GiB versus 14.412GiB, uses meta layout scanning and an explicit cache policy. Actual conditioning SHA256 matches the completed variant. Initial-noise records were empty and do not establish noise parity. Its independent monitor stopped during backbone preparation when a GPU-process query exceeded 10 seconds; full sampling and warm throughput remain unmeasured. No automatic retry, publishing or default change followed. See [sanitized validation](docs/validation/E107-host-lifecycle.json).


### E108: SSD and constrained-memory follow-up (12 December 2026)

With all five checkpoints on a verified local SSD, the explicit registered-pinned allocator (39074f0) completed cold and first hot 5-second 480p requests under a 64GiB/no-swap cgroup: **589.795s / 225.583s E2E**. Hot conditioning, sampler and video VAE took 107.959 / 91.103 / 16.924 seconds. The next hot request stopped with GPU1 Xid13/43 and a CUDA illegal instruction; no allocator OOM/retry was observed. This is not queue-stability or physical-64GB certification. No matched speed-profile, longer-video or higher-resolution result is available. Optional exact file-backed VAE policies have two complete GPU videos but failed repeated-request acceptance; they are not defaults. Old empty noise/sampler records do not prove parity or finite intermediate latents; real decoded float-media checks remain valid. See [sanitized results](docs/validation/E108-ssd-memory.json).


### Experimental source flush batching

Optional `H3_HOST_SOURCE_FLUSH=batch` performs one final flush before committing
file-backed original VAE sources; `per_tensor` remains the default. CPU byte,
identity and failure-atomicity fixtures passed. The corrected `37d8d86` chain
completed ten baseline generations; no isolated flush speedup is established.
Increased transient dirty pages may affect RAM usage.
This is not an established acceleration. See [host policies](docs/HOST_MEMORY.md).

Linux mapped-source flushes now call synchronous `msync` with the Python GIL
released. This preserves the completed-write barrier and error propagation
while allowing monitoring threads to run during SSD I/O; no safety timeout is
relaxed. Seventeen Linux CPU checks and ten protected baseline generations
passed; see the dated acceptance update below.

Optional `H3_HOST_VAE_KEEP_GPU=1` in compact mode retains exact prepared decoder
shards on GPU after a successful decode, then releases their CPU pack copies.
Oversized donated buffers are compacted first. This targets the observed 8GiB
CPU pinned reserve at the cost of about 2.3GiB per GPU between requests. It can
reduce available sampler VRAM; admission reserves 2GiB before compaction and
does not catch/retry allocation errors. Full pack bytes matched and host reserve
fell 40→32GiB, but hot reuse failed with GPU1 Xid13/43. Keep it off; see
[host policy](docs/HOST_MEMORY.md).

`H3_HOST_QWEN_RELEASE_VISION=1` separately frees the compact encoder's CPU vision
pack after its H2D event completes. GPU bytes/layout remain for later reference
images in the same request; original parameters are restored normally. This
targets its ~2GiB transient pinned reserve during language encoding. CPU actual
forward/reuse/failure tests pass; GPU validation is pending. Default is off.

### E108: measured file-backed follow-up

Candidate `06f50f3` completed cold/hot1 videos under a 64GiB/no-swap quota in **764.122 / 294.549 seconds**. Sampled anonymous peak fell from 63.247 to 46.667GiB, but low-loss end-to-end speed was not achieved: hot conditioning/sampler/video VAE took 159.434 / 107.655 / 17.895 seconds. Hot2 again stopped at its fifth step with GPU1 Xid13/43 and an illegal instruction. Passing four short resident dense-Flash/no-LoRA block diagnostics does not certify production Kitchen/LoRA/streaming reuse. The corrected collector proves nonempty noise/conditioning parity across three requests, eight finite callbacks per success and four before failure; both completed media decode. Same-input repeats differ: sampled raw-frame PSNR 21.530dB, audio RMSE 0.005296. The cause is unresolved; do not claim lossless output or subjective quality. This optional policy is not a speed default; matched speed/long/high-resolution tests remain unrun. See [sanitized evidence](docs/validation/E108-ssd-memory.json).

### 2026-12-13 memory-chain follow-up

Candidate `37d8d86` completed ten protected generations at 200W/GPU. Hot E2E:
480p/5s **133.192–136.474s** (128GiB), 480p/10s **279.081s** and
1280×736/5s **297.027s** (128GiB). The 64GiB 480p/5s control completed in
**248.950/272.095s**: encoding took 124.432/145.537s and reread about 16.66GB
from SSD, while sampler/VAE remained about 96–99/18s. It runs, but the low-loss
64GB target is incomplete. Different shapes/groups are not strict speed ratios.

The optional GPU-VAE candidate `773c4a1` proved complete CPU/GPU pack byte
parity and released measured host allocator reserve **40→32GiB**, then failed
hot1 at its third sampling step with GPU1 Xid13/43 and an illegal instruction.
No allocator OOM/retry was observed; the last GPU1 sample was 51°C with about
8GB free VRAM. Cause is unresolved. Its cold success includes checksum and an
extra decode and is not ordinary performance. Same-latent VAE outputs differ;
no lossless claim. **Keep GPU VAE retention off; queue acceptance failed.**
Vision-release `f219fd9`, 60GiB headroom and CUDA-event traces remain GPU-untested.
New flags remain off by default. See [sanitized results](docs/validation/E108-memory-chain-20261213.json).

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
