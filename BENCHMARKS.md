# Faster Ideogram 4.6 runs

## Editing with the official preset, 16 December 2026

Forge Neo on an RTX 5090, INT8 ConvRot checkpoint and Qwen encoder, FLUX.2 VAE, seed 4612, 12 Euler steps, Ideogram4Scheduler, CFG 1. These are individual local API requests, including image encoding. GPU memory is sampled across the device. Model loading and cached data affect timings.

| Edit | Output | Time | Peak GPU | Forge RAM |
| --- | --- | ---: | ---: | ---: |
| Green sweater, first run | 512 × 512 | 18.3 s | 11.62 GiB | 20.06 GiB |
| Garden background | 512 × 512 | 8.7 s | 11.84 GiB | 20.17 GiB |
| Two references via init_images | 512 × 512 | 21.8 s | 12.68 GiB | 20.16 GiB |
| Same two via ImageStitch, warm | 512 × 512 | 7.1 s | 11.81 GiB | 20.16 GiB |
| Magic Prompt on, Snapback off | 512 × 512 | 44.6 s | 13.54 GiB | 21.51 GiB |
| Bookshop background, native mode, match first reference | 3840 × 2160 | 210.7 s | 18.95 GiB | 21.10 GiB |

The two input paths produced identical pixels. Their different loading states prevent a speed comparison. The UHD edit spent 194.5 seconds denoising, used tiled decoding and restored the source dimensions after processing on the model's 32-pixel reference grid. Magic Prompt was off except where indicated. The faster upscaled results below measure a different workflow.

These measurements use the same RTX 5090, INT8 ConvRot checkpoint and Qwen encoder as the original tests below. With Forge SageAttention selected, its 256-wide head fallback can use an installed FlashAttention 2 kernel. Other Forge attention choices keep their selected behavior. GPU memory is device-wide. Each number is one complete request; timings have about 0.5 s sampling uncertainty.

| Output | Original 12 steps | Faster 12 steps | Speedup | GPU peak | 4-step TurboTime preview |
|---|---:|---:|---:|---:|---:|
| 1024 × 1024 | 11.7 s | 10.1 s | 1.16× | 11.91 GiB | 11.2 s |
| 2048 × 2048 | 45.3 s | 28.8 s | 1.57× | 18.91 GiB | — |
| 3840 × 2160 | 136.6 s | 69.8 s | 1.96× | 16.66 GiB | 43.7 s |
| 4096 × 4096 | 498.5 s | 219.9 s | 2.27× | 21.63 GiB | 100.9 s |

At 1024 × 1024 with a fresh prompt the faster path sampled 12 steps in 2.897 s (4.14 steps/s). aoleg reports 2.5–2.9 INT8 ConvRot steps/s on the same GPU, size and step count. The two workflows have different loading and timing boundaries. [aoleg’s benchmark](https://github.com/aoleg/forge-neo-ideogram)

The FlashAttention path keeps the full resolution, model weights, scheduler and step count. Different attention kernels can produce different pixels at the same seed. Set `PI_I46_FLASH_ATTENTION=0` before starting Forge to compare against the stock fallback. Large images can use tiled VAE decoding.

## How other users get shorter times

| Technique or configuration | Published evidence | What it means for this extension |
|---|---|---|
| Render small previews and reuse the prompt | On an RTX 3060 12 GB, Easy Seed Hunter measured 85 s for the first preview including its prompt rewriter, then 15 s for another preview with the same prompt. A 4 MP final took about 3 min. [Author’s workflow and timings](https://github.com/Bambushu/ComfyUI-Ideogram46-EasySeedHunter) · [Reddit discussion](https://www.reddit.com/r/comfyui/comments/1ygybbk/ideogram_46_in_comfyui_on_nvidia_mac_easy_seed/) | Their final runs the model again using the preview as a reference. Our opt-in fast output runs the model on a smaller canvas and enlarges the image with Lanczos. Native mode runs the model at the requested size. |
| Use fewer diffusion steps | The TurboTime model card documents an experimental transfer of the original 4.0 adapter and a four-step setup. On an H200 at 768 × 1024, the author measured a 0.81 s median over 546 two-step edit previews after load and warmup. At 1920 × 1088 an RTX PRO 6000 Blackwell 96 GB took a median 2.551 s for text generation and 3.712 s for editing over three warm runs. [Model card](https://huggingface.co/akhaliq/Ideogram-4.6-dev-TurboTime/blob/2182c7522c08a89876219ff2bc7d6107300a00a4/README.md) · [Demo discussion](https://www.reddit.com/r/StableDiffusion/comments/1yh4dku/ideogram_46_dev_turbotime_lora_2step_editing/) | Lower step counts can change details, text and edit fidelity. Compare against our four-step measurements at the same size. |
| Use compatible attention kernels and reduced precision | aoleg reports 2.5–2.9 sampling steps/s with INT8 ConvRot and 1.4–1.8 with BF16 on the same 5090 at 1024 square. [Forge measurements](https://github.com/aoleg/forge-neo-ideogram) | Our 12-step before/after tests isolate the FlashAttention change on the same machine and files. |
| Forecast some model evaluations | At about 4 MP and 12 steps, one RTX 3090 tester measured 35 s with forecasting off and 29 s with it on. [Tester’s report](https://www.reddit.com/r/StableDiffusion/comments/1yguy2b/introducing_ideogram_46_dev_with_open_weights/) | The feature predicts intermediate results. Our 4.6 benchmark uses all 12 evaluations. [4.6 forecasting implementation](https://github.com/Mozer/ComfyUI-Spectrum-Ideogram46) |
| Compare like-for-like editing tasks | One RTX 5090 user reports about 20 s for a 3 MP edit with two references. A 4070 Ti SUPER 16 GB user reports 53 s for a particular INT8 café edit in native ComfyUI. [5090 discussion](https://www.reddit.com/r/StableDiffusion/comments/1ygv5tj/ideogram_46_first_impressions_its_good/) · [4070 Ti SUPER test](https://www.reddit.com/r/StableDiffusion/comments/1ygxdha/ideogram_46_cool_feature_on_the_edits_that_leave/) | These tasks have different reference counts and hardware. Neither figure establishes native 4096-square speed. |

## Fast output and native generation

| Requested file | Model render | Steps | End to end | Sampling | Peak GPU |
|---|---|---:|---:|---:|---:|
| 3840 × 2160 | 1024x576 + Lanczos | 12 | 18.0 s | 1.439 s | 12.45 GiB |
| 4096 × 4096 | 1024x1024 + Lanczos | 12 | 20.0 s | 3.088 s | 12.78 GiB |
| 3840 × 2160 | 1024x576 + Lanczos | 4 | 28.3 s | 0.474 s | 11.66 GiB |
| 3840 × 2160 | Native | 4 | 28.2 s | 19.018 s | 16.26 GiB |

Fast output retains the chosen file dimensions. A smaller model canvas reduces fine detail. The four-step preview additionally changes denoising. Sampling excludes prompt processing, VAE decode, resizing, offloading and image delivery.

The TurboTime hosted measurements use a fused adapter. Here it runs as a request-scoped side calculation so an INT8 checkpoint can also be used without permanently merging weights. This has setup and compute overhead. Fewer steps need not give the lowest complete request time, particularly on small or enlarged outputs. The original adapter is covered by the upstream 4.0 and 4.6 model conditions. [Publisher’s usage notes](https://huggingface.co/akhaliq/Ideogram-4.6-dev-TurboTime)

## Timed edits and checking the build

A 3840 × 2160 red-to-blue mug edit using Fast output took 19.9 s with a 10.88 GiB GPU peak. The fast edit used a reduced model canvas and enlarged the final image. A separate 1024 × 1024 native edit with the four-step TurboTime transfer took 6.8 s. These are end-to-end Forge requests with Magic Prompt off.

The full source suite passed 286 tests plus 61 subtests on the tested host. A separate live checkpoint-switch check generated with 4.6, Ideogram 4.0 using Auto and CFG 1, then 4.6 again. Both UI slider bindings were exercised through Gradio callbacks and real rendering ran through the Forge API.

## First and repeated Fast UHD requests

These requests used the same prompt and a 1024 × 576 model canvas enlarged to a 3840 × 2160 PNG. The first request on a fresh server took 32.7 s at 12 steps. The next took 4.3 s at 12 steps, including 1.382 s of denoising. A four-step repeat took 5.0 s overall and 0.460 s of denoising. Both repeats hit the text-feature cache and peaked at 10.86 GiB GPU usage. Per-request wall time varies with loading, transfers, scheduling and PNG delivery.

Native 4096 × 4096, four steps without an adapter took **82.7 s** and peaked at **20.84 GiB** GPU usage.

Native 4096 × 4096, four steps with TurboTime and bounded adapter memory took **100.9 s** and peaked at **22.20 GiB** GPU usage.

Fast UHD, 12 steps, same prompt with a new seed took **3.7 s** and peaked at **10.86 GiB** GPU usage.

On the same 4096-square four-step TurboTime case, limiting adapter intermediates reduced the GPU peak from 31.56 to 22.20 GiB and elapsed time from 142.7 to 100.9 s.

<!-- optimized-46 -->
# Ideogram 4.6 dev speed and memory

Measured December 10, 2026 on an RTX 5090 (32 GB), Forge Neo `e7830806`, PyTorch 2.13.0+cu130. One image per request, 12 steps, CFG 1, Euler, seed 4612. Each row uses INT8 ConvRot for both the checkpoint and Qwen encoder, plus a full FLUX.2 VAE. Magic Prompt was off. Time covers the Forge API request including image encoding. GPU usage is device-wide. Forge RAM is process working set. Sampling every 0.5 seconds can miss brief peaks.

| Output size | Run | Seconds | Peak GPU (GiB) | Peak Forge RAM (GiB) | VAE decode |
|---|---|---:|---:|---:|---|
| 1024 × 1024 | First request after encoder switch | 34.1 | 11.91 | 26.85 | full frame |
| 1024 × 1024 | Identical prompt and seed, cached | 7.1 | 11.92 | 20.25 | full frame |
| 1024 × 1024 | New prompt, loaded model | 11.7 | 11.99 | 19.87 | full frame |
| 2048 × 2048 | Loaded model | 45.3 | 18.97 | 19.87 | full frame |
| 3840 × 2160 | Native UHD | 136.6 | 16.94 | 20.29 | Forge tiled 64 / overlap 16 |
| 4096 × 4096 | Native square | 498.5 | 23.51 | 20.48 | Forge tiled 64 / overlap 16 |

The first and repeated 1024-square outputs were pixel-identical. Timings are individual observations. Prompt length, reference images, offloading, attention backend and power limits affect speed.

## Community reports

| Public report | Time | Comparison with our run |
|---|---:|---|
| 1024 × 1024, RTX 5090, 12 steps, Forge Neo | 2.5–2.9 steps/s INT8 ConvRot, 1.4–1.8 steps/s BF16 | Same GPU and size. These rates describe sampling only. Our INT8 sampling time is reported below the table when available. [aoleg’s measurements](https://github.com/aoleg/forge-neo-ideogram) |
| 1024 × 1024, RTX 4090, 12 steps | ~10 s | Our RTX 5090 took 7.1 s with the same prompt cached and 34.1 s on the first request after switching encoders. The author did not specify cache state or timing boundaries. [Tester’s report](https://www.reddit.com/r/StableDiffusion/comments/1ygv90w/ideogram_46_dev_is_out_with_open_weights_edit/) |
| About 4 MP, RTX 3090, INT8, SageAttention, 12 steps, text-to-image | 35 s baseline, 29 s with Spectrum | Reported by MozzyWoz. Exact dimensions and cache state were unspecified. Our 2048 × 2048 run took 45.3 s end to end, including 36.0 s sampling. The public timing boundary was unspecified. [Launch discussion](https://www.reddit.com/r/StableDiffusion/comments/1yguy2b/introducing_ideogram_46_dev_with_open_weights/) |
| About 4 MP, RTX 5090, multiple-reference edit | ~67 s | Secondary account of a community run. Different task from our text generation. Exact dimensions, steps and cache state were unspecified. [DotAI Times](https://dotai.jp/times/articles/2676) |

I found no public time with matching GPU, dimensions, task and step count for the native UHD or 4096-square runs in this check. Two-step TurboTime results use a different sampling recipe.

Our RTX 5090 completed the 1024-square sampling loop in 3.956 s (3.03 steps/s), with 11.7 s for the complete fresh-prompt request. CUDA stream events timed all 12 steps. Other extensions, attention kernels and timing methods may differ.

## Editing and local Magic Prompt

A single-reference 512 × 512 edit changed a red mug to blue. With the INT8 checkpoint and BF16 Qwen running the official Magic Prompt adapter, the complete request took 32.0 s and peaked at 19.54 GiB device-wide GPU memory. A separate cold 512 × 512 BF16 checkpoint and BF16 Qwen text-to-image run with Magic Prompt took 126.3 s and peaked at 20.06 GiB. Editing and text generation use different captioning stages.

<!-- historical-ideogram-4 -->
# Release-candidate measurements — 2026-09-10

These are local engineering checks, not a broad quality evaluation. No downloads or Forge core edits were needed. Pipelines and isolated Gradio components were tested separately. Normal Forge UI/API generation still needs a post-install restart and smoke test. The historical V2 measurements below are not new V3 speedup claims.

## Machine and scene

RTX 5090, 32 GB advertised VRAM, approximately 96 GiB system RAM; driver 616.92; PyTorch 2.13.0+cu130, Transformers 4.57.6, Gradio 4.40.0. Forge Neo's installed quantization/attention backend was used in the INT8 run. Other standalone runs used the portable attention fallback.

1024×1024, batch 1, seed 1234, Default-20 full guidance; a brass compass on a nautical chart. No style/bypass adapters. Conditional/unconditional FP8 E4M3 scaled, Qwen3-VL-8B FP8 scaled and Flux2 VAE, except where INT8 is specified.

## Quality-preserving work

| Check | Before | Candidate | Evidence |
| --- | ---: | ---: | --- |
| Warm full generation | 26.59 s | 26.33 s | Same weights; output pixels identical |
| Warm peak PyTorch allocation | 20.47 GiB | 20.09 GiB | Same run pair; cold initialization excluded |
| Text-encoding peak allocation | 10.95 GiB | 9.22 GiB | Full sequence retained; captured text features identical |
| Cached feature tensor size | 461,021,184 bytes | 24,813,568 bytes | Approximately 94.6% smaller |
| Warm text encoding | 0.581 s | 0.577 s | Main improvement is memory, not a large latency gain |

The before/after generation comparison replaced the old pipeline call/text capture while keeping the same loaded candidate weights. It is not a fresh installation benchmark of every old component. An attempted text-prefix-only forward changed conditioning and was discarded.

## Final capacity test

The final sampler/memory code ran both cases in one process with cuDNN benchmarking disabled, full precision-preserving guidance, unchanged weights, and the same seed. Capacity was enforced using PyTorch's allocator limit. No reduced resolution, step count or replacement guidance model was used.

| Simulated allocation budget | Generation | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: |
| 24 GiB, resident diffusion pair | 39.45 s | 19.19 GiB | 20.56 GiB |
| 4 GiB, RAM-backed block streaming | 100.05 s | 2.79 GiB | 3.92 GiB |

**The two final output images were pixel-identical.** This supports this scene/configuration, not every possible image. Streaming is slower because weights cross PCIe. The first generation includes cold work; do not compare these times directly with warm acceleration tests. Allocated/reserved values exclude some driver/context and non-PyTorch memory. A 4 GiB allocator cap on a 5090 does not prove operation on a physical 4 GB card.

Earlier cross-process streaming comparisons differed by up to four 8-bit channel levels and failed a strict one-level comparison. The final paired test fixed the comparison conditions; no general bitwise guarantee across kernels/devices is claimed. Removing the extension's global cuDNN benchmark toggle and parking guidance before 24-GB decoding also avoided unnecessary cold workspace pressure.

## Optional approximations

| Same-run comparison | Full evaluation | Acceleration | Time reduction |
| --- | ---: | ---: | ---: |
| FP8 + Spectrum | 26.31 s | 19.83 s | 24.6% |
| FP8 + First Block Cache | 26.61 s | 19.48 s | 26.8% |
| INT8 convrot conditional + INT8 convrot text encoder, FP8 guidance | 20.17 s | 15.26 s with Spectrum | 24.3% |

Spectrum forecast 5 of 20 steps; First Block Cache reused 11 of 40 guidance-branch forwards. Repeated accelerated runs were repeatable in these tests. Fine details changed with Spectrum; First Block Cache softened texture. Neither is enabled by default. INT8 and FP8 are different weight representations, so their images are not expected to match.

These acceleration measurements preceded removal of the global cuDNN benchmarking toggle; they are warm runs and should be remeasured in the user's actual host configuration. No claim is made that all measured speedups combine.

## Regression coverage and remaining validation

- V2 baseline: 774 CPU checks across 28 suites. V3 adds 26 checks for preset registration, cache identity, multiple adapters, memory release and quantization boundaries. One optional suite requires local adapters; GPU scripts run separately.
- Three tiny real-CUDA checks passed: mixed NF4/dense text-encoder load and streaming, streamed LoRA, streamed LoKr. NF4 used authentic bitsandbytes packed statistics, with exact output agreement to its reference fixture.
- Real full-image FP8 and INT8 convrot text encoders passed. Modern metadata remapping, malformed metadata rejection and missing-language-weight refusal are covered by CPU tests.
- Gradio panel rendered in a standalone local preview. Selection visibility, control order, non-Ideogram passthrough, changed host signatures and unrelated module preservation have automated checks.
- Not validated: physical RTX 30/40 GPUs, all resolutions/batches, all model releases, full-model NF4 quality, every FP4/MXFP8 kernel, raw GGUF loading, every third-party extension combination or future Forge version.

Reproduce capacity tests with `tests/benchmark_gpu.py --help`; supply explicit local model paths and a disposable output folder. Small CUDA fixtures: `tests/test_quantized_components_gpu.py`. Do not run large GPU tests while Forge is generating.

## Acceleration choices and sources

We delegate existing attention and modern quantization operations to [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo), with local contract checks and fallback. Its SageAttention implementation falls back for the tested 256-wide Ideogram heads; this is not advertised as a Sage speed gain.

The existing velocity Spectrum implementation was retained and compared with the model-specific work in [ComfyUI Spectrum Ideogram4](https://github.com/Nif00/ComfyUI-Spectrum-Ideogram4). The new First Block Cache independently adapts the residual-reuse idea documented by [Comfy-WaveSpeed](https://github.com/chengzeyi/Comfy-WaveSpeed), without importing ComfyUI or replacing global operators.

[TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache) uses model-specific behavior; no verified Ideogram calibration was established here, so arbitrary coefficients were not added. Compilation is not enabled automatically: cold compilation, changing shapes, quantized operators and CPU streaming require their own compatibility and performance measurements. Distilled Turbo/Instant recipes remain explicit choices rather than silent substitutes for full guidance.
