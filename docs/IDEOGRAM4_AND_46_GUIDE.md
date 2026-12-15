# Ideogram 4 and 4.6: technical guide

Start with the [README](../README.md) for installation. The [historical guide](IDEOGRAM4_LEGACY.md) retains earlier 4.0 instructions. Its older benchmark statements are not 4.6 claims.

## Two workflows, one extension

| Checkpoint | Generation | Existing picture |
|---|---|---|
| Ideogram 4 | Conditional model with its chosen guidance arrangement | Experimental latent img2img; denoising strength applies |
| Ideogram 4.6 dev | One CFG-free transformer | One or more ordered references |

The 4.6 checkpoint header identifies its reference projection. A filename alone does not convert a model. Compatible encoder and VAE files can serve both families. Changing their explicit selections requests a different pipeline.

Generation uses the extension's pipeline behind Forge's ordinary UI and output machinery. This is a version-bound compatibility bridge, not a fully native Forge model backend. Native Hires. fix, negative text conditioning, masks, variation seeds and prompt arrays are unsupported. Image and Qwen conditioning adapters have separate scoped paths; Magic Prompt remains a separate caption-generation feature. See the [format/adapter matrix](QUANTIZATION.md).

## Files and formats

Use compatible single-file safetensors. BF16 4.6 text generation and single-reference editing have passed real local-weight checks. INT8 ConvRot checkpoint plus INT8 ConvRot encoder generation has also passed real local checks. See the [current matrix](QUANTIZATION.md).

The shared loader includes Forge-backed quantization paths such as INT8 ConvRot. That does not prove every converted file works. FP8/NF4 4.6 files are not advertised as validated. GGUF and raw sharded Diffusers folders are outside this checkpoint workflow. Missing/incompatible backbone weights fail rather than being silently accepted.

For 4.0's full guidance recipe, use a matching conditional/unconditional pair. A compatible replacement adapter is a different arrangement. Do not add 4.0 unconditional weights to the single-model 4.6 route.

## Sampling and reference editing

The 4.6 default recipe is 12 Euler steps, CFG 1, with resolution-aware logit-normal parameters `mu=1.25`, `std=2.25`, `alpha=0.25`. Forge's Steps value is honored. Each step performs one model evaluation; changing a sampler selector does not create arbitrary-sampler support.

Text generation includes an assistant prefix; editing uses the reference-aware text template. References are encoded in 4×4 latent patches, generated images in 2×2 patches. Each family uses its own latent normalization constants. Reference sides are snapped to a 32-pixel grid when required; Forge uses Width and Height unless first-reference sizing is enabled.

The 4.6 img2img upload supplies reference tokens rather than 4.0 noise/image blending. Its denoising slider is not an instruction-edit strength control. When reference and output sizes match, upstream Snapback restores areas judged unchanged after decoding; this changes final pixels.

### Official preset and Forge controls

The [inference guide](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md) defines `V4_6_TURBO_12`. Selecting 4.6 sets both tabs to 12 steps, Euler, Ideogram4Scheduler and CFG 1. The pipeline uses one prediction per step, equivalent to BasicGuider. A custom step count or changed edit schedule is recorded as Custom. The [ComfyUI workflow](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram_4_6_image_edit.json) uses its own resizing and preview nodes. Forge follows the Python pipeline for reference sizing and uses the Forge gallery. Pixel identity across applications is unverified.

Use the img2img upload first, then optional ImageStitch Integrated gallery entries in order. For the API, pass ordered base64 images in `init_images`. Reference images share a budget of 20,480 tokens. The text budget is 2,048 tokens. Explicit output sizes use the normal 16-pixel grid. Matching the first reference reproduces the Python pipeline's omitted-size behavior in Native mode, including restoring the original dimensions after processing on a 32-pixel grid.

The following keys under `override_settings` correspond to **Settings → Ideogram 4.6 editing**.

| Key | Default | Effect |
| --- | --- | --- |
| `pi_i46_edit_match_size` | false | Use the first image's size instead of the sliders |
| `pi_i46_edit_snapback` | true | Restore regions identified as unchanged from the first reference at matching sizes |
| `pi_i46_edit_warn_caption` | false | Allow schema warnings for JSON captions in text generation and edits |
| `pi_i46_edit_mu` | 1.25 | Base logit-normal mean |
| `pi_i46_edit_std` | 2.25 | Positive standard deviation |
| `pi_i46_edit_alpha` | 0.25 | Resolution adjustment |

The optional Magic Prompt edit stage uses the official configuration with seed 42, temperature 0.7, top-k 20, top-p 0.8 and a maximum of 8,192 new tokens. The Forge seed controls image noise separately. Leave Magic Prompt off to skip caption generation. Use compatible single-file weights from the format matrix. The upstream CLI's Diffusers repository loader and its precision options are separate from Forge's loader.

## Image and text conditioning adapters

Put compatible adapter safetensors in a Forge LoRA folder. Use an exact filename/stem or unique native alias. These example names are placeholders for your own compatible files:

```text
A portrait in soft window light <lora:image-style:0.7> <lora:qwen-conditioning:0.5>
```

Both image and conditioning paths accept ordinary LoRA plus full or ordinary matrix-decomposed LoKr. Native `lora`, `lyco` and `lokr` tags are recognized. Strength must be finite. The parser separates image and text adapters by their tensor targets, not by assuming every tag belongs to the image model.

Image adapters support compatible native fused-QKV DiT linears. Qwen adapters support resident language-layer attention q/k/v/o and MLP linears, including supported quantized backends. They do not target Qwen vision, generation-head, embeddings or normalization modules. Mixed image/text tensors in one adapter file, split-QKV image layouts, convolutional/CP/Tucker variants, DoRA and unsupported PEFT scaling options are refused. Shape compatibility alone does not establish training compatibility or visual quality.

Adapters add separate forward outputs without merging or requantizing base weights. The complete requested target set is validated before installation; hooks are removed on completion or interruption. Conditioning adapter entry/exit clears cached prompt features. Block-streamed Qwen conditioning adapters are currently unsupported.

Magic Prompt expansion runs first, with only its dedicated caption adapter. Ordinary Qwen conditioning hooks apply afterward while encoding the resulting caption; image adapters apply to the image model. This keeps a caption-generation adapter distinct from a conditioning/style adapter. See the [live validation matrix](QUANTIZATION.md#adapter-compatibility) for what has actually been tested.

### Optional four-step preview

The publisher documents transferring the original Ostris TurboTime adapter to 4.6. Add `<lora:ideogram_4_turbotime_v1:1>` to your prompt, set **Steps** to **4** and keep CFG at **1**. The extension checks the file fingerprint. This is an optional preview with different image detail from the standard 12-step run. The publisher lists both model agreements and limits this adapter transfer to noncommercial use. [Transfer model card](https://huggingface.co/akhaliq/Ideogram-4.6-dev-TurboTime) · [Local speed tests](../BENCHMARKS.md)

## Magic Prompt assets and behavior

Use the official local 4.6 adapter and matching sidecars:

```text
models/Lora/
    qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors
    system_prompts.json
    generation_config.json
```

Both JSON files must be together. The search also accepts `magic_prompt_lora/` beside the adapter or at its parent level. Processor assets are used from that directory when present; otherwise compatible bundled processor configuration is used. Missing files are not downloaded.

This optional feature needs a complete Qwen3-VL-8B encoder with vision and physical unquantized `lm_head.weight`, resident on the selected device. BF16 and the local INT8 ConvRot encoder have completed real Magic Prompt runs. The local INT4 ConvRot encoder also generated images with Magic Prompt off. INT4 Magic Prompt did not yield a usable caption in the text benchmark. The edit benchmark was stopped after five minutes. Recognized Forge quantized linears and portable FP8 use unmerged output hooks; this does not validate every file. NF4, unknown quant formats and streamed encoders are refused. Adapter hooks exist only during caption expansion and are removed before image conditioning.

Text generation follows the trained brief/caption protocol; editing includes the picture. One complete JSON object may have harmless surrounding prose, code fences or end markers. Malformed/truncated JSON, duplicate keys, additional JSON objects/values and trailing JSON fragments are refused; the parser does not repair a broken caption. Hitting the generation token limit remains an error.

Enable it in Forge Settings, or use one native `<lora:filename-or-alias:1>` tag. Exact filenames/stems and unique registered aliases work. Multiple adapters, ambiguous names, conflicting selections and weights other than 1 fail clearly. The generated caption and adapter name are recorded in metadata. Expansion adds time and memory use.

## Memory and large images

The 4.6 checks allow sides of 256–8192, multiples of 16, at most 16,777,216 total pixels and a 6:1 aspect ratio. A valid size can still exceed memory.

Packed Qwen sequences longer than 8192 positions use only the causal text prefix. Masked image/reference suffixes cannot affect preceding text mathematically; changed matrix shapes can still introduce floating-point differences. A tiny CPU Qwen test measured a maximum feature difference of `7.45e-09`. This does not establish identical full GPU image pixels.

One compact CPU feature entry is cached per pipeline, keyed by prompt, dimensions, encoder identity/dtype and exact packed text inputs. New seeds can reuse it; changed text/packing cannot. References are encoded anew. Unload clears the entry. Projected text features are cached separately within each generation.

Offloading reduces VRAM use by parking models in system RAM; transfers cost time. The diffusion model is parked before final VAE decode. This bridge does not change global CUDA/cuDNN policy.

### Fast output

For a quick large file, select **Fast output (1024 px + Lanczos)** under the 4.6 render mode setting. Unless matching the first reference, the native sliders specify the final file size. The model normally draws at about 1024 pixels on the long side, with a larger working canvas for very wide aspect ratios to preserve the 256-pixel minimum. References shrink proportionally. Forge records the working size and Lanczos enlargement in the image information. Small requests keep their original dimensions.

### Attention at large sizes

On Forge builds where SageAttention sends 256-wide heads back to PyTorch, this extension can use the installed FlashAttention 2 implementation for unmasked 4.6 generation. This changes the attention calculation’s rounding. Other models and explicit Forge attention choices use their own settings. The extension does not install a kernel. See [before-and-after results](../BENCHMARKS.md).

### Tiled VAE decode

**Settings → Ideogram 4.6 high resolution → VAE decode mode** offers Auto, Always tiled and Never tiled.

Auto estimates full-frame activations as `width × height × 128 × dtype bytes × 12`; tiling is chosen above 75% of free CUDA memory. If memory information is unavailable, sizes above 2048² use tiling. This is a conservative policy, not a measured peak prediction.

The native Forge `tiled_scale` path uses 64×64 latent tiles, overlap 16, 8× expansion and CPU output accumulation. Tiling bounds decode activations, not diffusion attention or reference-encoder costs. Tile-local normalization and attention can change colors, seams or other pixels.

## API options

Select the checkpoint, dimensions and steps explicitly. Select compatible encoder and VAE files with `forge_additional_modules`. Optional keys inside `override_settings` are:

| Key | Value |
|---|---|
| `pi_i46_magic_prompt_enabled` | `true` / `false` |
| `pi_i46_magic_prompt_adapter` | Local filename/path; blank means unambiguous auto-selection |
| `pi_i46_render_mode` | `Native` (default) or `Fast output (1024 px + Lanczos)` |
| `pi_i46_vae_decode_mode` | `Auto` / `Always tiled` / `Never tiled` |

For comparisons, record all model filenames, prompt, seed, dimensions, steps, generated Magic Prompt caption and decode mode. Disable a separate Refiner to isolate the base pipeline. Earlier 4.0 performance documents do not predict 4.6 or native 4K results.

## Attribution and update safety

See [official 4.6 code](https://github.com/ideogram-oss/ideogram4.6), [4.6 model files](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy), [4.0 files](https://huggingface.co/Comfy-Org/Ideogram-4) and [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo). The guide organization was informed by [aoleg/forge-neo-ideogram](https://github.com/aoleg/forge-neo-ideogram); its independent native-backend features are not claims about this project.

Keep a known-working backup outside Forge. [Update safety](../UPDATE_SAFETY.md) and [isolation](../ISOLATION.md) describe the boundary. The integrity verifier detects changed release files; it does not restore files or freeze upstream APIs. See [LICENSE](../LICENSE) and [NOTICE](../NOTICE) for component attribution; model licenses remain separate.
