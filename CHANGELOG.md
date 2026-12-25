# Optional automatic acceleration | 2026-12-25

- Update this extension, then install [Project Invisible Accelerator](https://github.com/mishrasiddharth08/Project-Invisible-Ideogram4-extension/tree/accelerator) separately. Restart Forge Neo. Choose Auto for PRICE on Ideogram 4 or native Spectrum on 4.6. Choose Exact to disable both.
- The first Ideogram 4 render calibrates PRICE. Changing the prompt, references or settings may trigger calibration again. For single renders, Exact can be quicker.
- Improve batch progress and reference editing in img2img. Keep standalone generation available when the accelerator is absent.
- 107 automated checks passed across both extensions. Both tabs showed Auto in Forge. Earlier RTX 5090 measurements tested the methods separately. The final Auto release has no new full-resolution GPU comparison. Other models remain unverified.

# Ideogram 4.6 editing | 2026-12-16

- Apply the official 12-step Euler preset to both Forge tabs. Save the actual scheduler, guidance and schedule parameters with the image.
- Accept ordered references from img2img and ImageStitch Integrated. Add first-image sizing, Snapback, caption validation and advanced schedule controls.
- Use the editing workflow's Magic Prompt seed and token limit. Read the sampling schedule from the GPU once per run.
- Verify clothing, background, two-reference and native UHD edits. See [measurements](BENCHMARKS.md).

# Ideogram 4.6 image size sliders | 2026-12-10

If Width or Height stops at 2048, update the extension and restart Forge Neo. A checkpoint scan could briefly hide the selected model and reset both bars. The sliders now wait for that scan. Typing 2160 for UHD also keeps that height after you click away.

Tested in the browser with the 4.6 INT8 checkpoint and the saved Ideogram preset. Dragging Width reached 3808 without moving Height. Both tabs reached 8192 in steps of 16, and the typed 3840 × 2160 size stayed set. The Python suite passed 309 tests and 61 subtests. The browser rounding regression test also passed.

# Ideogram 4.6 prompt and LoRA fixes | 2026-12-10

Update the existing extension, restart Forge Neo, and retry your prompt.

- Forge now uses the saved checkpoint when it sets up the width and height sliders before the checkpoint dropdown has populated. A saved Ideogram 4.6 preset can open directly at its full size range in txt2img and img2img.
- Long lists of valid hex colors now work in pasted 4.6 prompts. Put your most important colors first. Each scene element uses up to five colors, and the overall style uses up to sixteen.
- Pasted JSON prompts can omit the `type` field on recognizable scene elements. A sign with a `text` field is treated as lettering, and an item described by `desc` is treated as an object.
- Pasted line breaks and tabs inside descriptions now work. If Forge previously cut off an optional color list before its first color, generation can continue with an empty list. Paste the original JSON to restore the colors.
- Image LoRAs that use underscores in layer names now load when those names match the model. The reported character LoRA generated successfully with the INT8 checkpoint and INT8 text encoder.
- On an RTX 5090 at 512 × 512 and 12 steps, the same seed produced identical pixels for inferred and explicit element types, and for pasted and escaped line breaks and tabs. Disabling the tested LoRA restored the original pixels. The 15-color element also produced identical pixels to a manually shortened five-color list at 512 × 512 and four steps. The extension suite passed 307 tests and 61 subtests.

# Ideogram 4.6 dev support | 2026-12-10

- Select either Ideogram 4 or 4.6 in the existing Forge checkpoint selector.
- Generate 4.6 images and edit one reference in img2img.
- The 4.6 width and height controls follow the model resolution limits. Optional local Magic Prompt expands instructions using Qwen3-VL.
- Speed up high-resolution 4.6 attention on compatible Forge SageAttention setups using the existing FlashAttention 2 installation. Tested native UHD and 4096-square at 12 steps.
- The [compatibility and performance guide](docs/IDEOGRAM4_AND_46_GUIDE.md) lists the tested formats and hardware.

# Native sampler handoff — 2026-10-23

- Preserve selected native sampler/scheduler controls; configuration presets no longer hit an Euler-only rejection.
- Execute installed sigma samplers through an explicit flow-to-VE bridge, including native img2img latent entry, previews and truthful metadata.
- Validate schedules and fail explicitly for unsupported model-specific contracts; no silent fallback.
- Live RTX 5090 checks: iPNDM/SGM Uniform and Heun/Karras txt2img; Euler/Simple img2img, with saved outputs.

# Native Spectrum preview — 2026-10-23

- Repair native live-preview delivery when the global preview switch is off; restore other models' preferences after the job.
- Avoid duplicate final VAE decode and throttle intermediate preview decoding to one per second.
- Show clean endpoint estimates without changing sampled pixels; use Forge's single native progress bar.
- Use the installed Forge Flux2 RGB preview coefficients with correct Ideogram unpacking; avoid per-step VAE transfers/decodes.
- Resolve unique native LoRA aliases such as Gray. The later sampler handoff supersedes the initial Euler-only selection policy.
- Use Forge Neo's installed Spectrum and existing controls; remove private forecasting.
- Move extension controls to native Settings; no extension accordion.
- Supersede the earlier dual-bar UI request with native percentage/ETA progress, developing previews, final-image handoff and model-switch cleanup.
- Validate request compatibility early and report failures honestly.
- Include native Spectrum regression tests and an explicit full-weight GPU check.
- Keep model acquisition manual and preserve community credits.
- Tested on RTX 5090; other GPUs and future Forge versions remain unverified.

# V3 audit fixes — 2026-09-10

- Restore the native top-left `ideogram4` UI Preset removed in V2, without enum-member surgery or Forge core edits; preserve existing settings and stock presets.
- Include text encoder, VAE, checkpoint/adapter file identity and adapter policy in the pipeline cache. Keep unchanged selections fast; reload changed weights.
- Prevent permanently merged TurboTime pipelines leaking into other recipes.
- Release runtime adapter owners and streaming block hooks when unloading or dropping guidance weights.
- Keep multiple runtime LoRAs active together; honor signed and zero strengths, and UI argument slices starting at zero.
- Preserve weights when Forge converts header quantization metadata in place; remap encoder markers together with their original weights.
- Route rotated FP8 through Forge and accept scalar FP8 scales with singleton dimensions.
- Add 26 regression tests plus a real installed-Forge preset/Gradio integration check.

# V2 release candidate — 2026-09-10

- Compact exact text-feature capture and two-entry LRU; unload releases prompt tensors.
- Skip unconditional zero-feature projection; avoid redundant CPU offload cleanup.
- RAM-backed block streaming with runtime adapter device alignment.
- Preserve checkpoint precision and sampling recipe; disable silent quality-reducing OOM recovery.
- Recognize modern quantization descriptors and reject unsupported/missing backends.
- Text-encoder NF4/mixed-dense loading; preserve all converted quantization scales and reject missing language weights.
- Delegate compatible attention to Forge; preserve masked attention semantics.
- Retain Spectrum; add opt-in experimental First Block Cache with separate histories and no stacking.
- Simplify recipes, acceleration and adapter controls; scope styling.
- Move Forge helpers into pi_ideogram_forge; retain only engine.py in scripts.
- Namespace configuration, prompt and asset imports so generic module names cannot collide with other extensions.
- Stop mutating shared Forge preset enums, global cuDNN flags and Config-Presets files.
- Remove the remaining hidden debanner download; keep local optional assets intact.
- Narrow API alias interception to known Forge modules; add host signature guards.
- Apache-2.0 license, upstream notices, regression checks and measured limitations.
