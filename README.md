# Project Invisible — Ideogram 4 and 4.6 dev for Forge Neo

One extension for Ideogram 4 generation and Ideogram 4.6 generation/editing, using Forge's checkpoint selector, prompts, Generate button and gallery. This unofficial project uses a compatibility bridge; complete native Forge backend integration is not claimed.

## Installation

Already installed? Update your existing copy and restart Forge Neo to get the fixes for pasted JSON prompts and character LoRAs. [What changed and how it was tested](CHANGELOG.md)

1. Use [Forge Neo's `neo` branch](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo), then close Forge.
2. Download this repository with **Code → Download ZIP** and extract it.
3. Name the folder `project-invisible-ideogram-4` and put it inside `extensions`.
4. Check: `extensions/project-invisible-ideogram-4/scripts/engine.py`.
5. Start Forge and refresh its browser page with **Ctrl+F5**.

Keep one installed copy. Shared dependencies are not automatically upgraded. Download models manually.

## Optional acceleration

[Project Invisible Accelerator](https://github.com/mishrasiddharth08/Project-Invisible-Ideogram4-extension/tree/accelerator) adds one menu to **txt2img** and **img2img**. Install it in a separate folder beside this extension, restart Forge Neo and choose **Auto**.

| Model | What Auto does |
|---|---|
| Ideogram 4 | Uses PRICE with Euler and Automatic. The first render calibrates and takes longer. Try another seed with the same prompt and settings to use that calibration. |
| Ideogram 4.6 | Uses Forge Neo's built-in Spectrum immediately for generation and reference edits. |

Acceleration can change details. **Exact** disables both methods. **Off** leaves Forge's manual controls in charge. This extension still works on its own. [Setup and testing notes](https://github.com/mishrasiddharth08/Project-Invisible-Ideogram4-extension/blob/accelerator/CHANGELOG.md)

**Topics** · Forge Neo · Ideogram 4 · Ideogram 4.6 · text to image · image editing · LoRA · PRICE · Spectrum

## Model files

| Component | Example filename | Forge folder |
|---|---|---|
| 4.6 checkpoint | `ideogram_4.6_bf16.safetensors` | `models/Stable-diffusion` |
| 4.0 checkpoint | `ideogram4_fp8_scaled.safetensors` | `models/Stable-diffusion` |
| 4.0 unconditional partner | `ideogram4_unconditional_fp8_scaled.safetensors` | `models/Stable-diffusion` |
| Compatible Qwen3-VL-8B encoder | `qwen3vl_8b_bf16.safetensors` | `models/text_encoder` |
| Complete FLUX.2 VAE | `flux2-vae.safetensors` | `models/VAE` |
| Optional adapters | Compatible LoRA/LoKr safetensors | `models/Lora` |

Sources: [4.6 Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy), [4.0 Comfy](https://huggingface.co/Comfy-Org/Ideogram-4). Accept their access/license conditions. 4.6 uses one checkpoint, without a 4.0 unconditional partner. See the [format/testing matrix](docs/QUANTIZATION.md) and [measurements](BENCHMARKS.md).

## Generate or edit

Select **ideogram4**, your checkpoint, and the encoder/VAE under **VAE / Text Encoder**. Open **txt2img**, leave Negative prompt empty and Hires. fix off. Start at **1024×1024**, batch **1**, Euler:

| Model | Starting steps / CFG |
|---|---|
| 4.0 Default | 20 / 7 |
| 4.6 dev | 12 / 1 |

With 4.6 selected, **Width** and **Height** each run from 256 to 8192 in steps of 16 on both tabs. Use **3840 × 2160** for widescreen 4K or **4096 × 4096** for the largest square. An 8192-wide image can be at most 2048 pixels high. The widest supported shape is 6:1. [Official size limits](https://github.com/ideogram-oss/ideogram4.6#quick-start)

Example: `A bookshop at dusk, warm window light, with a sign reading "OPEN LATE".`

### Edit clothing or backgrounds with Ideogram 4.6 dev

1. Select the **4.6** checkpoint, open **img2img** and upload the photo you want to change. Leave the negative prompt empty.
2. Describe one change. Try “Make the sweater dark green. Keep the face and background the same.” Or try “Replace the background with a garden. Keep the person unchanged.”
3. Choose Width and Height or enable **Settings → Ideogram 4.6 editing → Match the first reference image size**. Apply settings and press **Generate**.

For extra references, enable **ImageStitch Integrated** and add the pictures in order. The original photo stays first. **Snapback** helps preserve unchanged areas when the output matches the original size.

#### Official editing settings

Selecting 4.6 applies **`V4_6_TURBO_12`**. If you changed settings, use these values.

| Setting | Recommended |
| --- | --- |
| Steps | **12** |
| Sampler | **Euler** |
| Scheduler | **Ideogram4Scheduler** |
| CFG | **1.0** (BasicGuider) |
| Mu | 1.25 |
| Std | 2.25 |
| Alpha | 0.25 |

Find Mu, Std and Alpha under **Settings → Ideogram 4.6 editing**. The denoising slider has no effect on 4.6 instruction edits. [How 4.0 differs](docs/IDEOGRAM4_LEGACY.md#using-an-existing-image-img2img)

[Ideogram inference guide](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md) · [ComfyUI editing workflow](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram_4_6_image_edit.json) · [SamplerScheduler for Forge Neo](https://github.com/mishrasiddharth08/Project-Invisible-SamplerScheduler-extension)

### Faster 4K output

For the shortest wait, leave **Magic Prompt** off. In **Settings**, search for **Ideogram 4.6 render mode**, choose **Fast output (1024 px + Lanczos)**, and apply settings. Then set Width and Height to your final size and press **Generate**. On our RTX 5090, 12 steps took **18 s at 3840 × 2160** and **20 s at 4096 × 4096**. A fresh server took **32.7 s** for UHD. A warm repeat took **4.3 s**, and the same prompt with a new seed took **3.7 s**. Forge draws a smaller image and enlarges it. Choose **Native** for finer detail. A **4-step native UHD** preview also worked without an adapter in **28 s**. Use **12 steps** for a final render, especially for lettering.

## Optional adapters and Magic Prompt

Compatible **image and Qwen conditioning LoRA/ordinary LoKr** use tags such as `<lora:local-name:0.7>`. Separate image/text adapters can be combined. Unsupported targets/decompositions fail clearly. [Adapter details](docs/IDEOGRAM4_AND_46_GUIDE.md#image-and-text-conditioning-adapters).

**Magic Prompt** is a separate local caption enhancer, off by default. Put `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` in `models/Lora`, with the [official configuration files](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/main/magic_prompt_lora) **`system_prompts.json`** and **`generation_config.json`** beside it. Use a complete encoder with vision and an unquantized generation head. Enable **Settings → Ideogram 4.6 Magic Prompt**, or use its native tag at weight **1**. No API key or automatic downloads. [Setup/restrictions](docs/IDEOGRAM4_AND_46_GUIDE.md#magic-prompt-assets-and-behavior).

## Memory and limits

Start small before 4K. **Settings → Ideogram 4.6 high resolution → VAE decode mode → Auto** selects memory-aware tiled decoding; tiles can change pixels. Offloading saves VRAM using RAM/transfers. Previews are estimates.

No masks/inpainting, native Hires. fix, negative conditioning or variation seeds. Support does not guarantee every conversion/GPU. See the [technical guide](docs/IDEOGRAM4_AND_46_GUIDE.md), [compatibility matrix](docs/QUANTIZATION.md) and [update safety](UPDATE_SAFETY.md). Keep a working backup.

## What worked on our RTX 5090

Ideogram 4.6 generated a native 3840 × 2160 image in **70 seconds** and a native 4096 × 4096 image in **3 min 40 s**. Both used 12 steps, the installed FlashAttention 2 kernel, an INT8 checkpoint and an INT8 text encoder. A 12-step native 3840 × 2160 edit took **3 min 31 s**. Clothing, background and two-reference edits passed at 512 × 512. BF16 generation, image and text-encoder LoRA/LoKr, and local Magic Prompt with BF16 or INT8 also passed. INT4 worked as a text encoder with Magic Prompt off. Other GPU models and several compressed formats still need testing. [Measurements and community comparisons](BENCHMARKS.md) · [Format-by-format results](docs/QUANTIZATION.md)

## Credits and licenses

[Apache 2.0 code](LICENSE), [component notices](NOTICE); separate model licenses apply. Thanks to [Ideogram](https://github.com/ideogram-oss/ideogram4.6), Forge Neo, ComfyUI, Qwen, FLUX.2 and Diffusers. Organization was inspired by [aoleg/forge-neo-ideogram](https://github.com/aoleg/forge-neo-ideogram); wording describes our implementation. Community thanks: [r/sdforall](https://www.reddit.com/r/sdforall/), [r/SECourses](https://www.reddit.com/r/SECourses/), [r/malcolmrey](https://www.reddit.com/r/malcolmrey/).

**Forge Neo 2.34**  Update this extension and restart Forge to restore its UI presets. Earlier Forge versions still use the original preset setup.
