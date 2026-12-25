# Project Invisible Accelerator for Forge Neo

Choose **Auto** on txt2img or img2img. When you switch between Ideogram 4 and 4.6, Forge uses the matching acceleration method. Both methods can change fine details. Choose **Exact** when you want the usual result without either method.

## Install

1. Close Forge Neo and update the [Project Invisible Ideogram extension](https://github.com/mishrasiddharth08/Project-Invisible-Ideogram4-extension/tree/main). Keep one copy of it.
2. [Download Accelerator as a ZIP](https://github.com/mishrasiddharth08/Project-Invisible-Ideogram4-extension/archive/refs/heads/accelerator.zip). Extract it and name the folder `project-invisible-accelerator`.
3. Put this folder **beside** the Ideogram folder in Forge's `extensions` directory. Check for `extensions/project-invisible-accelerator/scripts/pi_accelerator_ui.py`.
4. Restart Forge, refresh the page and choose **Auto** if you previously saved another setting.

This branch contains the standalone add-on. The main branch contains the Ideogram extension and its adapter. No extra model download is required for acceleration.

## What to expect

| Model | Auto setting | When it helps |
|---|---|---|
| Ideogram 4 | PRICE | Choose Euler and Automatic. The first image runs twice internally to calibrate and returns the regular image. Keep the prompt and settings and change the seed to benefit from later runs. |
| Ideogram 4.6 | Forge's built-in Spectrum | Starts immediately for generation and reference edits. No PRICE calibration is needed. |

For a single Ideogram 4 image, **Exact** avoids the extra pass. A change to the prompt, reference, resolution, steps, guidance or adapters can require a fresh calibration. Reloading the model clears saved calibrations.

**Off** hands control back to Forge, so a manually enabled Spectrum can still run. **Calibrate PRICE** and **PRICE** are manual controls. For those, turn Spectrum off first. Auto selects one method at a time and leaves the saved Spectrum controls unchanged. Unsupported PRICE requests fall back to normal generation with an explanation.

[Release notes and test limits](CHANGELOG.md) · [Report a problem](https://github.com/mishrasiddharth08/Project-Invisible-Ideogram4-extension/issues)

## Credits

Thanks to [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo), the Spectrum contributors and the [PRICE authors](https://github.com/Westlake-AGI-Lab/PRICE). This community extension adapts the [PRICE method](https://arxiv.org/abs/2612.33015) to Ideogram. It uses one matched pair of calibration runs for each setup. See [Apache 2.0](LICENSE) and [NOTICE](NOTICE).

**Topics** · Forge Neo · Stable Diffusion WebUI · Ideogram 4 · Ideogram 4.6 · PRICE · Spectrum · diffusion acceleration · txt2img · img2img

