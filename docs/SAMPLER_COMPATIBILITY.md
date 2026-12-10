# Sampler compatibility — 23 October 2026

This is not a claim that every Forge dropdown combination is supported.
The extension calls installed native implementations, never substitutes Euler,
and does not edit Forge or another extension. New upstream contracts must be
reviewed before enabling them.

## Running the preserved host checks

`tests/test_native_sampling.py` launches the original registry and pairing
checks in a separate Python process. It skips when no installed Forge host is
available. For a workspace checkout, set `IDEOGRAM4_TEST_FORGE_ROOT` to the
Forge installation directory, then run it with that installation's Python.
`IDEOGRAM46_TEST_EXTENSIONS` also supplies the host through its parent folder.
Only the child process initializes host options or registers the optional
sampler extension; ordinary test collection does neither. The detailed original
checks are retained in `tests/host_checks/native_sampling_checks.py`.

## Current validation

The installed registry contains 74 sampler labels and 25 scheduler labels.
32 sampler labels and 23 schedulers passed isolated checks. All 736 pairings
within that subset were attempted with a tiny nonlinear CPU BCHW denoiser:
714 completed with finite results; 22 were explicitly refused because DPM fast
owns its internal schedule and cannot honor a selected external scheduler.
These are numerical smoke tests, not full-weight image-quality validation.

Real Forge UI tests on RTX 5090 used Ideogram INT8 ConvRot, the matching
Qwen3-VL encoder, and Flux2 VAE at 768x768, seed 123456:

- iPNDM / SGM Uniform: txt2img, 20 steps, saved final image.
- Heun / Karras: txt2img, 20 steps, built-in Spectrum, saved final image.
- Euler / Simple: img2img, strength 0.45, 9 active steps, built-in Spectrum.
- DPM++ 2M SDE Heun / Automatic: txt2img, 20 steps, Spectrum off, saved image.

Real-weight validation subsequently found DPM++ 2M SDE Heun / Exponential
produces a blocked image without Spectrum and corrupt pixels with caching.
That pairing is now explicitly refused before loading weights, despite passing
the numerical smoke. Do not interpret numerical smoke counts as visual support.

Changing RGB previews and separate current/overall progress bars were observed.
These tests do not establish AMD, low-VRAM, other quantizations, or future-version
compatibility.

## Samplers in the smoke-tested subset

DPM++ 2M; DPM++ SDE; DPM++ 2M SDE; DPM++ 3M SDE; Euler a; Euler; ER SDE;
LCM; LMS; Heun; DPM2; Res Multistep; Kohaku LoNyu Yog; Restart;
Gradient Estimation; Res Multistep A; Euler A2; Refined Exponential Solver;
DPM++ 4M SDE; iPNDM; iPNDM V; DEIS; DDPM; Heun++2; DPM2 a; DPM fast;
DPM++ 2M SDE Heun; DPM++ 2M Sharp; RES 2S NC; RES 2M NC;
RES 2S NC Sharp; RES 2M NC Sharp.

Additional sampler labels require the corresponding independently installed
sampler extension. This release does not bundle or modify that extension.

## Limits and schedule semantics

- DDIM/PLMS sampler contracts, CFG++, UniPC, RES4LYF, bounded RF-only solvers,
  and other unverified contracts fail explicitly before weight loading.
- Align Your Steps and Turbo require unavailable model-specific attributes.
- DPM fast accepts Automatic only; it generates its own internal schedule.
- Automatic otherwise uses the official Ideogram logit-normal schedule.
- Other schedulers use installed native functions over the model's VE range.
  Bounded FlowMatch/Flux2 noise levels are converted to VE coordinates.
- Beta/DDIM schedules can change the actual step count. KL Optimal's positive
  endpoint receives an explicitly recorded terminal-zero step. Counters and
  saved metadata use the actual count.
- Temporary Gray adapters are removed after the first guided evaluation.
  A solver can have several evaluations per step. Guidance follows model time.
- Native Euler, Euler ancestral and iPNDM can use built-in Spectrum forecasts.
  Other solvers run exact model calls directly. Image details report how many calls used forecasts.
- LCM denotes the selected algorithm, not a claim that base Ideogram weights
  were consistency-distilled or will produce good images at very low steps.
