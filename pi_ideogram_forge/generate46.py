"""Forge text generation and reference-guided instruction editing for Ideogram 4.6."""
import logging

from .contract import validate_request, validate_native_spectrum
from .generate import _resolve_seed, _save_images
from .preview import batch_position, preview_cadence, publish_final, publish_frame, publish_start
from .magic46_settings import resolve_magic46_request
from .paths import models_dirs
from pi_ideogram_lib.decode46 import mode as decode_mode
from pi_ideogram_lib.scheduler46 import SCHEDULER_LABEL, V4_6_TURBO_12
from .editing46 import edit_schedule, option


def generate46(p, checkpoint, additional_modules, get_pipeline, *, runner=None):
    from modules import shared

    previous = shared.state.textinfo
    original_choice = (getattr(p, 'sampler_name', None), getattr(p, 'scheduler', None))
    try:
        from pi_ideogram_lib.acceleration import spectrum_for
        spectrum = spectrum_for(p, 'ideogram46', validate_native_spectrum(runner, p))
        return _generate46(p, checkpoint, additional_modules, get_pipeline, spectrum)
    finally:
        shared.state.textinfo = previous
        if ' out of ' in (getattr(shared.state, 'job', '') or ''):
            p.sampler_name, p.scheduler = original_choice


def _generate46(p, checkpoint, additional_modules, get_pipeline, spectrum):
    from modules import images as forge_images, shared
    from modules.processing import Processed

    from .references46 import collect_references46
    from pi_ideogram_lib.pipeline46 import check_sizes
    refs = collect_references46(p)
    state = shared.state
    count = p.batch_size * p.n_iter
    if count <= 0:
        raise ValueError("Choose at least one image and one batch.")
    initial = getattr(p, 'init_images', None)
    offset, jobs = batch_position(state, bool(initial), count)
    # Forge process_batch repeats one PIL object for every batch slot. It is
    # one reference, followed by any independent ImageStitch references.
    if (initial and len(initial) == p.batch_size > 1 and
            all(image is initial[0] for image in initial) and
            ' out of ' in (getattr(state, 'job', '') or '')):
        refs = refs[:1] + refs[len(initial):]
    options = shared.opts.data
    match_size = bool(refs and option(p, options, 'match_size', False))
    snapback = option(p, options, 'snapback', True)
    warn_caption = option(p, options, 'warn_caption', False)
    if match_size:
        p.width, p.height = check_sizes([refs])
    elif refs:
        check_sizes([refs], width=p.width, height=p.height)
    validate_request(p, version46=True)
    if any(getattr(p, name, None) is not None for name in ("image_mask", "mask", "mask_for_overlay", "latent_mask")):
        raise ValueError("Use the img2img tab for Ideogram 4.6 instruction editing. Masks are unsupported.")
    from .adapters46 import applied_adapters, parse_image_adapters
    from .te_adapters46 import applied_te_adapters, parse_te_adapters
    roots = models_dirs()
    prompt, image_adapters = parse_image_adapters(p.prompt, roots)
    prompt, te_adapters = parse_te_adapters(prompt, roots)
    if (image_adapters or te_adapters) and not prompt.strip():
        raise ValueError("Write a prompt alongside the adapter tags.")
    adapter, caption = resolve_magic46_request(p, roots, prompt=prompt)
    vae_mode = decode_mode(p)

    from .speed46 import AUTO_KEY, render_size, resize_references, finish_image
    automatic = (getattr(p, 'override_settings', None) or {}).get(AUTO_KEY, options.get(AUTO_KEY, True))
    requested = refs[0].size if match_size else (p.width, p.height)
    work = render_size(p)
    resized = work != (p.width, p.height)
    if match_size:
        p.width, p.height = requested
    render_refs = resize_references(refs, requested, work) if resized else refs
    restore_pixels = bool(snapback and refs and requested == refs[0].size)
    base_seed = _resolve_seed(p)
    p.sd_model_name = checkpoint.stem
    # Forge's step control also works with the model's resolution-aware schedule.
    steps = int(getattr(p, "steps", V4_6_TURBO_12.num_steps))
    if not 1 <= steps <= 1000:
        raise ValueError("Set Ideogram 4.6 steps between 1 and 1000. The recommended value is 12.")
    p.steps, p.cfg_scale = steps, 1.0
    from pi_ideogram_lib.acceleration import invoke, metadata
    profile = dict(sampler=getattr(p, 'sampler_name', None), scheduler=getattr(p, 'scheduler', None),
                   adapters=[*image_adapters, *te_adapters], dynamic=bool(adapter))
    p.sampler_name, p.scheduler = "Euler", SCHEDULER_LABEL
    schedule = edit_schedule(p, options, steps) if refs else V4_6_TURBO_12
    preset = "V4_6_TURBO_12" if schedule == V4_6_TURBO_12 and steps == schedule.num_steps else "Custom"
    state.job_count = jobs
    state.job_no = offset
    state.sampling_step, state.sampling_steps = 0, steps
    state.current_latent = None
    cadence = preview_cadence(shared.opts, steps)
    source = refs[0] if refs else None

    def start_image(index):
        state.sampling_step = 0
        state.textinfo = f"Image {offset + index + 1}/{jobs}" if jobs > 1 else None
        if cadence and cadence > 0:
            publish_start(state, *requested, source=source)

    start_image(0)
    pipe = get_pipeline(checkpoint, want_uncond=False, additional_modules=additional_modules, version46=True)
    mode = "reference edit" if refs else "text-to-image"
    print(f"[Invisible-I4] Ideogram 4.6 {mode}, {steps} steps, CFG-free, {checkpoint.name}")
    if adapter:
        from pi_ideogram_lib.magic46 import expand
        def report_phase(message):
            state.textinfo = message
            print(f"[Invisible-I4] {message}")
        try:
            caption = expand(caption, refs, pipe, adapter, width=requested[0], height=requested[1],
                             seed=42 if refs else base_seed, max_new_tokens=8192 if refs else 4096,
                             phase_cb=report_phase,
                             cancel_cb=lambda: state.interrupted or state.skipped)
        except InterruptedError:
            if not (state.interrupted or state.skipped):
                raise
            if state.skipped and not state.interrupted:
                # The caption is shared by this source's variations.
                state.skipped = False
                for _ in range(count):
                    state.nextjob()
            return Processed(p, [], seed=base_seed, info="", all_prompts=[], all_seeds=[], infotexts=[])
        finally:
            state.textinfo = None
        p.extra_generation_params["Magic Prompt adapter"] = adapter.name
        p.extra_generation_params["Magic Prompt caption"] = caption

    def progress(step, total):
        # The last solver callback precedes VAE decode, resizing and Snapback.
        # Reserve that tick for the actual finished image.
        state.sampling_step = min(step, total - 1)
        if state.interrupted or state.skipped:
            raise InterruptedError()

    def preview(latents):
        nonlocal preview_failed
        if preview_failed:
            return
        try:
            frame = pipe.decode_preview(latents, preview_pixels=384)
            if frame is not None:
                publish_frame(state, frame)
        except (ImportError, RuntimeError, AttributeError, ValueError, OSError) as error:
            logging.getLogger(__name__).warning("Ideogram 4.6 preview unavailable: %s", error)
            preview_failed = True

    images, seeds, infos = [], [], []
    # Private to this request. Every variation has the same references,
    # prompt, adapters and dimensions. Only noise and sampling state differ.
    prepared = {} if automatic and count > 1 else None
    with applied_adapters(pipe, image_adapters, reuse_text=automatic), applied_te_adapters(pipe, te_adapters):
        for index in range(count):
            if state.interrupted or getattr(state, 'stopping_generation', False):
                break
            if state.skipped:
                state.skipped = False
                state.nextjob()
                continue
            seed = (base_seed + index) % 2**32
            cadence = preview_cadence(shared.opts, steps)
            preview_failed = False
            if index:
                start_image(index)
            elif adapter and jobs > 1:
                state.textinfo = f"Image {offset + 1}/{jobs}"
            try:
                auto_size = match_size and not resized
                result, = invoke(p, pipe, 'ideogram46', profile, caption, width=None if auto_size else work[0],
                               height=None if auto_size else work[1], num_steps=steps,
                               mu=schedule.mu, std=schedule.std, alpha=schedule.alpha,
                               snapback=restore_pixels and not resized,
                               raise_on_caption_issues=not warn_caption,
                               reference_images=[render_refs] if render_refs else None,
                               auto_memory=automatic, _variation_inputs=prepared,
                               native_spectrum=spectrum,
                               seed=seed, step_callback=progress, vae_decode_mode=vae_mode,
                               preview_callback=preview if cadence and cadence > 0 else None,
                               preview_interval=cadence,
                               cancel_callback=lambda: state.interrupted or state.skipped)
                if state.skipped or state.interrupted:
                    raise InterruptedError()
            except InterruptedError:
                if state.interrupted:
                    break
                if not state.skipped:
                    raise
                state.skipped = False
                state.nextjob()
                continue
            info = (f"{p.prompt}\nSteps: {steps}, Sampler: Euler, Schedule type: {p.scheduler}, "
                    f"CFG scale: 1, Seed: {seed}, Size: {requested[0]}x{requested[1]}, "
                    f"Model: {checkpoint.stem}, Ideogram 4.6 mode: {mode}, "
                    f"Ideogram preset: {preset}, Mu: {schedule.mu}, Std: {schedule.std}, Alpha: {schedule.alpha}, "
                    f"Text encoder: {pipe.te_path.name}, VAE: {pipe.vae_path.name}, "
                    f"VAE decode: {pipe._vae_decode_mode}, Prompt cache hit: {pipe._prompt_feature_cache_hit}, "
                    f"Denoising seconds: {pipe._denoise_seconds:.3f}")
            info += metadata(p)
            if refs:
                info += f", References: {len(refs)}, Snapback: {restore_pixels}"
                if getattr(pipe, '_tiled_reference', False):
                    info += ", Reference encoding: Forge tiled"
            if automatic:
                info += f", Reused batch inputs: {pipe._variation_hit}, GPU residency: {pipe._resident46}"
            if spectrum is not None:
                stats = pipe._native_spectrum_stats
                summary = f"{stats['real_calls']} real / {stats['forecast_calls']} forecast"
                info += f", Spectrum: {summary}" + ''.join(f", spec_{k}: {v}" for k, v in spectrum.items())
                p.extra_generation_params.update({'Spectrum': summary, **{'spec_' + k: v for k, v in spectrum.items()}})
                logging.getLogger(__name__).info("Ideogram 4.6 Forge Spectrum %s", summary)
            if resized:
                result = finish_image(result, requested)
                if restore_pixels:
                    from pi_ideogram_lib.snapback46 import diff_snapback
                    result = diff_snapback(result, refs[0])
                info += f", Render size: {work[0]}x{work[1]}, Output resize: Lanczos"
            if adapter:
                import json
                info += f", Magic Prompt adapter: {adapter.name}, Magic Prompt caption: {json.dumps(caption, ensure_ascii=False)}"
            images.append(result)
            seeds.append(seed)
            infos.append(info)
            _save_images(p, [result], [seed], [p.prompt], [info], shared=shared, forge_images=forge_images)
            if preview_cadence(shared.opts, steps) is not None:
                publish_final(state, result, steps)
            state.nextjob()
    return Processed(p, images, seed=seeds[0] if seeds else base_seed, info=infos[0] if infos else "",
                     all_prompts=[p.prompt] * len(images), all_seeds=seeds, infotexts=infos)
