"""Forge text generation and reference-guided instruction editing for Ideogram 4.6."""
from .contract import validate_request
from .generate import _resolve_seed, _save_images
from .preview import preview_cadence, publish_final, publish_frame
from .magic46_settings import resolve_magic46_request
from .paths import models_dirs
from pi_ideogram_lib.decode46 import mode as decode_mode
from pi_ideogram_lib.scheduler46 import SCHEDULER_LABEL, V4_6_TURBO_12
from .editing46 import edit_schedule, option


def generate46(p, checkpoint, additional_modules, get_pipeline):
    from modules import images as forge_images, shared
    from modules.processing import Processed

    from .references46 import collect_references46
    from pi_ideogram_lib.pipeline46 import check_sizes
    refs = collect_references46(p)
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

    from .speed46 import render_size, resize_references, finish_image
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
    p.sampler_name, p.scheduler = "Euler", SCHEDULER_LABEL
    schedule = edit_schedule(p, options, steps) if refs else V4_6_TURBO_12
    preset = "V4_6_TURBO_12" if schedule == V4_6_TURBO_12 and steps == schedule.num_steps else "Custom"
    count = p.batch_size * p.n_iter
    state = shared.state
    state.job_count = count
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
        finally:
            state.textinfo = None
        p.extra_generation_params["Magic Prompt adapter"] = adapter.name
        p.extra_generation_params["Magic Prompt caption"] = caption

    def progress(step, total):
        state.sampling_step, state.sampling_steps = step, total
        if state.interrupted or state.skipped:
            raise InterruptedError()

    cadence = preview_cadence(shared.opts)

    def preview(latents):
        nonlocal cadence
        completed = state.sampling_step + 1
        if cadence and cadence > 0 and completed < steps and completed % cadence == 0:
            try:
                frame = pipe.decode_preview(latents, preview_pixels=384)
                if frame is not None:
                    publish_frame(state, frame)
            except (ImportError, RuntimeError, AttributeError) as error:
                print(f"[Invisible-I4] Live preview unavailable ({error})")
                cadence = None

    images, seeds, infos = [], [], []
    with applied_adapters(pipe, image_adapters), applied_te_adapters(pipe, te_adapters):
        for index in range(count):
            if state.interrupted:
                break
            seed = (base_seed + index) % 2**32
            state.sampling_step, state.sampling_steps = 0, steps
            try:
                auto_size = match_size and not resized
                result, = pipe(caption, width=None if auto_size else work[0],
                               height=None if auto_size else work[1], num_steps=steps,
                               mu=schedule.mu, std=schedule.std, alpha=schedule.alpha,
                               snapback=restore_pixels and not resized,
                               raise_on_caption_issues=not warn_caption,
                               reference_images=[render_refs] if render_refs else None,
                               seed=seed, step_callback=progress, vae_decode_mode=vae_mode,
                               preview_callback=preview if cadence and cadence > 0 else None,
                               cancel_callback=lambda: state.interrupted or state.skipped)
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
            if refs:
                info += f", References: {len(refs)}, Snapback: {restore_pixels}"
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
            publish_final(state, result, steps)
            state.nextjob()
    return Processed(p, images, seed=seeds[0] if seeds else base_seed, info=infos[0] if infos else "",
                     all_prompts=[p.prompt] * len(images), all_seeds=seeds, infotexts=infos)
