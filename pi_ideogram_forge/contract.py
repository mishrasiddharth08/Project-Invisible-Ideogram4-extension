"""Explicit limits of the current version-bound Ideogram compatibility route."""
CAPABILITIES = {
    'contract_version': 1,
    'route': 'version-bound Forge compatibility adapter',
    'tasks': ('txt2img', 'experimental-img2img'),
    'representation': '32-channel Flux2 latents, 2x2 packed to 128 channels',
    'prediction': 'flow velocity; native Forge sampler/scheduler handoff',
    'unsupported': ('inpainting', 'outpainting', 'reference editing', 'hires fix',
                    'negative text conditioning', 'variation seeds', 'prompt arrays'),
}


def normalize_ui_sampler(p):
    """Compatibility no-op: sampler and scheduler intent must pass through."""
    return None


def validate_request(p, *, version46=False):
    """Reject unsupported intent before loading weights; never silently ignore it."""
    for name in ('prompt', 'negative_prompt', 'seed', 'subseed'):
        if isinstance(getattr(p, name, None), (list, tuple)):
            raise ValueError(f'Ideogram compatibility mode does not support {name} arrays. Submit separate requests.')
    if str(getattr(p, 'negative_prompt', '') or '').strip():
        if version46:
            raise ValueError('Clear Negative prompt for Ideogram 4.6. It takes one positive instruction.')
        raise ValueError('Ideogram uses image-only unconditional guidance; negative text conditioning is unsupported. Clear Negative prompt.')
    if getattr(p, 'enable_hr', False):
        raise ValueError('Native Hires fix is unsupported by this Ideogram compatibility route.')
    if float(getattr(p, 'subseed_strength', 0) or 0) != 0:
        raise ValueError('Variation seeds are unsupported by this Ideogram compatibility route.')
    for name in ('width', 'height'):
        value = int(getattr(p, name, 1024))
        limit = 8192 if version46 else 2048
        if not 256 <= value <= limit or value % 16:
            raise ValueError(f'Ideogram {name} must be 256–{limit} and divisible by 16; received {value}.')
    if version46 and (p.width * p.height > 4096**2 or max(p.width, p.height) > 6 * min(p.width, p.height)):
        raise ValueError('Ideogram 4.6 supports up to 4096² pixels and a 6:1 aspect ratio.')


def validate_native_spectrum(runner, p):
    """Read and validate the installed Spectrum script's native arguments."""
    from pi_ideogram_forge.spectrum_settings import read_native_spectrum
    return read_native_spectrum(runner, p)
