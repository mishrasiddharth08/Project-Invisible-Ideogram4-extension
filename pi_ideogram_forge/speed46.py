"""Explicit lower-resolution 4.6 rendering followed by CPU Lanczos resizing.

Native is always the default. Width/height remain the requested output canvas;
this module returns separate working dimensions without changing the request.
"""
import math
from PIL import Image

MODE_KEY = 'pi_i46_render_mode'
AUTO_KEY = 'pi_i46_auto_performance'
NATIVE = 'Native'
FAST = 'Fast output (1024 px + Lanczos)'
MODES = (NATIVE, FAST)


def mode(request=None):
    try:
        from modules import shared
        value = (getattr(shared.opts, 'data', {}) or {}).get(MODE_KEY, NATIVE)
    except (ImportError, AttributeError):
        value = NATIVE
    value = (getattr(request, 'override_settings', None) or {}).get(MODE_KEY, value)
    if value not in MODES:
        raise ValueError(f'Ideogram 4.6 render mode must be {NATIVE!r} or {FAST!r}')
    return value


def _valid_output(width, height):
    return (256 <= min(width, height) and max(width, height) <= 8192
            and width % 16 == height % 16 == 0 and width * height <= 4096**2
            and max(width, height) <= 6 * min(width, height))


def _smaller_canvas(size, grid=16):
    """Find a nearby aspect-preserving grid; never enlarge either axis.

    A 6:1 canvas needs 1536x256: forcing its long edge to 1024 would violate
    the model's minimum side. Slight grid rounding is unavoidable for some
    aspect ratios, so compare neighboring pairs instead of stretching one axis.
    """
    width, height = size
    if max(size) <= 1024 or min(size) <= 256:
        return size
    scale = min(1.0, max(1024 / max(size), 256 / min(size)))
    if scale >= 1:
        return size
    ideal_w, ideal_h = width * scale, height * scale
    center_w, center_h = round(ideal_w / grid) * grid, round(ideal_h / grid) * grid
    candidates = []
    for w in range(center_w - 2 * grid, center_w + 3 * grid, grid):
        for h in range(center_h - 2 * grid, center_h + 3 * grid, grid):
            if not _valid_output(w, h) or w > width or h > height:
                continue
            aspect_error = abs(math.log((w * height) / (h * width)))
            scale_error = abs(math.log((w * h) / (ideal_w * ideal_h)))
            candidates.append((12 * aspect_error + scale_error, w * h, w, h))
    if not candidates:
        return size
    _, _, work_w, work_h = min(candidates)
    return work_w, work_h


def render_size(request):
    width, height = int(request.width), int(request.height)
    if (width, height) != (request.width, request.height) or not _valid_output(width, height):
        raise ValueError('Ideogram 4.6 output needs sides 256–8192 in multiples of 16, '
                         'at most 4096² pixels and aspect ratio at most 6:1')
    requested = width, height
    return requested if mode(request) == NATIVE else _smaller_canvas(requested)


def resize_references(refs, requested, work):
    """Shrink each reference independently; keep source aspect and identity.

    Reference and output canvases are independent in native 4.6 editing. Do
    not stretch a portrait to a landscape output or enlarge a small original.
    The existing pipeline remains responsible for its reference-grid checks.
    """
    refs = list(refs or [])
    if tuple(requested) == tuple(work):
        return refs
    result = []
    for image in refs:
        # Leave an already-invalid reference unchanged for normal validation;
        # the fast option must not silently upscale or crop it into acceptance.
        if min(image.size) < 256 or max(image.size) > 6 * min(image.size):
            result.append(image)
            continue
        target = _smaller_canvas(image.size, grid=32)
        result.append(image if target == image.size else image.resize(target, Image.Resampling.LANCZOS))
    return result


def finish_image(image, requested):
    requested = tuple(requested)
    return image if image.size == requested else image.resize(requested, Image.Resampling.LANCZOS)


def register_settings(shared, gr):
    if AUTO_KEY not in shared.opts.data_labels:
        auto = shared.OptionInfo(True, 'Automatic batch optimization (Ideogram 4.6)',
            section=('pi_i46_high_resolution', 'Ideogram 4.6 high resolution'))
        auto.category_id = 'sd'
        shared.opts.add_option(AUTO_KEY, auto.info(
            'Reuse matching prompts and reference inputs, keep weights on the GPU when memory allows, '
            'and follow Forge live preview settings. Keeps your chosen resolution and steps.'))
    if MODE_KEY in shared.opts.data_labels:
        return
    info = shared.OptionInfo(NATIVE, 'Ideogram 4.6 render mode', gr.Dropdown,
        {'choices': list(MODES)}, section=('pi_i46_high_resolution', 'Ideogram 4.6 high resolution'))
    info.category_id = 'sd'
    shared.opts.add_option(MODE_KEY, info.info(
        'Native generates every requested pixel. Fast output renders at about 1024 px, '
        'then enlarges with Lanczos: much faster, with less generated fine detail. '
        'Wide panoramas may need 1536 px to keep the minimum 256 px side.'))
