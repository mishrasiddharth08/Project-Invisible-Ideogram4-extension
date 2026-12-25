"""Use Forge's progress counters, live preview settings and image transport."""
import re


def batch_position(state, has_input, outputs):
    """Forge calls the extension separately for each uploaded or folder image."""
    # process_batch supplies this ordinal even if it skipped an unreadable file.
    # Its original job_count counts iterations, while we run each variation serially.
    match = re.fullmatch(r'(\d+) out of (\d+)', getattr(state, 'job', '') or '') if has_input else None
    if match:
        source, total = map(int, match.groups())
        if 1 <= source <= total:
            return (source - 1) * outputs, total * outputs
    # A caller can own a larger batch without providing file ordinals.
    jobs = getattr(state, 'job_count', 0)
    if has_input and jobs > outputs:
        offset = getattr(state, 'job_no', 0)
        return offset, max(jobs, offset + outputs)
    return 0, outputs

def preview_cadence(options, steps=None):
    """Return None for disabled previews, -1 for completed images, or a stride."""
    if not getattr(options, 'live_previews_enable', True):
        return None
    if steps and getattr(options, 'use_live_previews_percent', False):
        fraction = float(options.show_progress_every_n_percent)
        return -1 if fraction > .95 else max(1, round(steps * fraction))
    every = int(getattr(options, 'show_progress_every_n_steps', 1) or 0)
    return -1 if every < 0 else max(1, every)


def _publish(state, image):
    """Use Forge's image assignment contract when this host exposes it."""
    assign = getattr(state, 'assign_current_image', None)
    if callable(assign):
        assign(image)
        return
    state.current_image = image
    state.id_live_preview = int(getattr(state, 'id_live_preview', 0)) + 1


def publish_start(state, width, height, source=None):
    """A lightweight display-only canvas; never passed to the sampler."""
    from PIL import Image, ImageOps
    state.sampling_step = 0
    if source is not None:
        # Never thumbnail the user's actual edit input in place.
        image = ImageOps.contain(source, (512, 512), Image.Resampling.BILINEAR)
        _publish(state, image.convert('RGB'))
        return
    scale = 256 / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    gradient = Image.linear_gradient('L').resize(size)
    _publish(state, ImageOps.colorize(gradient, '#202938', '#b7c9dc'))


def publish_frame(state, image):
    """Publish an intermediate frame without changing sampling progress."""
    _publish(state, image)


def publish_final(state, image, steps):
    state.sampling_step = int(steps)
    _publish(state, image)
