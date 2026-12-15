"""Read ordered references from img2img and opted-in native ImageStitch.

No script process callbacks, reference caches, resizing or host model changes.
Unknown plugins' image attributes are deliberately not reference inputs.
"""
from pathlib import Path
import base64
import binascii
import re
from PIL import Image


def _native_script_path():
    from modules.paths_internal import extensions_builtin_dir
    return (Path(extensions_builtin_dir) / 'sd_forge_image_stitch/scripts/image_stitch.py').resolve()


def _image(value):
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, str):
        payload = value
        if value.startswith('data:'):
            prefix = re.match(r'^data:image/[A-Za-z0-9.+-]+;base64,', value)
            if prefix is None:
                raise ValueError('ImageStitch data URI must contain a base64 image')
            payload = value[prefix.end():]
        try:
            if not payload or not base64.b64decode(payload, validate=True):
                raise ValueError('empty image')
        except (ValueError, binascii.Error) as error:
            raise ValueError('ImageStitch accepts base64 image data only; URLs and filenames are unsupported') from error
        from modules.api.api import decode_base64_to_image
        try:
            result = decode_base64_to_image(value)
        except Exception as error:
            raise ValueError('ImageStitch reference must be a valid base64 image, not a filename or URL') from error
        if isinstance(result, Image.Image):
            return result
    raise ValueError('Ideogram references must be PIL images or native ImageStitch base64 images')


def collect_references46(p):
    """Return base img2img images, then explicitly enabled native gallery images.

    Forge's img2img API already decodes every init_images entry in request
    order. Each list here belongs to one prompt, never an image-output batch.
    """
    initial = getattr(p, 'init_images', None)
    if initial is None:
        initial = []
    if not isinstance(initial, (list, tuple)) or any(not isinstance(image, Image.Image) for image in initial):
        raise ValueError('Ideogram init_images must be an ordered list of decoded PIL images')
    result = list(initial)
    runner = getattr(p, 'scripts', None)
    candidates = [script for script in (getattr(runner, 'alwayson_scripts', None) or ())
                  if type(script).__name__ == 'ImageStitch']
    if not candidates:
        return result
    args = getattr(p, 'script_args', None) or ()
    if not isinstance(args, (list, tuple)):
        raise ValueError('ImageStitch script_args must be a list or tuple')
    active = []
    for script in candidates:
        start, end = getattr(script, 'args_from', None), getattr(script, 'args_to', None)
        if not isinstance(start, int) or isinstance(start, bool) or start < 0 or start >= len(args):
            continue  # No explicit native enable value, so no extra references.
        enabled = args[start]
        if enabled is False or enabled is None:
            continue
        if enabled is not True:
            raise ValueError('ImageStitch enable must be true or false')
        if end != start + 2 or end > len(args):
            raise ValueError('Enabled ImageStitch requires its native [enable, references] argument pair')
        if Path(getattr(script, 'filename', '')).resolve() != _native_script_path():
            raise ValueError('Only Forge built-in ImageStitch is supported for extra Ideogram references; third-party image sources are not enabled')
        active.append(args[start + 1])
    if len(active) > 1:
        raise ValueError('Multiple enabled ImageStitch instances are ambiguous')
    for gallery in active:
        if gallery is None:
            continue
        if not isinstance(gallery, (list, tuple)):
            raise ValueError('ImageStitch references must be an ordered gallery list')
        for entry in gallery:
            if isinstance(entry, (list, tuple)):
                if len(entry) != 2:
                    raise ValueError('ImageStitch gallery entries require an image and caption pair')
                entry = entry[0]
            result.append(_image(entry))
    return result
