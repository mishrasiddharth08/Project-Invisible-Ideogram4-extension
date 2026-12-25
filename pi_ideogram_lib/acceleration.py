"""Optional, versioned handoff. Do not import or require another extension."""
import sys


def spectrum_for(p, name, manual):
    """Only the Auto and Exact modes override Forge, for this image request."""
    api = sys.modules.get('pi_accelerator.api')
    if getattr(api, 'PROTOCOL', None) != 1 or not hasattr(api, 'spectrum_for'):
        return manual
    return api.spectrum_for(p, name, manual)


def invoke(p, pipe, name, extras, prompt, **kwargs):
    api = sys.modules.get('pi_accelerator.api')
    if api is None or getattr(api, 'PROTOCOL', None) != 1:
        return pipe(prompt, **kwargs)
    return api.invoke(p, pipe, name, extras, prompt, **kwargs)


def metadata(p):
    value = (getattr(p, 'extra_generation_params', None) or {}).get('PI Accelerator')
    return f', PI Accelerator: {value}' if value else ''

