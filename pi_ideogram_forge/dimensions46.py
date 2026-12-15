"""Family-scoped native width/height controls; no Forge component mutation.

H3 already owns dimension events in installations that include it. A guarded
adapter extends only its audited external-family policy, so two asynchronous
checkpoint handlers never race to overwrite the same sliders. Other H3/FLUX3
policies are delegated intact. No installed source files are changed.
"""
import functools
import importlib
import inspect
import sys

PROFILE = 'ideogram46'
_HOST_BOUNDS = 'ideogram46_host_bounds'
_components = {}
_bound = set()
_ui_ready = False
_installed = False


def selected(checkpoint):
    from .selection import _resolve_ci_for_name
    from pi_ideogram_lib.detect import is_ideogram46_checkpoint
    if not checkpoint:
        # Forge creates its dropdown empty. Its separate page-load callback
        # fills it from the active UI preset after slider events can run.
        from modules import shared
        opts = shared.opts
        preset = getattr(opts, 'forge_preset', '')
        models = getattr(opts, 'forge_preset_models', None)
        if isinstance(models, dict):
            checkpoint = models.get(preset, {}).get('checkpoint')
        else:
            checkpoint = getattr(opts, f'forge_checkpoint_{preset}', None)
        checkpoint = checkpoint or getattr(opts, 'sd_model_checkpoint', None)
    info = _resolve_ci_for_name(checkpoint)
    if info is None:
        # A page load also starts Forge's checkpoint refresh. Its scanner clears
        # both registries, then repopulates them under this lock. A missing entry
        # during that interval must not switch both sliders back to 2048.
        from modules import sd_models
        lock = getattr(sd_models, 'checkpoints_lock', None)
        if lock is not None:
            with lock:
                info = _resolve_ci_for_name(checkpoint)
    return bool(info and is_ideogram46_checkpoint(getattr(info, 'filename', None)))


def _active_updates(values):
    updates = []
    for value in values:
        update = dict(minimum=256, maximum=8192, step=16)
        # Valid existing sizes remain untouched. Correct only an axis that
        # cannot be represented by this model's native 16-pixel grid.
        if not 256 <= value <= 8192 or value % 16:
            update['value'] = max(256, min(8192, round(value / 16) * 16))
        updates.append(update)
    return updates


def updates(active, saved, values, defaults):
    """Standalone transitions preserve current values when restoring bounds."""
    saved = dict(saved or {})
    defaults = saved.get(_HOST_BOUNDS, defaults)
    if active:
        return {**saved, 'active': True}, _active_updates(values)
    if not saved.get('active'):
        return {**saved, 'active': False}, [{}, {}]
    restored = []
    for config, value in zip(defaults, values):
        update = dict(config)
        if not config['minimum'] <= value <= config['maximum']:
            update['value'] = min(config['maximum'], max(config['minimum'], value))
        restored.append(update)
    return {**saved, 'active': False}, restored


def cooperate_with_h3(module, detector=selected):
    """Return False for an unknown sibling API; never guess or replace it."""
    if getattr(module, '_ideogram46_policy', False):
        return True
    if (list(inspect.signature(module.update).parameters) !=
            ['active_h3', 'external', 'saved', 'values', 'defaults', 'h3_update']
            or list(inspect.signature(module.external_profile).parameters) != ['checkpoint_name']):
        return False
    original_profile, original_update = module.external_profile, module.update

    @functools.wraps(original_profile)
    def external_profile(checkpoint_name):
        if detector(checkpoint_name):
            return PROFILE
        return original_profile(checkpoint_name)

    @functools.wraps(original_update)
    def audited_update(active_h3, external, saved, values, defaults, h3_update):
        host = {_HOST_BOUNDS: saved[_HOST_BOUNDS]} if saved and _HOST_BOUNDS in saved else {}
        defaults = host.get(_HOST_BOUNDS, defaults)
        if external != PROFILE or active_h3:
            state, out = original_update(active_h3, external, saved, values, defaults, h3_update)
            if (saved or {}).get('external') == PROFILE and external and not active_h3:
                # The sibling restores host bounds before applying FLUX3's
                # larger maximum. Preserve a value valid in that final policy.
                out = [dict(item) for item in out]
                for item, value, default in zip(out, values, defaults):
                    low = item.get('minimum', default['minimum'])
                    high = item.get('maximum', default['maximum'])
                    step = item.get('step', default['step'])
                    if low <= value <= high and (value - low) % step == 0:
                        item.pop('value', None)
            return {**state, **host}, out
        state, _ = original_update(False, None, saved, values, defaults, h3_update)
        state['external'] = PROFILE
        # Do not use H3's restoration values when entering I46: a current
        # valid 4K/portrait size must not silently revert to an older size.
        return {**state, **host}, _active_updates(values)

    module.external_profile, module.update = external_profile, audited_update
    module._ideogram46_policy = True
    return True


def _bind():
    import gradio as gr
    root = gr.context.Context.root_block
    if root is None:
        return
    sibling = sys.modules.get('pi_h3_image.ui')
    if sibling is not None and getattr(sibling, 'PANELS', None):
        try:
            policy = importlib.import_module('pi_h3_image.audited_dimensions')
            if not cooperate_with_h3(policy):
                print('[Invisible-I46] Unknown H3 dimension API; native slider override disabled. '
                      'Generate still validates all I46 dimensions.')
            else:
                _bound.update(('txt2img', 'img2img'))
        except (ImportError, AttributeError, TypeError, ValueError) as error:
            print(f'[Invisible-I46] H3 slider coordination unavailable: {error}; no overlapping handlers installed')
        return
    checkpoint = _components.get('setting_sd_model_checkpoint')
    if checkpoint is None:
        return
    for tab in ('txt2img', 'img2img'):
        if tab in _bound:
            continue
        sliders = [_components.get(f'{tab}_{side}') for side in ('width', 'height')]
        if any(slider is None for slider in sliders):
            continue
        defaults = [{key: getattr(slider, key) for key in ('minimum', 'maximum', 'step')}
                    for slider in sliders]
        state = gr.State({'active': False})
        def dimensions_update(checkpoint_name, saved, width, height, defaults=defaults):
            saved, out = updates(selected(checkpoint_name), saved, (width, height), defaults)
            return [saved] + [gr.update(**item) for item in out]
        inputs = [checkpoint, state, *sliders]
        outputs = [state, *sliders]
        checkpoint.change(dimensions_update, inputs=inputs, outputs=outputs,
                          queue=False, show_progress=False)
        root.load(dimensions_update, inputs=inputs, outputs=outputs,
                  queue=False, show_progress=False)
        _bound.add(tab)


def capture(component, **kwargs):
    element = getattr(component, 'elem_id', None)
    if element == 'setting_sd_model_checkpoint' or element in {
            f'{tab}_{side}' for tab in ('txt2img', 'img2img') for side in ('width', 'height')}:
        _components[element] = component
        if _ui_ready:
            _bind()


def ready():
    global _ui_ready
    _ui_ready = True
    _bind()
    return []


def reset():
    global _ui_ready
    _components.clear()
    _bound.clear()
    _ui_ready = False


def initial_dimensions(demo, app):
    """Set the first browser render after Forge has applied ui-config.json."""
    import gradio as gr
    active = selected(None)
    rendered = {entry['id']: entry['props'] for entry in demo.config['components']}
    for fn in demo.fns.values():
        if getattr(fn.fn, '__name__', '') != 'dimensions_update' or len(fn.outputs) != 3:
            continue
        owner = fn.fn.__module__
        if owner != __name__ and (owner != 'pi_h3_image.ui' or
                not getattr(sys.modules.get('pi_h3_image.audited_dimensions'), '_ideogram46_policy', False)):
            continue
        state, width, height = fn.outputs
        tab = (getattr(width, 'elem_id', '') or '').removesuffix('_width')
        if tab not in ('txt2img', 'img2img') or height.elem_id != f'{tab}_height':
            continue
        if not isinstance(state, gr.State) or _HOST_BOUNDS in (state.value or {}):
            continue  # load and checkpoint-change share this session state
        props = [rendered[item._id] for item in (width, height)]
        defaults = [{key: item[key] for key in ('minimum', 'maximum', 'step')} for item in props]
        initial = dict(state.value or {})
        initial[_HOST_BOUNDS] = defaults
        if active:
            if owner == __name__:
                initial['active'] = True
            else:
                initial['external'] = PROFILE
            for item, update in zip(props, _active_updates([item['value'] for item in props])):
                item.update(update)
        state.value = initial


def install():
    global _installed
    if _installed:
        return
    from modules import script_callbacks
    script_callbacks.on_before_ui(reset)
    script_callbacks.on_after_component(capture)
    script_callbacks.on_ui_tabs(ready)
    script_callbacks.on_app_started(initial_dimensions)
    _installed = True
