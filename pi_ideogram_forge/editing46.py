"""Apply the 4.6 recipe to native controls and expose optional edit settings."""
from dataclasses import replace
from functools import wraps
import math

from pi_ideogram_lib.scheduler46 import SCHEDULER_LABEL, V4_6_TURBO_12
from .dimensions46 import selected

CHECKPOINT = 'setting_sd_model_checkpoint'
FIELDS = ('steps', 'sampling', 'scheduler', 'cfg_scale')
CONTROLS = tuple(f'{tab}_{field}' for tab in ('txt2img', 'img2img') for field in FIELDS)
DEFAULTS = (V4_6_TURBO_12.num_steps, 'Euler', SCHEDULER_LABEL, 1.0)
PREFIX = 'pi_i46_edit_'


def register_settings(shared, gr):
    section = ('pi_i46_edit', 'Ideogram 4.6 editing')
    for field, default, label, help_text in (
        ('match_size', False, 'Match the first reference image size',
         'Output the original pixel dimensions, including off-grid sizes. Overrides Width and Height for edits.'),
        ('snapback', True, 'Snapback',
         'Restore unchanged pixels when the output and first reference have the same size. Turn off for subtle restyling.'),
        ('warn_caption', False, 'Warn on JSON caption issues',
         'Continue after a caption schema warning. Applies to 4.6 generation and editing.'),
    ):
        key = PREFIX + field
        if key not in shared.opts.data_labels:
            info = shared.OptionInfo(default, label, section=section)
            info.info(help_text)
            info.category_id = 'sd'
            shared.opts.add_option(key, info)
    for field, help_text in (
        ('mu', 'Base mean before adjustment for image size.'),
        ('std', 'Spread of the sampling schedule. Use a positive number.'),
        ('alpha', 'How strongly the image size adjusts the mean.'),
    ):
        key = PREFIX + field
        if key in shared.opts.data_labels:
            continue
        default = getattr(V4_6_TURBO_12, field)
        info = shared.OptionInfo(default, field.title(), gr.Number, section=section)
        info.info(f'{help_text} V4_6_TURBO_12 default is {default}.')
        info.category_id = 'sd'
        shared.opts.add_option(key, info)


def option(request, options, field, default):
    overrides = getattr(request, 'override_settings', None) or {}
    key = PREFIX + field
    value = overrides.get(key, options.get(key, default))
    if isinstance(default, bool) and not isinstance(value, bool):
        raise ValueError(f'{key} must be true or false')
    return value


def edit_schedule(request, options, steps):
    values = {}
    for field in ('mu', 'std', 'alpha'):
        raw = option(request, options, field, getattr(V4_6_TURBO_12, field))
        try:
            value = float(raw)
        except (ValueError, TypeError):
            raise ValueError(f'Enter a number for Ideogram 4.6 editing {field}.') from None
        if not math.isfinite(value) or (field == 'std' and value <= 0):
            raise ValueError(f'Invalid Ideogram 4.6 editing {field}. Use a finite number and positive Std.')
        values[field] = value
    return replace(V4_6_TURBO_12, num_steps=steps, **values)


def _updates(controls, values):
    import gradio as gr
    result = []
    for control, value in zip(controls, values):
        kwargs = {}
        # The native engine also works when SamplerScheduler is absent.
        if control.elem_id.endswith('_scheduler'):
            choices = control.choices
            if not any((c[1] if isinstance(c, (list, tuple)) else c) == SCHEDULER_LABEL
                       for c in choices):
                kwargs['choices'] = list(choices)
                if value == SCHEDULER_LABEL:
                    kwargs['choices'].append((SCHEDULER_LABEL, SCHEDULER_LABEL))
        result.append(gr.update(value=value, **kwargs))
    return result


def _bind_preset(fn, positions, controls):
    original = fn.fn

    @wraps(original)
    def on_preset_change(*args, **kwargs):
        result = original(*args, **kwargs)
        checkpoint = result[positions[CHECKPOINT]]
        name = checkpoint.get('value') if isinstance(checkpoint, dict) else checkpoint
        if not name or not selected(name):
            return result
        result = list(result)
        for key, update in zip(CONTROLS, _updates(controls, DEFAULTS * 2)):
            result[positions[key]] = update
        return result

    on_preset_change._i46_edit = True
    fn.fn = on_preset_change


def bind_preset_events(demo, _app):
    # Neo added hires fields between the native outputs. Match the components
    # by their actual IDs so either version applies everything in one response.
    for fn in demo.fns.values():
        if getattr(fn.fn, '_i46_edit', False) or len(fn.inputs) != 1:
            continue
        if getattr(fn.inputs[0], 'elem_id', None) != 'forge_ui_preset':
            continue
        positions = {getattr(c, 'elem_id', None): i for i, c in enumerate(fn.outputs)}
        if CHECKPOINT in positions and all(key in positions for key in CONTROLS):
            _bind_preset(fn, positions, [fn.outputs[positions[key]] for key in CONTROLS])


def install():
    from modules import script_callbacks
    import gradio as gr
    components = {}

    def capture(component, **kwargs):
        key = getattr(component, 'elem_id', None)
        if key not in (CHECKPOINT, *CONTROLS):
            return
        components[key] = component
        if len(components) != len(CONTROLS) + 1:
            return
        checkpoint = components[CHECKPOINT]
        controls = [components[k] for k in CONTROLS]
        components.clear()
        previous = gr.State(None)

        def edit_defaults(name, saved, *values):
            if selected(name):
                if values[2] != SCHEDULER_LABEL and values[6] != SCHEDULER_LABEL:
                    saved = values
                return [saved, *_updates(controls, DEFAULTS * 2)]
            if values[2] == SCHEDULER_LABEL or values[6] == SCHEDULER_LABEL:
                restored = saved or (20, 'Euler', 'Simple', 7.0) * 2
                updates = _updates(controls, restored)
                for offset in (0, 4):
                    if values[offset + 2] != SCHEDULER_LABEL:
                        updates[offset:offset + 4] = [gr.skip() for _ in FIELDS]
                return [None, *updates]
            return [None, *(gr.skip() for _ in controls)]

        checkpoint.input(edit_defaults, inputs=[checkpoint, previous, *controls],
                         outputs=[previous, *controls], queue=False, show_progress=False)

    script_callbacks.on_before_ui(components.clear)
    script_callbacks.on_after_component(capture)
    script_callbacks.on_app_started(bind_preset_events)
