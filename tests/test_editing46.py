from types import SimpleNamespace

import pytest
from PIL import Image

from pi_ideogram_forge import editing46 as edit
from pi_ideogram_lib.pipeline46 import check_sizes


def test_official_edit_schedule_and_request_overrides():
    assert edit.DEFAULTS == (12, 'Euler', 'Ideogram4Scheduler', 1.0)
    request = SimpleNamespace(override_settings={})
    schedule = edit.edit_schedule(request, {}, 12)
    assert (schedule.mu, schedule.std, schedule.alpha) == (1.25, 2.25, 0.25)
    request.override_settings['pi_i46_edit_mu'] = 1.5
    custom = edit.edit_schedule(request, {'pi_i46_edit_mu': 1.0}, 8)
    assert (custom.mu, custom.num_steps) == (1.5, 8)
    assert schedule == edit.V4_6_TURBO_12
    for field, value in [('std', 0), ('mu', float('inf')), ('alpha', 'x')]:
        request.override_settings = {edit.PREFIX + field: value}
        with pytest.raises(ValueError):
            edit.edit_schedule(request, {}, 12)


def test_preset_targets_both_tabs_only_for_46(monkeypatch):
    names = ['txt2img_hr_steps', edit.CHECKPOINT, *reversed(edit.CONTROLS), 'img2img_width']
    outputs = [SimpleNamespace(elem_id=k, choices=[('Simple', 'Simple')]) for k in names]
    def original(model):
        return [dict(value=model if k == edit.CHECKPOINT else k) for k in names]
    fn = SimpleNamespace(fn=original, inputs=[SimpleNamespace(elem_id='forge_ui_preset')], outputs=outputs)
    monkeypatch.setattr(edit, 'selected', lambda name: name == '4.6')
    edit.bind_preset_events(SimpleNamespace(fns={1: fn}), None)
    assert fn.fn('4.0') == original('4.0')
    result = dict(zip(names, fn.fn('4.6')))
    assert [result[k]['value'] for k in edit.CONTROLS] == list(edit.DEFAULTS) * 2
    assert result['txt2img_hr_steps'] == {'value': 'txt2img_hr_steps'}
    assert result['img2img_width'] == {'value': 'img2img_width'}
    assert result['img2img_scheduler']['choices'][-1][1] == edit.SCHEDULER_LABEL


def test_auto_size_and_shared_reference_token_budget():
    assert check_sizes([[Image.new('RGB', (1000, 750))]]) == (992, 736)
    image = SimpleNamespace(size=(4096, 4096))
    with pytest.raises(ValueError, match='tokens'):
        check_sizes([[image, image]], width=512, height=512)
