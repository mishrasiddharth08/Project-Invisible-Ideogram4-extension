from pathlib import Path
import importlib.util
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch
import ast
import importlib
import types

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_ideogram_forge import dimensions46 as policy
from pi_ideogram_forge.contract import validate_request

DEFAULTS = [dict(minimum=64, maximum=2048, step=8)] * 2


def test_display_label_resolution_when_forge_rebuilds_aliases(monkeypatch):
    from pi_ideogram_forge.selection import _resolve_ci_for_name
    label = 'Ideogram4 — ideogram_4.6_int8_convrot'
    model = SimpleNamespace(filename='models/ideogram_4.6_int8_convrot.safetensors')
    registry = {label: model}
    monkeypatch.setitem(sys.modules, 'modules', SimpleNamespace(
        sd_models=SimpleNamespace(checkpoint_aliases={}, checkpoints_list=registry)))
    assert _resolve_ci_for_name(label) is model
    registry.clear()
    registry['raw path'] = model
    assert _resolve_ci_for_name(label) is model
    registry['another path'] = SimpleNamespace(filename='other/ideogram_4.6_int8_convrot.safetensors')
    assert _resolve_ci_for_name(label) is None
    assert _resolve_ci_for_name('Ideogram4 — ideogram_4.6_int8') is None


def test_page_load_waits_for_checkpoint_scan_before_restoring_sliders(monkeypatch):
    from contextlib import contextmanager
    label = 'Ideogram4 — portrait'
    registry = {}

    @contextmanager
    def scan_lock():
        # Forge releases its scan lock with stock names registered. The display
        # alias can still be pending when the page-load event resumes.
        registry['art/portrait.safetensors'] = SimpleNamespace(filename='art/portrait.safetensors')
        yield

    monkeypatch.setitem(sys.modules, 'modules', SimpleNamespace(sd_models=SimpleNamespace(
        checkpoints_list=registry, checkpoint_aliases={}, checkpoints_lock=scan_lock())))
    with patch('pi_ideogram_lib.detect.is_ideogram46_checkpoint', return_value=True) as detect:
        assert policy.selected(label)
        detect.assert_called_once_with('art/portrait.safetensors')


def test_family_bounds_and_preserve_valid_size_without_coupling():
    saved, out = policy.updates(True, {}, (8192, 2048), DEFAULTS)
    assert out == [dict(minimum=256, maximum=8192, step=16)] * 2
    _, changed = policy.updates(True, saved, (4096, 4096), DEFAULTS)
    assert all('value' not in item for item in changed)
    _, restored = policy.updates(False, saved, (1536, 1024), DEFAULTS)
    assert restored == DEFAULTS
    _, outside = policy.updates(False, saved, (8192, 2048), DEFAULTS)
    assert outside[0]['value'] == 2048
    assert 'value' not in outside[1]
    _, untouched = policy.updates(False, {}, (1024, 1536), DEFAULTS)
    assert untouched == [{}, {}]


@pytest.mark.parametrize('size', [(8192, 8192), (8192, 256), (4112, 4096), (1008, 255)])
def test_generate_rejects_joint_limits_without_resizing(size):
    p = SimpleNamespace(width=size[0], height=size[1], batch_size=1, n_iter=1,
                        enable_hr=False, tiling=False, restore_faces=False,
                        sampler_name='Euler', steps=12)
    with pytest.raises((RuntimeError, ValueError)):
        validate_request(p, version46=True)
    assert (p.width, p.height) == size


@pytest.mark.parametrize('size', [(8192, 2048), (4096, 4096), (256, 1536), (1536, 256)])
def test_generate_accepts_boundaries_without_resizing(size):
    p = SimpleNamespace(width=size[0], height=size[1])
    validate_request(p, version46=True)
    assert (p.width, p.height) == size


def test_selection_uses_renamed_header_not_filename(tmp_path):
    import torch
    from safetensors.torch import save_file
    renamed = tmp_path / 'renamed-art-model.safetensors'
    misleading = tmp_path / 'ideogram4.6.safetensors'
    save_file({'embed_image_indicator.weight': torch.zeros(2, 1),
               'ref_latent_proj.weight': torch.zeros(1, 512),
               'reference_latent_indicator.weight': torch.zeros(2, 1)}, str(renamed))
    save_file({'unrelated.weight': torch.zeros(1)}, str(misleading))
    with patch('pi_ideogram_forge.selection._resolve_ci_for_name', side_effect=lambda name: SimpleNamespace(filename=name)):
        assert policy.selected(str(renamed))
        assert not policy.selected(str(misleading))


def test_empty_startup_dropdown_uses_same_checkpoint_as_forge_preset(monkeypatch):
    opts = SimpleNamespace(forge_preset='custom', forge_checkpoint_custom='saved46',
                           sd_model_checkpoint='ordinary')
    monkeypatch.setitem(sys.modules, 'modules', SimpleNamespace(shared=SimpleNamespace(opts=opts)))
    with patch('pi_ideogram_forge.selection._resolve_ci_for_name',
               side_effect=lambda name: SimpleNamespace(filename=name)), \
         patch('pi_ideogram_lib.detect.is_ideogram46_checkpoint', side_effect=lambda name: name == 'saved46'):
        assert policy.selected(None)
        assert not policy.selected('ordinary')
        del opts.forge_checkpoint_custom
        assert not policy.selected(None)
        opts.sd_model_checkpoint = 'saved46'
        assert policy.selected('')


def test_h3_compatibility_delegates_other_profiles_and_preserves_i46_entry():
    path = Path(__file__).resolve().parents[2] / 'project-invisible-h3/pi_h3_image/audited_dimensions.py'
    if not path.exists():
        pytest.skip('Optional H3 sibling checkout unavailable')
    spec = importlib.util.spec_from_file_location('test_h3_audited', path)
    sibling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sibling)
    def h3_update(active, saved, values, defaults):
        return {'active': active}, [dict(minimum=256, maximum=5472, step=32)] * 2 if active else [{}, {}]
    sibling.external_profile = lambda checkpoint_name: 'flux3' if checkpoint_name == 'flux3' else None
    original = sibling.update
    assert policy.cooperate_with_h3(sibling, detector=lambda name: name == 'i46')
    assert sibling.external_profile('i46') == policy.PROFILE
    assert sibling.external_profile('flux3') == 'flux3'
    args = (False, 'flux3', {}, (1024, 1536), DEFAULTS, h3_update)
    assert sibling.update(*args) == original(*args)
    saved, out = sibling.update(False, policy.PROFILE, {}, (8192, 2048), DEFAULTS, h3_update)
    assert all(item['step'] == 16 and item['maximum'] == 8192 and 'value' not in item for item in out)
    _, out = sibling.update(False, 'flux3', saved, (4000, 3008), DEFAULTS, h3_update)
    assert all(item['maximum'] == 4096 and item['step'] == 8 and 'value' not in item for item in out)
    _, out = sibling.update(False, None, saved, (4000, 1536), DEFAULTS, h3_update)
    assert out[0]['value'] == 2048 and out[0]['maximum'] == 2048
    _, out = sibling.update(True, None, saved, (4000, 1536), DEFAULTS, h3_update)
    assert all(item['maximum'] == 5472 and item['step'] == 32 for item in out)
    saved, out = sibling.update(False, policy.PROFILE, {'h3': {'active': True}}, (4096, 3072), DEFAULTS, h3_update)
    assert all('value' not in item for item in out)


def test_actual_gradio_event_contract_both_native_tabs():
    import gradio as gr
    policy.reset()
    try:
        with gr.Blocks() as demo:
            checkpoint = gr.Dropdown(['ordinary', 'i46'], value='ordinary', elem_id='setting_sd_model_checkpoint')
            policy.capture(checkpoint)
            sliders = []
            for tab in ('txt2img', 'img2img'):
                for side in ('width', 'height'):
                    slider = gr.Slider(64, 2048, value=1024, step=8, elem_id=f'{tab}_{side}')
                    sliders.append(slider)
                    policy.capture(slider)
            policy.ready()
        handlers = {id(item.fn): item.fn for item in demo.fns.values()
                    if getattr(item.fn, '__name__', None) == 'dimensions_update'}
        assert len(handlers) == 2
        # Forge applies saved maxima after binding handlers and before serving
        # the page. Verify the browser config as well as callback results.
        props = {c['id']: c['props'] for c in demo.config['components']}
        for slider in sliders:
            props[slider._id]['maximum'] = 1792
        with patch.object(policy, 'selected', return_value=True):
            policy.initial_dimensions(demo, None)
        assert all(props[s._id]['maximum'] == 8192 and props[s._id]['step'] == 16 for s in sliders)
        for dependency in demo.fns.values():
            if id(dependency.fn) not in handlers:
                continue
            state = dependency.outputs[0].value
            restored, bounds = policy.updates(False, state, (4096, 1024), DEFAULTS)
            assert bounds[0]['maximum'] == bounds[0]['value'] == 1792
            assert restored['active'] is False
        with patch.object(policy, 'selected', side_effect=lambda name: name == 'i46'):
            for callback in handlers.values():
                active = callback('i46', {}, 8192, 2048)
                assert all(item['maximum'] == 8192 and item['minimum'] == 256 and item['step'] == 16 for item in active[1:])
                assert all('value' not in item for item in active[1:])
                ordinary = callback('ordinary', active[0], 1024, 1536)
                assert all(item['maximum'] == 2048 and item['minimum'] == 64 and item['step'] == 8 for item in ordinary[1:])
        # Registration sends updates at event time, never globally mutates bounds.
        assert all(slider.maximum == 2048 and slider.step == 8 for slider in sliders)
    finally:
        policy.reset()


def test_installed_h3_exact_gradio_callback_cooperates_without_hardware_init(monkeypatch):
    """Execute the installed callback source in a CPU-only Gradio fixture."""
    import gradio as gr
    root = Path(os.environ.get('IDEOGRAM46_TEST_EXTENSIONS', Path(__file__).resolve().parents[2])) / 'project-invisible-minimax-h3' / 'pi_h3_image'
    if not (root / 'audited_dimensions.py').exists():
        pytest.skip('Optional installed H3 extension not present')
    package_name = '_isolated_h3_dimensions46'
    package = types.ModuleType(package_name)
    package.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, package_name, package)
    mock_models = types.ModuleType(package_name + '.models')
    mock_models.H3_IMAGE = 'h3image'
    monkeypatch.setitem(sys.modules, package_name + '.models', mock_models)
    sibling = importlib.import_module(package_name + '.audited_dimensions')
    assert policy.cooperate_with_h3(sibling, detector=lambda name: name == 'i46')
    source = ast.parse((root / 'ui.py').read_text(encoding='utf-8'))
    panel = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'Panel')
    method = next(node for node in panel.body if isinstance(node, ast.FunctionDef) and node.name == 'bind_dimensions')
    components = {}
    namespace = {'__package__': package_name, 'gr': gr, 'COMPONENTS': components,
        '_in_blocks': lambda: gr.context.Context.root_block is not None,
        'checkpoint_info': lambda name: SimpleNamespace(filename=name),
        'inspect_model': lambda name: SimpleNamespace(variant='h3image') if name == 'h3' else None,
        'H3Error': ValueError}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(root / 'ui.py'), 'exec'), namespace)
    with gr.Blocks(analytics_enabled=False) as demo:
        components['setting_sd_model_checkpoint'] = gr.Dropdown(['ordinary', 'i46', 'h3'], value='ordinary')
        for tab in ('txt2img', 'img2img'):
            for side in ('width', 'height'):
                components[f'{tab}_{side}'] = gr.Slider(64, 2048, value=1024, step=8)
            namespace['bind_dimensions'](SimpleNamespace(tab=tab, dimension_bound=False,
                                                        dimension_saved=gr.State({})))
    handlers = {id(item.fn): item.fn for item in demo.fns.values()
                if getattr(item.fn, '__name__', None) == 'dimensions_update'}
    assert len(handlers) == 2
    for callback in handlers.values():
        saved, width, height = callback('i46', {}, 8192, 2048)
        assert width['maximum'] == height['maximum'] == 8192
        assert width['step'] == height['step'] == 16
        assert 'value' not in width and 'value' not in height
        h3, width, height = callback('h3', saved, 4096, 3072)
        assert width['maximum'] == height['maximum'] == 5472
        assert width['step'] == height['step'] == 32
        saved, width, height = callback('i46', h3, 4096, 3072)
        assert 'value' not in width and 'value' not in height
        _, width, height = callback('ordinary', saved, 1536, 1024)
        assert width['maximum'] == height['maximum'] == 2048
        assert width['step'] == height['step'] == 8
        assert 'value' not in width and 'value' not in height
