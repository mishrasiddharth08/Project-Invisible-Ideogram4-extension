"""Explicit hash-scoped cross-version experiment; never change default steps."""
import inspect
from pathlib import Path
import os
import sys
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_ideogram_forge import adapters46
from pi_ideogram_lib.pipeline46 import Ideogram46Pipeline
from test_adapters46 import fixture, lora_state


def adapter(folder):
    folder = folder / 'Lora'
    folder.mkdir()
    path = folder / 'ideogram_4_turbotime_v1.safetensors'
    save_file(lora_state(), str(path), metadata={'ss_base_model_version': 'ideogram4',
              'ss_output_name': 'ideogram_turbo_8_v1'})
    return path


def test_unverified_40_turbo_stays_refused(tmp_path):
    path = adapter(tmp_path)
    assert not adapters46.verified_turbotime46_transfer(path)
    with pytest.raises(ValueError, match='turbo_time'):
        adapters46.parse_image_adapters('scene <lora:ideogram_4_turbotime_v1:1>', [tmp_path])
    renamed = path.with_name('renamed-style.safetensors')
    path.rename(renamed)
    with pytest.raises(ValueError, match='turbo_time'):
        adapters46.parse_image_adapters('scene <lora:renamed-style:1>', [tmp_path])


@torch.no_grad()
def test_verified_transfer_only_explicit_tag_and_unit_strength(tmp_path):
    path = adapter(tmp_path)
    pipe, x = fixture()
    module = pipe.conditional_transformer.input_proj
    before = module(x)
    with patch.object(adapters46, 'verified_turbotime46_transfer', side_effect=lambda candidate: candidate == path):
        clean, specs = adapters46.parse_image_adapters('scene <lora:ideogram_4_turbotime_v1:1>', [tmp_path])
        assert clean == 'scene' and specs[0]['recipe'] == 'turbotime46_transfer'
        with adapters46.applied_adapters(pipe, specs):
            assert not torch.equal(module(x), before)
        assert torch.equal(module(x), before) and not module._forward_hooks
        with pytest.raises(ValueError, match='strength 1.0'):
            adapters46.parse_image_adapters('scene <lora:ideogram_4_turbotime_v1:.8>', [tmp_path])
        assert adapters46.parse_image_adapters('scene', [tmp_path]) == ('scene', [])


def test_native_schedule_and_default_steps_remain_publisher_recipe():
    parameters = inspect.signature(Ideogram46Pipeline.__call__).parameters
    assert parameters['num_steps'].default == 12
    assert [parameters[name].default for name in ('mu', 'std', 'alpha')] == [1.25, 2.25, .25]


def test_actual_installed_adapter_hash_if_available():
    path = Path(os.environ.get('IDEOGRAM46_TEST_TURBOTIME', 'ideogram_4_turbotime_v1.safetensors'))
    if not path.exists():
        pytest.skip('Optional exact transfer adapter not installed')
    assert adapters46.verified_turbotime46_transfer(path)
