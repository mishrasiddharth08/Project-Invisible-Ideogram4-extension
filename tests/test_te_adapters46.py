from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from pi_ideogram_forge.adapters46 import parse_image_adapters
from pi_ideogram_forge.te_adapters46 import parse_te_adapters, applied_te_adapters, is_te_header


def model():
    result = nn.Module()
    result.language_model = nn.Module()
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.q_proj = nn.Linear(4, 4, bias=False)
    result.language_model.layers = nn.ModuleList([layer])
    return result


def save(tmp_path, name, state):
    path = tmp_path / 'models' / 'Lora' / (name + '.safetensors')
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path))
    return path


def pipe():
    return SimpleNamespace(text_encoder=SimpleNamespace(model=model()),
                           memory=SimpleNamespace(_streamed_models=set()), _prompt_feature_cache='old')


def test_combined_image_text_tags_and_exact_te_lora_cleanup(tmp_path):
    prefix = 'text_encoders.transformer.model.layers.0.self_attn.q_proj'
    save(tmp_path, 'caption', {prefix + '.lora_A.weight': torch.ones(1, 4),
                              prefix + '.lora_B.weight': torch.ones(4, 1),
                              prefix + '.alpha': torch.tensor(1.)})
    save(tmp_path, 'style', {'input_proj.lora_A.weight': torch.ones(1, 4),
                            'input_proj.lora_B.weight': torch.ones(4, 1)})
    clean, image_specs = parse_image_adapters('a cat <lora:style:0.5> <lora:caption:0.25>', [tmp_path/'models'])
    clean, te_specs = parse_te_adapters(clean, [tmp_path/'models'])
    assert clean == 'a cat'
    assert len(image_specs) == len(te_specs) == 1
    obj = pipe()
    layer = obj.text_encoder.model.language_model.layers[0].self_attn.q_proj
    x = torch.arange(4).float()[None]
    original = layer(x).detach().clone()
    weights = layer.weight.detach().clone()
    with pytest.raises(InterruptedError):
        with applied_te_adapters(obj, te_specs):
            assert obj._prompt_feature_cache is None
            torch.testing.assert_close(layer(x), original + 1.5)
            raise InterruptedError()
    torch.testing.assert_close(layer(x), original, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight, weights, rtol=0, atol=0)
    assert not layer._forward_hooks
    assert obj._prompt_feature_cache is None


@pytest.mark.parametrize('decomposed', [False, True])
def test_text_lokr_matches_dense_kronecker(tmp_path, decomposed):
    prefix = 'text_encoders.transformer.model.layers.0.self_attn.q_proj'
    w1, w2 = torch.tensor([[1.,2.],[3.,4.]]), torch.tensor([[2.,1.],[0.,2.]])
    if decomposed:
        state = {prefix+'.lokr_w1_a': w1, prefix+'.lokr_w1_b': torch.eye(2),
                 prefix+'.lokr_w2_a': w2, prefix+'.lokr_w2_b': torch.eye(2)}
    else:
        state = {prefix+'.lokr_w1': w1, prefix+'.lokr_w2': w2}
    save(tmp_path, 'caption', state)
    _, specs = parse_te_adapters('cat <lyco:caption:0.5>', [tmp_path/'models'])
    obj = pipe()
    layer = obj.text_encoder.model.language_model.layers[0].self_attn.q_proj
    x = torch.arange(8).float().reshape(2, 4)
    original = layer(x).detach().clone()
    with applied_te_adapters(obj, specs):
        torch.testing.assert_close(layer(x), original + torch.nn.functional.linear(x, torch.kron(w1, w2)) * .5)
    assert not layer._forward_hooks


def test_shape_vision_and_streaming_fail_closed(tmp_path):
    prefix = 'text_encoders.transformer.model.layers.0.self_attn.q_proj'
    save(tmp_path, 'badshape', {prefix+'.lora_A.weight':torch.ones(1,8),prefix+'.lora_B.weight':torch.ones(4,1)})
    _, specs = parse_te_adapters('cat <lora:badshape:1>', [tmp_path/'models'])
    obj = pipe()
    with pytest.raises(ValueError, match='shape mismatch'):
        with applied_te_adapters(obj, specs): pass
    obj.memory._streamed_models.add(id(obj.text_encoder.model))
    with pytest.raises(ValueError, match='resident'):
        with applied_te_adapters(obj, specs): pass
    save(tmp_path, 'vision', {'text_encoders.transformer.visual.proj.lora_A.weight':torch.ones(1,4),
                             'text_encoders.transformer.visual.proj.lora_B.weight':torch.ones(4,1)})
    with pytest.raises(ValueError, match='language-layer'):
        parse_te_adapters('cat <lora:vision:1>', [tmp_path/'models'])


def test_peft_family_classification_is_target_specific():
    assert is_te_header({'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight': {}})
    assert is_te_header({'text_encoders.transformer.visual.proj.lora_A.weight': {}})
    assert not is_te_header({'base_model.model.diffusion_model.layers.0.attention.qkv.lora_A.weight': {}})
    assert not is_te_header({'layers.0.attention.qkv.lora_A.weight': {}})
