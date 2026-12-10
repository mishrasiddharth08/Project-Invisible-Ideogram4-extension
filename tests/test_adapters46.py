from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_ideogram_forge.adapters46 import parse_image_adapters, applied_adapters


class QuantLinear(nn.Module):
    """Packed base weights; only half precision activations leave forward."""
    def __init__(self):
        super().__init__()
        self.in_features, self.out_features = 4, 6
        self.register_buffer('weight', torch.randint(-10, 11, (6, 4), dtype=torch.int8))
    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype) * .01)


def fixture(dtype=torch.float32):
    torch.manual_seed(12)
    model = nn.Module()
    model.input_proj = QuantLinear()
    model.ref_latent_proj = nn.Linear(8, 6)
    model.reference_latent_indicator = nn.Embedding(2, 6)
    return SimpleNamespace(conditional_transformer=model, _prompt_feature_cache='old'), torch.randn(2, 9, 4).to(dtype)


def lora_state():
    return {'diffusion_model.input_proj.lora_A.weight': torch.randn(2, 4) * .1,
            'diffusion_model.input_proj.lora_B.weight': torch.randn(6, 2) * .1,
            'diffusion_model.input_proj.alpha': torch.tensor(2.)}


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_lora_quantized_base_half_activations_and_cleanup(tmp_path, dtype):
    pipe, x = fixture(dtype)
    module = pipe.conditional_transformer.input_proj
    before_weight = module.weight.clone()
    before = module(x)
    state = lora_state()
    path = tmp_path / 'style.safetensors'
    save_file(state, str(path))
    spec = [{'path': path, 'strength': .75}]
    delta = F.linear(F.linear(x.float(), state['diffusion_model.input_proj.lora_A.weight']),
                     state['diffusion_model.input_proj.lora_B.weight']) * .75
    with applied_adapters(pipe, spec):
        torch.testing.assert_close(module(x), before + delta.to(dtype), rtol=0, atol=0)
    assert not module._forward_hooks
    assert pipe._prompt_feature_cache is None
    assert torch.equal(module.weight, before_weight)
    assert torch.equal(module(x), before)
    with pytest.raises(InterruptedError):
        with applied_adapters(pipe, spec):
            raise InterruptedError('cancel')
    assert not module._forward_hooks
    assert torch.equal(module(x), before)


@pytest.mark.parametrize('decomposed', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_lokr_dense_equivalence_without_weight_merge(tmp_path, decomposed, dtype):
    pipe, x = fixture(dtype)
    module = pipe.conditional_transformer.input_proj
    before = module(x)
    key = 'diffusion_model.input_proj.'
    if decomposed:
        a, b = torch.randn(3, 1) * .1, torch.randn(1, 2) * .1
        state = {key+'lokr_w1': torch.randn(2, 2)*.1,
                 key+'lokr_w2_a': a, key+'lokr_w2_b': b,
                 key+'alpha': torch.tensor(.5)}
        w1, w2, scale = state[key+'lokr_w1'], a @ b, .5
    else:
        w1, w2 = torch.randn(2, 2)*.1, torch.randn(3, 2)*.1
        state = {key+'lokr_w1': w1, key+'lokr_w2': w2, key+'alpha': torch.tensor(100.)}
        scale = 1.0  # Standard full-factor LoKr ignores rank alpha.
    path = tmp_path / 'character.safetensors'
    save_file(state, str(path))
    expected = before + F.linear(x.float(), torch.kron(w1, w2)) * (.7 * scale)
    with applied_adapters(pipe, [{'path': path, 'strength': .7}]):
        out = module(x)
    tolerance = .002 if dtype == torch.bfloat16 else .0003 if dtype == torch.float16 else 1e-6
    torch.testing.assert_close(out.float(), expected.float(), rtol=.01 if dtype != torch.float32 else 1e-5, atol=tolerance)
    assert not module._forward_hooks
    assert torch.equal(module(x), before)


def test_parser_multiple_tags_alias_and_preserve_magic(tmp_path):
    folder = tmp_path / 'Lora'
    folder.mkdir()
    image = folder / 'style.safetensors'
    save_file(lora_state(), str(image), metadata={'ss_output_name': 'native-alias'})
    magic = folder / 'qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors'
    save_file({'dummy': torch.ones(1)}, str(magic))
    prompt = f'portrait <lora:native-alias:.5> <lyco:style:-.2> <lora:{magic.stem}:1>'
    clean, specs = parse_image_adapters(prompt, [tmp_path])
    assert len(specs) == 2 and [spec['strength'] for spec in specs] == [.5, -.2]
    assert '<lora:'+magic.stem+':1>' in clean
    assert 'native-alias' not in clean and '<lyco:' not in clean


def test_parser_routes_peft_image_and_qwen_prefixes_separately(tmp_path):
    folder = tmp_path / 'Lora'
    folder.mkdir()
    image = folder / 'image-peft.safetensors'
    save_file({key.replace('diffusion_model.', 'base_model.model.diffusion_model.'): tensor
               for key, tensor in lora_state().items()}, str(image))
    te = folder / 'qwen-peft.safetensors'
    save_file({'base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight': torch.zeros(1, 4),
               'base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight': torch.zeros(4, 1)}, str(te))
    clean, specs = parse_image_adapters('scene <lora:image-peft:1> <lora:qwen-peft:1>', [tmp_path])
    assert len(specs) == 1 and specs[0]['path'] == image
    assert '<lora:qwen-peft:1>' in clean and '<lora:image-peft:1>' not in clean


def test_module_index_built_once_for_validation(tmp_path):
    from pi_ideogram_forge.adapters46 import _validated_state
    from unittest.mock import patch
    pipe, _ = fixture()
    model = pipe.conditional_transformer
    path = tmp_path / 'style.safetensors'
    save_file(lora_state(), str(path))
    original = model.named_modules
    with patch.object(model, 'named_modules', wraps=original) as named:
        _validated_state(path, model)
        assert named.call_count == 1


def test_kohya_layer_names_apply_to_quantized_targets(tmp_path):
    pipe, x = fixture()
    block = nn.Module()
    block.attention = nn.Module()
    block.feed_forward = nn.Module()
    block.attention.o = QuantLinear()
    block.feed_forward.w1 = QuantLinear()
    pipe.conditional_transformer.layers = nn.ModuleList([block])
    state = {}
    targets = [('attention_o', block.attention.o), ('feed_forward_w1', block.feed_forward.w1)]
    for name, module in targets:
        prefix = 'lora_unet_layers_0_' + name
        state[prefix + '.lora_down.weight'] = torch.ones(2, module.in_features)
        state[prefix + '.lora_up.weight'] = torch.ones(module.out_features, 2)
        state[prefix + '.alpha'] = torch.tensor(1.)
    path = tmp_path / 'character.safetensors'
    save_file(state, str(path))
    before = [module(x) for _, module in targets]
    with applied_adapters(pipe, [{'path': path, 'strength': .5}]):
        for (_, module), base in zip(targets, before):
            torch.testing.assert_close(module(x), base + .5 * x.sum(dim=-1, keepdim=True))
    for (_, module), base in zip(targets, before):
        assert torch.equal(module(x), base)


def test_ambiguous_flattened_target_is_rejected():
    from pi_ideogram_lora.ideogram4_lora import resolve_module_path
    assert resolve_module_path('a_b_c', {'a.b_c', 'a_b.c'}) is None


@torch.no_grad()
def test_peft_image_alpha_from_sidecar(tmp_path):
    import json
    pipe, x = fixture()
    module = pipe.conditional_transformer.input_proj
    state = {key: value for key, value in lora_state().items() if not key.endswith('.alpha')}
    path = tmp_path / 'adapter_model.safetensors'
    save_file(state, str(path))
    (tmp_path / 'adapter_config.json').write_text(json.dumps({'lora_alpha': 1, 'r': 2, 'bias': 'none'}))
    before = module(x)
    delta = F.linear(F.linear(x.float(), state['diffusion_model.input_proj.lora_A.weight']),
                     state['diffusion_model.input_proj.lora_B.weight']) * .5
    with applied_adapters(pipe, [{'path': path, 'strength': 1}]):
        torch.testing.assert_close(module(x), before + delta)


@pytest.mark.parametrize('streamed', [False, True])
@torch.no_grad()
def test_request_factor_placement_uses_sampling_device_only_when_resident(tmp_path, monkeypatch, streamed):
    from pi_ideogram_forge import adapters46
    pipe, x = fixture()
    model = pipe.conditional_transformer
    pipe.device = torch.device('cuda:0')
    pipe.memory = SimpleNamespace(_streamed_models={id(model)} if streamed else set())
    path = tmp_path / 'style.safetensors'
    save_file(lora_state(), str(path))
    captured = []
    original = adapters46.RuntimeLoraAdapter
    class RecordingAdapter(original):
        def __init__(self, *args, factor_device=None, **kwargs):
            captured.append(factor_device)
            # Test the policy without requiring or allocating GPU storage.
            super().__init__(*args, factor_device='cpu', **kwargs)
    monkeypatch.setattr(adapters46, 'RuntimeLoraAdapter', RecordingAdapter)
    with applied_adapters(pipe, [{'path': path, 'strength': 1}]):
        model.input_proj(x)
    assert captured == [None if streamed else torch.device('cuda:0')]
    assert not model.input_proj._forward_hooks


@torch.no_grad()
def test_every_target_validated_before_install(tmp_path):
    pipe, x = fixture()
    good = tmp_path / 'good.safetensors'
    save_file(lora_state(), str(good))
    bad = tmp_path / 'bad.safetensors'
    state = lora_state()
    state['diffusion_model.input_proj.lora_B.weight'] = torch.randn(8, 2)
    save_file(state, str(bad))
    with pytest.raises(ValueError, match='shape mismatch'):
        with applied_adapters(pipe, [{'path': good, 'strength': 1}, {'path': bad, 'strength': 1}]):
            pass
    assert not pipe.conditional_transformer.input_proj._forward_hooks


@pytest.mark.parametrize('suffix', ['dora_scale', 'lokr_t2', 'lora_magnitude_vector'])
def test_unsupported_variants_fail_without_hooks(tmp_path, suffix):
    pipe, x = fixture()
    state = lora_state()
    state['diffusion_model.input_proj.'+suffix] = torch.ones(1)
    path = tmp_path / 'bad.safetensors'
    save_file(state, str(path))
    with pytest.raises(ValueError):
        with applied_adapters(pipe, [{'path': path, 'strength': 1}]):
            pass
    assert not pipe.conditional_transformer.input_proj._forward_hooks
