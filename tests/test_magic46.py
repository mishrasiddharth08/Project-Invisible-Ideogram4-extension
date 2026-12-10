import json
import os
from pathlib import Path
import sys
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_ideogram_lib.magic46_protocol import expand_as_trained, aspect
from pi_ideogram_lib.magic46_protocol import _one_json_object
from pi_ideogram_lib.magic46 import (find_assets, validate_encoder_header,
    validate_encoder_backend, _adapter_pairs, _linear_shape, _JsonCompletion, _complete_stage_json)
import torch
from torch import nn


PROMPTS = dict(text_to_image_brief='brief', text_to_image_caption='caption', image_to_image='edit')


def _encoder_dir():
    return Path(os.environ.get('IDEOGRAM46_TEST_ENCODERS', Path(__file__).resolve().parents[3] / 'models' / 'text_encoder'))


def test_official_two_stage_text_protocol():
    calls = []
    def generate(system, content):
        calls.append((system, content))
        return '{"prompt":"expanded scene"}' if system == 'brief' else '{"description":"scene"}'
    result = expand_as_trained(generate, PROMPTS, 'scene', '2:3', [])
    assert json.loads(result) == {'description': 'scene'}
    assert calls == [('brief', [{'type': 'text', 'text': 'Aspect ratio: 2:3\nPrompt: scene'}]),
                     ('caption', [{'type': 'text', 'text': 'Aspect ratio: 2:3\nPrompt: expanded scene'}])]


def test_edit_uses_original_aspects_and_training_image_resize():
    image = Image.new('RGB', (2048, 1024))
    calls = []
    def generate(system, content):
        calls.append((system, content))
        return '{"target_canvas":{"width":4},"instruction_caption":{"instructions":[]}}'
    output = expand_as_trained(generate, PROMPTS, 'make red', '1:1', [image])
    assert len(calls) == 1
    assert calls[0][0] == 'edit'
    assert calls[0][1][0]['image'].size == (1024, 512)
    assert calls[0][1][1]['text'] == 'REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 2:1\n\nUSER PROMPT:\nmake red'
    assert 'target_canvas' not in json.loads(output)
    assert image.size == (2048, 1024)


def test_invalid_brief_or_instruction_is_rejected():
    with pytest.raises(RuntimeError, match='brief'):
        expand_as_trained(lambda *args: '{}', PROMPTS, 'scene', '1:1', [])
    with pytest.raises(RuntimeError, match='instruction_caption'):
        expand_as_trained(lambda *args: '{}', PROMPTS, 'edit', '1:1', [Image.new('RGB', (2, 2))])


def test_assets_are_explicit_local_files(tmp_path):
    with pytest.raises(RuntimeError, match='official'):
        find_assets(tmp_path / 'adapter.safetensors')
    for name in ('system_prompts.json', 'generation_config.json'):
        (tmp_path / name).write_text('{}')
    assert find_assets(tmp_path / 'adapter.safetensors') == tmp_path
    assert aspect(1024, 1536) == '2:3'
    assert aspect(4096, 256) == '6:1'


def test_real_encoder_header_without_loading_weights():
    path = _encoder_dir() / 'Qwen3-VL-8B-TextEncoder-BF16--For-Ideogram4.safetensors'
    if not path.exists():
        pytest.skip('Optional local full BF16 encoder not present')
    assert validate_encoder_header(path) == (151936, 4096)


def test_host_quant_linear_lora_uses_logical_shape_without_merging(tmp_path, monkeypatch):
    class Linear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features, self.out_features = 4, 2
            self.quant_format = 'int8_tensorwise'
            self.weight = nn.Parameter(torch.ones(2, 4, dtype=torch.int8), requires_grad=False)
        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight.float())
    Linear.__module__ = 'backend.operations_mixed_precision'
    layer = Linear()
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.proj = layer
    validate_encoder_backend(model)
    assert _linear_shape(layer) == (2, 4)
    before = layer.weight.clone()
    a, b = torch.ones(1, 4), torch.ones(2, 1)
    state = {'text_encoders.transformer.model.proj.lora_A.weight': a,
             'text_encoders.transformer.model.proj.lora_B.weight': b,
             'text_encoders.transformer.model.proj.alpha': torch.tensor(1.)}
    monkeypatch.setattr('pi_ideogram_lib.magic46.load_file', lambda *args, **kwargs: state)
    pairs = _adapter_pairs(tmp_path / 'adapter.safetensors', model)
    target, a, b, scale = pairs[0]
    x = torch.arange(4).float()[None]
    base = layer(x)
    handle = target.register_forward_hook(lambda module, args, output:
        output + torch.nn.functional.linear(torch.nn.functional.linear(args[0], a), b) * scale)
    torch.testing.assert_close(layer(x), base + 6, rtol=0, atol=0)
    handle.remove()
    torch.testing.assert_close(layer(x), base, rtol=0, atol=0)
    torch.testing.assert_close(layer.weight, before, rtol=0, atol=0)
    layer.quant_format = 'unknown_quant'
    with pytest.raises(RuntimeError, match='does not recognize'):
        validate_encoder_backend(model)


def test_unknown_quant_tensors_and_adapter_targets_fail():
    model = nn.Module()
    model.weight = nn.Parameter(torch.ones(2, 4, dtype=torch.int8), requires_grad=False)
    with pytest.raises(RuntimeError, match='unsupported quantized'):
        validate_encoder_backend(model)
    with pytest.raises(RuntimeError, match='target module'):
        _linear_shape(nn.LayerNorm(4))


@pytest.mark.parametrize('quant', ['int8_convrot', 'int4_convrot'])
def test_real_quant_encoder_has_unquantized_head_and_vision(quant):
    path = _encoder_dir() / f'Qwen3-VL-8B-TextEncoder-{quant}--For-Ideogram4.safetensors'
    if not path.exists():
        pytest.skip('Optional local complete quantized encoder not present')
    assert validate_encoder_header(path) == (151936, 4096)


@pytest.mark.parametrize('reply', [
    '{"prompt":"scene"}\nThis is the expanded brief.',
    '```json\n{"prompt":"scene"}\n```\nExplanation: expanded scene.',
    '{"prompt":"scene"}<|im_end|>',
    'Here is the brief:\n{"prompt":"scene"}',
    '{"prompt":"literal {braces} and [brackets] in text"}\nDone.',
])
def test_magic_single_json_allows_harmless_wrappers(reply):
    assert isinstance(_one_json_object(reply, 'brief')['prompt'], str)


@pytest.mark.parametrize('reply', [
    '{"prompt":"one"}{"prompt":"two"}',
    '{"prompt":"one"}\n{"unfinished":',
    '{"prompt":"one"}\n["extra"]',
    '{"prompt":"one"}\n"prompt":"two"',
    '{"prompt":"one"}\ntrue',
    '{"prompt":"one"}\n42',
    '42 {"prompt":"one"}',
    '{"prompt":"one","prompt":"two"}',
    '{"prompt":"one","value":NaN}',
    '{"prompt":"unfinished"',
])
def test_magic_ambiguous_or_malformed_json_is_rejected(reply):
    with pytest.raises(RuntimeError, match='Magic Prompt brief'):
        _one_json_object(reply, 'brief')


def test_complete_protocol_accepts_trailing_brief_and_caption_explanation():
    def generate(system, content):
        return ('{"prompt":"scene"}\nExpanded brief.' if system == 'brief'
                else '```json\n{"description":"scene"}\n```\nExpanded caption.')
    assert json.loads(expand_as_trained(generate, PROMPTS, 'scene', '1:1', [])) == {'description': 'scene'}


@pytest.mark.parametrize('text,stage', [
    ('{"prompt":"braces } { and escaped \\\"quote\\\""}', 'brief'),
    ('```json\n{"prompt":"scene"}', 'brief'),
    ('{"instruction_caption":{"high_level_instruction":"make blue"}}', 'edit'),
    ('{"high_level_description":"scene","compositional_deconstruction":{"elements":[]}}', 'caption'),
])
def test_json_completion_stops_at_complete_stage_object(text, stage):
    decode = lambda tokens: ''.join(chr(int(x)) for x in tokens)
    completion = _JsonCompletion(decode, 2, stage)
    ids = [1, 2]
    for index, char in enumerate(text):
        ids.append(ord(char))
        stopped = completion.check(torch.tensor([ids]))
        assert stopped == (index == len(text) - 1)
    assert completion.complete


@pytest.mark.parametrize('text,stage', [
    ('{"prompt":"unclosed } string', 'brief'),
    ('{"prompt":"scene"', 'brief'),
    ('Here is JSON: {"prompt":"scene"}', 'brief'),
    ('```python\n{"prompt":"scene"}', 'brief'),
    ('{"prompt":"scene"}', 'caption'),
    ('{"instruction_caption":{}}', 'edit'),
    ('{"prompt":"one"}{"prompt":"two"}', 'brief'),
    ('{"prompt":"one","prompt":"two"}', 'brief'),
])
def test_json_completion_rejects_partial_wrong_stage_or_ambiguous_reply(text, stage):
    assert not _complete_stage_json(text, stage)


def test_json_completion_caches_token_text_and_bounds_full_decoding():
    calls = []
    def decode(tokens):
        calls.append(len(tokens))
        return 'x' * len(tokens)
    completion = _JsonCompletion(decode, 0, 'brief', interval=16)
    for length in range(1, 65):
        assert not completion.check(torch.ones(1, length, dtype=torch.long))
    assert calls == [1, 16, 32, 48, 64]
