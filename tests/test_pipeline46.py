"""Small CPU checks of the real 4.6 sampling and reference path."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from pi_ideogram_lib import pipeline46 as p46
from pi_ideogram_lib.caption_verifier46 import normalize_pasted_caption
from pi_ideogram_lib.latent_norm46 import get_latent_norm


def test_pasted_json_controls_keep_original_text_and_layout():
    value = 'neon #c0ffee "sign" at C:\\photos\nsecond\tline\r\nlast'
    escaped = json.dumps({"caption": value}, indent=2)
    pasted = escaped.replace(r'\n', '\n').replace(r'\t', '\t').replace(r'\r', '\r')
    assert normalize_pasted_caption(pasted) == escaped
    assert normalize_pasted_caption(escaped) == escaped
    assert normalize_pasted_caption(value) == value


def test_recover_only_completely_clipped_palette(capsys):
    raw = '{\n"desc": "keep #fff and // as text",\n"color_palette": ["\n}'
    recovered = normalize_pasted_caption(raw)
    assert 'empty palette' in capsys.readouterr().out
    assert json.loads(recovered) == {'desc': 'keep #fff and // as text', 'color_palette': []}
    for bad in (raw.replace('palette', 'unknown'), raw.replace('["\n', '["#abc\n'),
                raw.replace('"desc":', '"desc"')):
        assert normalize_pasted_caption(bad) == bad

def test_pasted_caption_infers_object_and_text_types():
    raw = {'high_level_description': 'A sign by a tree',
           'style_description': {'aesthetics': '', 'lighting': '', 'photo': '', 'medium': ''},
           'compositional_deconstruction': {'background': '', 'elements': [
               {'desc': 'A tree', 'bbox': [0, 0, 500, 500]},
               {'text': 'Open\ncafé'}, {'type': 'obj', 'desc': 'A rock'}, {'bbox': [0, 0, 50, 50]}]}}
    source = json.dumps(raw, ensure_ascii=False).replace(r'\n', '\n')
    fixed = normalize_pasted_caption(source)
    assert not p46.CaptionVerifier().verify_raw(fixed)
    assert json.loads(fixed)['compositional_deconstruction']['elements'] == [
        {'type': 'obj', 'bbox': [0, 0, 500, 500], 'desc': 'A tree'},
        {'type': 'text', 'text': 'Open\ncafé', 'desc': ''}, {'type': 'obj', 'desc': 'A rock'},
        {'type': 'obj', 'bbox': [0, 0, 50, 50], 'desc': ''}]
    assert normalize_pasted_caption(fixed) == fixed


def test_explicit_and_unrecognizable_elements_are_not_reinterpreted():
    verifier = p46.CaptionVerifier()
    for element in ({'type': [], 'desc': 'tree'}, {'unrecognized': 'tree'}, {}):
        source = json.dumps({'compositional_deconstruction': {'background': '', 'elements': [element]}})
        assert normalize_pasted_caption(source) == source
        assert any('elements[0]' in msg for msg in verifier.verify_raw(source))


@pytest.mark.parametrize('typed', [False, True])
def test_long_palettes_keep_order_and_separate_style_element_limits(typed):
    colors = [f'#{i:06X}' for i in range(20)]
    element = {'desc': 'A colorful mural', 'color_palette': colors[:15]}
    if typed:
        element = {'type': 'obj', **element}
    caption = {'style_description': {'aesthetics': '', 'lighting': '', 'photo': '',
                                    'medium': '', 'color_palette': colors},
               'compositional_deconstruction': {'background': '', 'elements': [element]}}
    normalized = normalize_pasted_caption(json.dumps(caption))
    fixed = json.loads(normalized)
    assert fixed['style_description']['color_palette'] == colors[:16]
    assert fixed['compositional_deconstruction']['elements'][0]['color_palette'] == colors[:5]
    assert not p46.CaptionVerifier().verify_raw(normalized)
    assert normalize_pasted_caption(normalized) == normalized


@pytest.mark.parametrize('palette', [
    ['#000000'] * 5 + ['bad'], ['#000000'] * 5 + ['#abcdef'],
    ['#000000'] * 5 + [None], '#000000', ['#000000'] * 5 + [123],
])
@pytest.mark.parametrize('style', [False, True])
def test_palette_normalization_keeps_invalid_tail_for_rejection(palette, style):
    caption = {'compositional_deconstruction': {'background': '', 'elements': [
        {'type': 'obj', 'desc': 'A mural', 'color_palette': palette}]}}
    if style:
        caption['compositional_deconstruction']['elements'][0].pop('color_palette')
        caption['style_description'] = {'aesthetics': '', 'lighting': '', 'photo': '',
                                      'medium': '', 'color_palette': palette * 4 if isinstance(palette, list) else palette}
    source = json.dumps(caption)
    assert normalize_pasted_caption(source) == source
    assert p46.CaptionVerifier().verify_raw(source)


def test_style_palette_up_to_sixteen_and_instruction_captions_unchanged():
    colors = [f'#{i:06X}' for i in range(16)]
    for palette in ([], colors[:5], colors):
        source = json.dumps({'style_description': {'color_palette': palette},
                             'compositional_deconstruction': {'background': '', 'elements': []}})
        assert normalize_pasted_caption(source) == source
    source = json.dumps({'instruction_caption': {'color_palette': colors * 2}})
    assert normalize_pasted_caption(source) == source


def test_long_palettes_sample_exactly_like_explicitly_shortened_caption():
    caption = {'compositional_deconstruction': {'background': '', 'elements': [
        {'type': 'text', 'text': 'COLORS', 'desc': 'A sign',
         'color_palette': [f'#{i:06X}' for i in range(15)]}]}}
    long_prompt = json.dumps(caption)
    caption['compositional_deconstruction']['elements'][0]['color_palette'] = caption['compositional_deconstruction']['elements'][0]['color_palette'][:5]
    short_prompt = json.dumps(caption)
    obj = pipe()
    auto = obj(long_prompt, width=256, height=256, num_steps=2, seed=8, snapback=False)
    explicit = obj(short_prompt, width=256, height=256, num_steps=2, seed=8, snapback=False)
    torch.testing.assert_close(auto, explicit, rtol=0, atol=0)
    assert obj.text_encoder.tokenizer.messages[-2:] == [
        obj.text_encoder.tokenizer.messages[-1]] * 2


class Tokenizer:
    def __init__(self):
        self.messages = []

    def __call__(self, text, **kwargs):
        self.messages.append(text)
        return {'input_ids': torch.tensor([[1, 2, 3]])}


class Memory:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class Model:
    config = SimpleNamespace(in_channels=128)

    def __init__(self):
        self.times = []
        self.caches = []

    def __call__(self, **kwargs):
        self.times.append(kwargs['t'].clone())
        if 'text_cache' in kwargs:
            self.caches.append(kwargs['text_cache'])
        return kwargs['x'] * 0.125 + 0.25 + kwargs['llm_features'].float().mean() * 0.001


def pipe():
    obj = object.__new__(p46.Ideogram46Pipeline)
    obj.config = p46.Ideogram4_6PipelineConfig()
    obj.device = torch.device('cpu')
    obj.dtype = torch.float32
    obj.memory = Memory()
    obj.conditional_transformer = Model()
    obj.text_encoder = SimpleNamespace(tokenizer=Tokenizer())
    obj.caption_verifier = p46.CaptionVerifier()
    obj.latent_shift, obj.latent_scale = get_latent_norm()
    obj.autoencoder = SimpleNamespace(encoder=lambda x: torch.zeros(1, 64, x.shape[-2] // 8, x.shape[-1] // 8))
    obj._encode_text = lambda *args: torch.zeros(1, 3, 1)
    obj._decode = lambda z, **kwargs: z.clone()
    return obj


def test_prompt_templates_and_reference_packing():
    obj = pipe()
    image = Image.new('RGB', (256, 256))
    inputs = obj._build_inputs(['change coat to green'], [[image]], 256, 256)
    assert obj.text_encoder.tokenizer.messages[-1] == '<|im_start|>user\nchange coat to green<|im_end|>\n'
    assert inputs['cond_len'] == 3 + 64
    assert inputs['ref_latents'].shape == (1, 323, 512)
    assert (inputs['indicator'][0, 3:67] == 5).all()
    assert (inputs['indicator'][0, 67:] == 2).all()
    assert inputs['position_ids'][0, 3].tolist() == [3, 3, 3]
    obj._build_inputs(['a cat'], [[]], 256, 256)
    assert obj.text_encoder.tokenizer.messages[-1].endswith('<|im_start|>assistant\n')


def test_reference_normalization_and_patch_order():
    obj = pipe()
    latents, grid = obj._encode_reference_image(Image.new('RGB', (256, 256)))
    # Independently construct the normalized 32-channel VAE grid then 4x4 tokens.
    shift, scale = get_latent_norm()
    norm = (-shift / scale).reshape(2, 2, 32).permute(2, 0, 1).repeat(1, 16, 16)
    expected = norm.reshape(1, 32, 8, 4, 8, 4).permute(0, 2, 4, 3, 5, 1).reshape(64, 512)
    torch.testing.assert_close(latents, expected)
    assert grid == (8, 8)


def test_sampling_cfg_free_callbacks_cache_and_cancel():
    obj = pipe()
    steps = []
    result = obj('a cat', width=256, height=256, num_steps=3, seed=12,
                 step_callback=lambda *args: steps.append(args), snapback=False)
    assert result.shape == (1, 256, 128)
    assert steps == [(1, 3), (2, 3), (3, 3)]
    assert len(obj.conditional_transformer.times) == 3
    assert all(cache is obj.conditional_transformer.caches[0] for cache in obj.conditional_transformer.caches)
    again = obj('a cat', width=256, height=256, num_steps=3, seed=12, snapback=False)
    torch.testing.assert_close(result, again, rtol=0, atol=0)
    assert obj.conditional_transformer.caches[0] is not obj.conditional_transformer.caches[3]
    before = len(obj.conditional_transformer.times)
    with pytest.raises(InterruptedError):
        obj('a cat', width=256, height=256, cancel_callback=lambda: True)
    assert len(obj.conditional_transformer.times) == before


def test_reference_edits_use_noise_not_image_blending():
    obj = pipe()
    image = Image.new('RGB', (256, 256))
    result = obj('change coat', reference_images=[[image]], width=256, height=256,
                 seed=4, num_steps=2, snapback=False)
    assert result.shape == (1, 256, 128)
    assert len(obj.conditional_transformer.times) == 2
    result = obj('use the coat from image 2', reference_images=[[image, image]],
                 width=256, height=256, num_steps=2, snapback=False)
    assert result.shape == (1, 256, 128)


def test_prompt_feature_cache_skips_encoder_and_keeps_seed_outputs_exact(monkeypatch):
    obj = pipe()
    encodes, uploads = [], []
    obj.memory.ensure_text_encoder_on_device = lambda: uploads.append(True)
    obj._encode_text = lambda *args: (encodes.append(True) or torch.ones(1, 3, 2))
    def generate(seed=9, prompt='a cat', width=256, refs=None):
        return obj(prompt, width=width, height=256, num_steps=2, seed=seed,
                   reference_images=refs, snapback=False)
    generate()
    warm = generate(seed=10)
    assert len(encodes) == len(uploads) == 1
    assert obj._prompt_feature_cache_hit
    assert obj._prompt_feature_cache[2].device.type == 'cpu'
    assert obj._prompt_feature_cache[2].shape == (1, 3, 2)
    obj._prompt_feature_cache = None
    cold = generate(seed=10)
    torch.testing.assert_close(warm, cold, rtol=0, atol=0)
    assert len(encodes) == 2
    generate(prompt='a dog')
    generate(prompt='a dog', width=512)
    generate(prompt='a dog', width=512, refs=[[Image.new('RGB', (256, 256))]])
    assert len(encodes) == 5
    # References are encoded afresh; their pixels do not affect Qwen text features.
    generate(prompt='a dog', width=512, refs=[[Image.new('RGB', (256, 256), 'red')]])
    assert len(encodes) == 5
    # Same text with a different packed reference length must miss.
    generate(prompt='a dog', width=512, refs=[[Image.new('RGB', (512, 256))]])
    assert len(encodes) == 6
    # The entry belongs to this pipeline's current encoder object.
    obj.text_encoder = SimpleNamespace(tokenizer=Tokenizer())
    generate(prompt='a dog', width=512, refs=[[Image.new('RGB', (512, 256))]])
    assert len(encodes) == 7
    other = pipe()
    assert getattr(other, '_prompt_feature_cache', None) is None
    monkeypatch.setattr(p46.Ideogram4Pipeline, 'unload', lambda self: None)
    obj.unload()
    assert obj._prompt_feature_cache is None


def test_upstream_sampling_and_reference_parity():
    source = Path(__file__).parents[2] / 'ideogram46-upstream/src/ideogram4/pipeline_ideogram4_6.py'
    if not source.exists():
        pytest.skip('optional upstream checkout absent')
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Ideogram4_6Pipeline')
    namespace = dict(vars(p46))
    exec(compile('from __future__ import annotations\n' + ast.unparse(cls), str(source), 'exec'), namespace)
    official = namespace['Ideogram4_6Pipeline']
    obj = pipe()
    reference = Image.new('RGB', (256, 256))
    for refs in ([[]], [[reference]], [[reference, reference]]):
        expected_inputs = official._build_inputs(obj, ['a cat'], refs, 256, 256)
        actual_inputs = obj._build_inputs(['a cat'], refs, 256, 256)
        for key in expected_inputs:
            if isinstance(expected_inputs[key], torch.Tensor):
                torch.testing.assert_close(actual_inputs[key], expected_inputs[key], rtol=0, atol=0)
            else:
                assert actual_inputs[key] == expected_inputs[key]
        expected = official.__call__(obj, 'a cat', reference_images=refs, width=256, height=256,
                                     num_steps=4, seed=9, snapback=False)
        actual = obj('a cat', reference_images=refs, width=256, height=256,
                     num_steps=4, seed=9, snapback=False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
