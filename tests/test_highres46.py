from types import SimpleNamespace
import pytest
import torch

from pi_ideogram_lib import pipeline as base
from pi_ideogram_lib import pipeline46 as p46
from pi_ideogram_lib import decode46


def test_large_text_forward_is_bounded():
    obj = object.__new__(p46.Ideogram46Pipeline)
    seen = []
    obj._encode_text_batch = lambda inputs, batch, **kwargs: seen.append(inputs['token_ids'].shape)
    tokens = torch.zeros(1, 65540, dtype=torch.long)
    indicator = torch.full_like(tokens, 2)
    indicator[:, :4] = 3
    positions = torch.zeros(1, 65540, 3, dtype=torch.long)
    obj._encode_text(tokens, positions, indicator)
    assert seen == [torch.Size([1, 4])]
    assert obj._text_encoding_mode == 'bounded causal text prefix'


def test_real_qwen_causal_suffix_parity(monkeypatch):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
    torch.manual_seed(17)
    config = Qwen3VLTextConfig(hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, vocab_size=16,
        rope_scaling={'rope_type': 'default', 'mrope_section': [1, 1, 2]})
    config._attn_implementation = 'sdpa'
    model = Qwen3VLTextModel(config).eval()
    obj = object.__new__(p46.Ideogram46Pipeline)
    obj.device = torch.device('cpu')
    obj.text_encoder = SimpleNamespace(model=SimpleNamespace(language_model=model))
    monkeypatch.setattr(base, 'QWEN3_VL_ACTIVATION_LAYERS', (0, 1))
    tokens = torch.zeros(1, 32, dtype=torch.long)
    tokens[:, :5] = torch.tensor([1, 4, 8, 2, 3])
    indicator = torch.full_like(tokens, 2)
    indicator[:, :5] = 3
    positions = torch.zeros(1, 32, 3, dtype=torch.long)
    positions[:, :5] = torch.arange(5)[None, :, None]
    def encode(length):
        inputs = dict(token_ids=tokens[:, :length], text_position_ids=positions[:, :length],
                      indicator=indicator[:, :length], max_text_tokens=5)
        return obj._encode_text_batch(inputs, 1, text_only=True)
    full, prefix = encode(32), encode(5)
    torch.testing.assert_close(full, prefix, rtol=1e-5, atol=1e-6)


def test_decode_budget_and_native_tiling(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (24 * 1024**3, 32 * 1024**3))
    assert not decode46.should_tile('cuda', 1024, 1024, torch.bfloat16, 'Auto')
    assert decode46.should_tile('cuda', 4096, 4096, torch.bfloat16, 'Auto')
    assert not decode46.should_tile('cuda', 4096, 4096, torch.bfloat16, 'Never tiled')
    obj = SimpleNamespace(config=p46.Ideogram4_6PipelineConfig(), device='cpu', dtype=torch.float32,
        latent_shift=torch.zeros(128), latent_scale=torch.ones(128),
        autoencoder=SimpleNamespace(decoder=lambda x: x))
    monkeypatch.setattr(decode46, 'mode', lambda: 'Always tiled')
    seen = []
    def native(latents, decoder):
        seen.append(tuple(latents.shape))
        return torch.zeros(1, 3, 256, 256)
    monkeypatch.setattr(decode46, '_native_tiles', native)
    result = decode46.decode(obj, torch.ones(1, 256, 128), grid_h=16, grid_w=16)
    assert seen == [(1, 32, 32, 32)]
    assert result[0].size == (256, 256)
    assert result[0].getpixel((0, 0)) == (128, 128, 128)
