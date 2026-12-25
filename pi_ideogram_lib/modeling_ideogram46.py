"""Ideogram 4.6 backbone, matching the official Apache-2.0 packed-token model.

Reuses the identical 4.0 transformer blocks and host attention implementation.
Reference latents have 512 channels and token role 5; output latents have 128.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .modeling_ideogram4 import (
    Ideogram4Config, Ideogram4Transformer, Ideogram4TransformerBlock, _segment_attn_mask,
)
from .kernels46 import rms_gated_residual, attention46
from .block_cache import run_blocks
from .constants import LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR

INPUT_IMAGE_LATENT_INDICATOR = 5


@dataclass
class Ideogram46Config(Ideogram4Config):
    ref_in_channels: int = 512


class Ideogram46TransformerBlock(Ideogram4TransformerBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attention.attention_impl = attention46

    def forward(self, x, attn_mask, cos, sin, adaln_input):
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(adaln_input).chunk(4, dim=-1)
        gate_msa, gate_mlp = torch.tanh(gate_msa), torch.tanh(gate_mlp)
        attn = self.attention(self.attention_norm1(x) * (1.0 + scale_msa),
                              attn_mask=attn_mask, cos=cos, sin=sin)
        x = rms_gated_residual(attn, self.attention_norm2.weight, x, gate_msa, self.attention_norm2.eps)
        mlp = self.feed_forward(self.ffn_norm1(x) * (1.0 + scale_mlp))
        return rms_gated_residual(mlp, self.ffn_norm2.weight, x, gate_mlp, self.ffn_norm2.eps)


class Ideogram46Transformer(Ideogram4Transformer):
    block_type = Ideogram46TransformerBlock

    def __init__(self, config: Ideogram46Config):
        super().__init__(config)
        self.ref_latent_proj = nn.Linear(config.ref_in_channels, config.emb_dim, bias=True)
        self.reference_latent_indicator = nn.Embedding(2, config.emb_dim)

    def forward(self, *, llm_features, x, t, position_ids, segment_ids, indicator,
                ref_latents=None, reference_latents=None, text_cache=None, reference_start=None):
        if ref_latents is not None and reference_latents is not None:
            raise ValueError('Pass ref_latents or reference_latents, not both')
        if ref_latents is None:
            ref_latents = reference_latents
        if x.ndim != 3 or x.shape[-1] != self.config.in_channels:
            raise ValueError('Invalid output latent dimensions')
        if indicator.shape != x.shape[:2]:
            raise ValueError('Indicator must match the packed sequence')
        dtype = getattr(self.input_proj, 'compute_dtype', None) or self.input_proj.weight.dtype
        x, t = x.to(dtype), t.to(dtype)
        output_mask = (indicator == OUTPUT_IMAGE_INDICATOR).unsqueeze(-1)
        ref_mask = (indicator == INPUT_IMAGE_LATENT_INDICATOR).unsqueeze(-1)
        h = self.input_proj(x * output_mask) * output_mask
        cacheable = text_cache is not None and not torch.is_grad_enabled()

        # The large text projection runs only on the supplied prefix. Both the
        # official full packed representation and compact text are supported.
        if llm_features is not None:
            n = llm_features.shape[1]
            if n > x.shape[1]:
                raise ValueError('Text features exceed the packed sequence')
            if (cacheable and text_cache.get('source') is llm_features
                    and text_cache.get('indicator') is indicator):
                projected = text_cache['projected']
            else:
                mask = (indicator[:, :n] == LLM_TOKEN_INDICATOR).unsqueeze(-1)
                projected = self.llm_cond_proj(self.llm_cond_norm(llm_features.to(dtype) * mask)) * mask
                if cacheable:
                    text_cache.clear()
                    text_cache.update(source=llm_features, indicator=indicator, projected=projected)
            if torch.is_grad_enabled():
                h = h + F.pad(projected, (0, 0, 0, x.shape[1] - n))
            else:
                # No full-length zero-padded 4608-channel tensor at 4K.
                h[:, :n].add_(projected)
        if ref_latents is not None:
            if ref_latents.ndim != 3:
                raise ValueError('Reference latents must be a batch of token sequences')
            start = 0 if reference_start is None else reference_start
            length = x.shape[1] if reference_start is None else ref_latents.shape[1]
            end = start + length
            expected = (x.shape[0], length, self.config.ref_in_channels)
            if start < 0 or end > x.shape[1] or tuple(ref_latents.shape) != expected:
                raise ValueError(f'Reference latents must have packed shape {expected}')
            # The edit reference is invariant across all denoising steps.
            if (cacheable and text_cache.get('ref_source') is ref_latents
                    and text_cache.get('ref_indicator') is indicator and text_cache.get('start') == start):
                projected_ref = text_cache['projected_ref']
            else:
                if reference_start is not None and (ref_mask[:, :start].any() | ref_mask[:, end:].any()):
                    raise ValueError('Reference tokens outside the supplied latent range')
                mask = ref_mask[:, start:end]
                projected_ref = self.ref_latent_proj(ref_latents.to(dtype) * mask) * mask
                if cacheable and reference_start is not None:
                    text_cache.update(ref_source=ref_latents, ref_indicator=indicator,
                                      start=start, projected_ref=projected_ref)
            if torch.is_grad_enabled():
                h = h + F.pad(projected_ref, (0, 0, start, x.shape[1] - end))
            else:
                h[:, start:end].add_(projected_ref)
        elif not cacheable or text_cache.get('empty_ref_indicator') is not indicator:
            if bool(ref_mask.any()):
                raise ValueError('Reference tokens require reference latents')
            if cacheable:
                text_cache['empty_ref_indicator'] = indicator

        if torch.is_grad_enabled():
            h = h + self.embed_image_indicator(output_mask.squeeze(-1).long())
            h = h + self.reference_latent_indicator(ref_mask.squeeze(-1).long())
        else:
            # Bound indicator temporaries to 2048 tokens (~18 MiB bf16).
            # Elementwise additions keep the official operation order.
            for start in range(0, h.shape[1], 2048):
                end = start + 2048
                h[:, start:end].add_(self.embed_image_indicator(output_mask[:, start:end, 0].long()))
                h[:, start:end].add_(self.reference_latent_indicator(ref_mask[:, start:end, 0].long()))
        c = self.t_embedding(t)
        if t.ndim == 1:
            c = c.unsqueeze(1)
        c = F.silu(self.adaln_proj(c))
        cos, sin = self.rotary_emb(position_ids)
        h = run_blocks(self, h, branch='cond', attn_mask=_segment_attn_mask(segment_ids),
                       cos=cos.to(h.dtype), sin=sin.to(h.dtype), adaln_input=c)
        return self.final_layer(h, c=c).float()


def load_transformer46(path, device, dtype):
    from .pipeline import _load_transformer_from_file
    return _load_transformer_from_file(Path(path), torch.device(device), dtype,
                                      model_class=Ideogram46Transformer,
                                      config_class=Ideogram46Config)


Ideogram4_6Config = Ideogram46Config
Ideogram4_6Transformer = Ideogram46Transformer
