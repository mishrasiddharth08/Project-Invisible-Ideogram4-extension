"""Memory-bounded decode through Forge's own overlapping tile implementation.

Tiles change GroupNorm/global-attention context, so pixel equivalence is not
claimed. Auto estimates activation memory and recovers from full-decode CUDA OOM.
"""
from __future__ import annotations

import gc
import logging

import torch
from PIL import Image

MODE_KEY = 'pi_i46_vae_decode_mode'
logger = logging.getLogger(__name__)


def mode(request=None):
    try:
        from modules import shared
        value = (getattr(shared.opts, 'data', {}) or {}).get(MODE_KEY, 'Auto')
    except (ImportError, AttributeError):
        value = 'Auto'
    overrides = getattr(request, 'override_settings', None) or {}
    value = overrides.get(MODE_KEY, value)
    if value not in ('Auto', 'Always tiled', 'Never tiled'):
        raise ValueError('Ideogram 4.6 VAE decode mode must be Auto, Always tiled or Never tiled')
    return value


def should_tile(device, height, width, dtype, selected, batch_size=1):
    if selected != 'Auto':
        return selected == 'Always tiled'
    if torch.device(device).type != 'cuda':
        return height * width > 2048 * 2048
    try:
        free, _ = torch.cuda.mem_get_info(device)
        # Driver free memory excludes reusable blocks in PyTorch's allocator.
        reusable = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        free += reusable
    except (RuntimeError, ValueError):
        return height * width > 2048 * 2048
    # Twelve concurrently retained equivalents of 128-channel full-size features.
    # This deliberately overestimates; CUDA conv workspaces also consume memory.
    estimate = batch_size * height * width * 128 * torch.tensor([], dtype=dtype).element_size() * 12
    return estimate > free * 0.75


def _native_tiles(latents, decoder):
    from backend.patcher.vae import tiled_scale
    return tiled_scale(latents, decoder, tile_x=64, tile_y=64, overlap=16,
                       upscale_amount=8, out_channels=3, output_device='cpu')


def decode(pipe, z, *, grid_h, grid_w, selected=None):
    patch = pipe.config.patch_size
    height = grid_h * patch * pipe.config.ae_scale_factor
    width = grid_w * patch * pipe.config.ae_scale_factor
    selected = selected or mode()
    tiled = should_tile(pipe.device, height, width, pipe.dtype, selected, z.shape[0])
    pipe._vae_decode_mode = 'Forge tiled 64 / overlap 16' if tiled else 'full frame'
    if not tiled:
        from .pipeline import Ideogram4Pipeline
        try:
            return Ideogram4Pipeline._decode(pipe, z, grid_h=grid_h, grid_w=grid_w)
        except torch.cuda.OutOfMemoryError:
            if selected != 'Auto' or torch.device(pipe.device).type != 'cuda':
                raise
        # Leave the exception handler first: its traceback retains failed tensors.
        gc.collect()
        with torch.cuda.device(pipe.device):
            torch.cuda.empty_cache()
        logger.warning('Full VAE decode exhausted CUDA memory; retrying with Forge tiles')
        pipe._vae_decode_mode = 'Forge tiled 64 / overlap 16'
    z = z * pipe.latent_scale + pipe.latent_shift
    channels = z.shape[-1] // (patch * patch)
    latents = z.reshape(z.shape[0], grid_h, grid_w, patch, patch, channels)
    latents = latents.permute(0, 5, 1, 3, 2, 4).reshape(z.shape[0], channels,
                grid_h * patch, grid_w * patch).to(pipe.dtype)
    print('[Invisible-I4] High-resolution decode: native Forge 64-latent tiles, overlap 16; tile boundaries can change pixels')
    decoded = _native_tiles(latents, pipe.autoencoder.decoder).float().clamp(-1, 1)
    pixels = ((decoded + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(arr) for arr in pixels]


def register_settings(shared, gr):
    if MODE_KEY not in shared.opts.data_labels:
        info = shared.OptionInfo('Auto', 'Ideogram 4.6 VAE decode mode', gr.Dropdown,
            {'choices': ['Auto', 'Always tiled', 'Never tiled']},
            section=('pi_i46_high_resolution', 'Ideogram 4.6 high resolution'))
        info.category_id = 'sd'
        shared.opts.add_option(MODE_KEY, info.info('Auto tiles when estimated decode memory exceeds available VRAM. Tiled decoding can change image pixels.'))
