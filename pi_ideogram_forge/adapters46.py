"""Scoped image LoRA/LoKr for the Ideogram 4.6 conditional DiT.

Only native fused-QKV linear-module targets are supported. Shared 4.0 style
targets can transfer structurally, with no promise about visual quality.
Unconditional, unverified distillation, gray-bypass, text-encoder, DoRA, convolutional,
CP/Tucker and split-QKV layouts are refused. LoKr supports full factors and
ordinary matrix-decomposed factors using the standard W_a @ W_b convention.
Base weights are never merged or requantized; FP16/BF16 activation hooks also
work on quantized linears, regardless of the text encoder's quantization.
"""
from contextlib import ExitStack, contextmanager
import math
import hashlib
from functools import lru_cache
from pathlib import Path
import re

import torch
from safetensors.torch import load_file

from pi_ideogram_lora.ideogram4_lora import (
    _normalize_key, read_safetensors_header, resolve_module_path, classify_adapter, _adapter_config,
)
from pi_ideogram_lora.runtime_lora import RuntimeLoraAdapter

_TAGS = re.compile(r'<(lora|lyco|lokr):([^<>]+)>', re.IGNORECASE)
_TARGET = re.compile(r'^(?:layers\.\d+\.(?:attention\.(?:qkv|o)|feed_forward\.w[123]|adaln_modulation)'
                     r'|input_proj|ref_latent_proj|llm_cond_proj|adaln_proj'
                     r'|t_embedding\.mlp_(?:in|out)|final_layer\.(?:linear|adaln_modulation))$')

# akhaliq/Ideogram-4.6-dev-TurboTime documents an experimental cross-version
# transfer of this exact upstream file. It is NOT a new 4.6-trained adapter.
# The normal 12-step model recipe stays unchanged; users explicitly add its
# tag and choose 4 steps (2 is experimental, 8 more conservative).
TURBOTIME46_TRANSFER_SIZE = 846778576
TURBOTIME46_TRANSFER_SHA256 = 'e44a95e54b417d90492538f0bdfdb73be4f2234399035a10fa53f534399672ef'


@lru_cache(maxsize=16)
def _transfer_digest(path, size, modified, created):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verified_turbotime46_transfer(path):
    """Only the publisher's exact fused-QKV transfer file is whitelisted."""
    try:
        path = Path(path).resolve()
        stat = path.stat()
        return (stat.st_size == TURBOTIME46_TRANSFER_SIZE and
                _transfer_digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                == TURBOTIME46_TRANSFER_SHA256)
    except OSError:
        return False


def _identity(path, header):
    keys = [key for key in header if key != '__metadata__']
    if not keys or any(_normalize_key(key) is None for key in keys):
        raise ValueError(f'{path.name}: unsupported adapter tensors/layout; only complete LoRA or ordinary LoKr pairs are supported')
    if any('text_encoder' in key or 'lora_te' in key for key in keys):
        raise ValueError(f'{path.name}: image adapters must target the DiT, not the text encoder')
    meta = header.get('__metadata__') or {}
    kind = classify_adapter(path)['kind']
    identity = ' '.join(str(meta.get(key, '')) for key in ('ss_output_name', 'name', 'title')).lower()
    if 'ideogram_turbo' in identity or 'turbotime' in identity:
        kind = 'turbo_time'
    transfer = kind == 'turbo_time' and verified_turbotime46_transfer(path)
    if kind in ('uncond_replacement', 'turbo_time', 'gray_bypass') and not transfer:
        raise ValueError(f'{path.name}: this {kind} adapter is for the 4.0 sampling recipe and cannot run as a 4.6 image adapter')
    config = _adapter_config(path)
    if any(config.get(key) for key in ('use_dora', 'use_rslora', 'fan_in_fan_out', 'rank_pattern', 'alpha_pattern', 'modules_to_save')):
        raise ValueError(f'{path.name}: unsupported PEFT scaling/decomposition configuration')
    if config.get('bias', 'none') != 'none':
        raise ValueError(f'{path.name}: adapter bias updates are unsupported')
    base = str(meta.get('ss_base_model_version', '')).lower()
    if any(token in base for token in ('sdxl', 'stable-diffusion', 'flux', 'qwen-image', 'wan')):
        raise ValueError(f'{path.name}: adapter metadata names a different model family')
    return 'turbotime46_transfer' if transfer else None


def parse_image_adapters(prompt, models_roots):
    """Remove image tags; retain the existing optional Magic Prompt tag."""
    from .magic46_settings import _files, _is_magic, _resolve_named
    from .lora import _safetensors_alias
    from .te_adapters46 import is_te_header
    files = None
    specs = []
    def replace(match):
        nonlocal files
        body = match.group(2).strip()
        name, separator, strength = body.rpartition(':')
        if not separator:
            name, strength = body, '1'
        try:
            value = float(strength)
        except ValueError:
            raise ValueError('Image adapter strength must be one finite number') from None
        if not name or not math.isfinite(value):
            raise ValueError('Image adapter needs a name and finite strength')
        if files is None:
            files = _files(models_roots)
        try:
            path = _resolve_named(name, files)
        except ValueError as error:
            if str(error).startswith('Multiple local'):
                raise ValueError(str(error).replace('Magic Prompt', 'Image')) from None
            aliases = [path for path in files if (_safetensors_alias(path) or '').casefold() == name.casefold()]
            if len(aliases) != 1:
                raise ValueError(str(error).replace('Magic Prompt', 'Image')) from None
            path = aliases[0]
        if _is_magic(path):
            return match.group(0)
        header = read_safetensors_header(path)
        keys = [key for key in header if key != '__metadata__']
        if is_te_header(header):
            if any(key.startswith(('diffusion_model.', 'model.diffusion_model.')) for key in keys):
                raise ValueError(f'{path.name}: mixed DiT/text-encoder adapter files are unsupported; use separate adapters')
            return match.group(0)  # The separate conditioning-TE resolver owns it.
        recipe = _identity(path, header)
        if recipe and value != 1.0:
            raise ValueError('The experimental TurboTime 4.6 transfer requires adapter strength 1.0')
        spec = {'path': path, 'strength': value, 'name': name}
        if recipe:
            spec['recipe'] = recipe
        specs.append(spec)
        return ''
    clean = _TAGS.sub(replace, str(prompt))
    return clean.strip(), specs


def _validated_state(path, model, *, target_pattern=_TARGET, identity_validator=_identity, state_transform=None):
    header = read_safetensors_header(path)
    identity_validator(path, header)
    state = load_file(str(path), device='cpu')
    if state_transform is not None:
        state = state_transform(state)
    groups = {}
    modules = dict(model.named_modules())
    known = set(modules)
    resolved = {}
    for key, tensor in state.items():
        raw, side = _normalize_key(key)
        if raw not in resolved:
            resolved[raw] = resolve_module_path(raw, known)
        path_name = resolved[raw]
        if path_name is None or not target_pattern.fullmatch(path_name):
            raise ValueError(f'{path.name}: unsupported/missing adapter linear target {raw}')
        group = groups.setdefault(path_name, {})
        if side in group:
            raise ValueError(f'{path.name}: duplicate tensor for {path_name}.{side}')
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError(f'{path.name}: non-finite or non-floating adapter tensor {key}')
        group[side] = tensor
    normalized = {}
    expected = 0
    scales = {}
    config_alpha = _adapter_config(path).get('lora_alpha') if identity_validator is _identity else None
    for target, sides in groups.items():
        module = modules[target]
        in_features, out_features = getattr(module, 'in_features', None), getattr(module, 'out_features', None)
        if in_features is None or out_features is None:
            raise ValueError(f'{path.name}: {target} is not a supported linear target')
        alpha = sides.get('ALPHA')
        if alpha is not None and (alpha.numel() != 1 or float(alpha) <= 0):
            raise ValueError(f'{path.name}: invalid alpha for {target}')
        core = set(sides) - {'ALPHA'}
        if core == {'A', 'B'}:
            a, b = sides['A'], sides['B']
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] < 1 or b.shape != (out_features, a.shape[0]) or a.shape[1] != in_features:
                raise ValueError(f'{path.name}: LoRA shape mismatch for {target}')
            normalized[target + '.lora_A.weight'] = a
            normalized[target + '.lora_B.weight'] = b
            if alpha is None and config_alpha is not None:
                value = float(config_alpha)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f'{path.name}: invalid configured LoRA alpha')
                alpha = torch.tensor(value)
            if alpha is not None:
                normalized[target + '.alpha'] = alpha
        else:
            if not core <= {'W1', 'W2', 'W1A', 'W1B', 'W2A', 'W2B'}:
                raise ValueError(f'{path.name}: unsupported mixed/CP/decomposed adapter at {target}')
            factors, rank = [], None
            for side in ('W1', 'W2'):
                full, a, b = sides.get(side), sides.get(side + 'A'), sides.get(side + 'B')
                if full is not None:
                    if a is not None or b is not None or full.ndim != 2:
                        raise ValueError(f'{path.name}: ambiguous/non-matrix LoKr factor at {target}')
                    factors.append(full.float())
                else:
                    if a is None or b is None or a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or b.shape[0] < 1:
                        raise ValueError(f'{path.name}: incomplete LoKr factor at {target}')
                    rank = b.shape[0]
                    factors.append(a.float() @ b.float())
            w1, w2 = factors
            if w1.shape[0] * w2.shape[0] != out_features or w1.shape[1] * w2.shape[1] != in_features:
                raise ValueError(f'{path.name}: LoKr shape mismatch for {target}')
            scale = float(alpha) / rank if alpha is not None and rank is not None else 1.0
            # LyCORIS uses a large positive alpha sentinel for no scaling.
            if scale > 100:
                scale = 1.0
            normalized[target + '.lokr_w1'] = w1
            normalized[target + '.lokr_w2'] = w2
            scales[target] = scale
        expected += 1
    if not expected:
        raise ValueError(f'{path.name}: adapter contains no supported targets')
    return normalized, expected, scales


@contextmanager
def applied_adapters(pipe, specs, *, reuse_text=False):
    """Validate the complete set first; remove every hook even on interruption."""
    if not specs:
        yield
        return
    model = pipe.conditional_transformer
    if model is None or not hasattr(model, 'ref_latent_proj') or not hasattr(model, 'reference_latent_indicator'):
        raise ValueError('Image adapters require the loaded native Ideogram 4.6 DiT')
    adapters = []
    for spec in specs:
        path = Path(spec['path'])
        strength = float(spec['strength'])
        if not math.isfinite(strength):
            raise ValueError('Image adapter strength must be finite')
        recipe = _identity(path, read_safetensors_header(path))
        if recipe:
            if strength != 1.0:
                raise ValueError('The experimental TurboTime 4.6 transfer requires adapter strength 1.0')
            print('[Invisible-I46] Experimental TurboTime cross-version transfer (verified SHA256), '
                  'strength 1; use 4 steps, CFG-free Euler and the native 4.6 schedule. '
                  'Two-step previews can lose text detail and edit fidelity.')
        state, expected, scales = _validated_state(path, model)
        device = getattr(pipe, 'device', None)
        memory = getattr(pipe, 'memory', None)
        streamed = id(model) in getattr(memory, '_streamed_models', set())
        factor_device = device if device is not None and not streamed else None
        adapter = RuntimeLoraAdapter(model, state, strength=strength, name=path.stem,
                                     factor_device=factor_device,
                                     activation_budget_bytes=128 * 1024**2)
        if adapter._skipped or len(adapter._pairs) + len(adapter._lokr) != expected:
            raise ValueError(f'{path.name}: not every requested adapter target can run on this DiT')
        for target, scale in scales.items():
            w1, w2, _ = adapter._lokr[target]
            adapter._lokr[target] = (w1, w2, scale)
        adapters.append((adapter, expected))
    try:
        with ExitStack() as stack:
            for adapter, expected in adapters:
                # Register cleanup before install so a partial install cannot leak.
                stack.callback(adapter.remove)
                if adapter.install() != expected:
                    raise ValueError('Could not install every requested image adapter target')
                stack.enter_context(adapter.active())
            # These hooks belong exclusively to the image transformer. Qwen's
            # own adapters still invalidate its cache on both entry and exit.
            if not reuse_text:
                pipe._prompt_feature_cache = None
            yield
    finally:
        if not reuse_text:
            pipe._prompt_feature_cache = None
