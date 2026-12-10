"""Scoped Qwen conditioning LoRA/ordinary LoKr; separate from Magic Prompt."""
from contextlib import ExitStack, contextmanager
import json
import math
from pathlib import Path
import re

from torch import nn
from pi_ideogram_lora.ideogram4_lora import read_safetensors_header, _normalize_key
from pi_ideogram_lora.runtime_lora import RuntimeLoraAdapter
from .adapters46 import _TAGS, _validated_state

_TARGET = re.compile(r'^language_model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$')


def is_te_header(header):
    keys = [key for key in header if key != '__metadata__']
    return any(key.startswith(('text_encoders.', 'text_encoder.', 'lora_te_', 'lora_te1_'))
               or _map_key(key).startswith(('language_model.', 'visual.', 'lm_head.'))
               for key in keys)


def _map_key(key):
    for prefix in ('text_encoders.transformer.', 'text_encoder.', 'base_model.model.'):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    if key.startswith('model.language_model.'):
        key = key[len('model.'):]
    elif key.startswith('model.layers.'):
        key = 'language_model.' + key[len('model.'):]
    for prefix in ('lora_te1_', 'lora_te_'):
        if key.startswith(prefix):
            key = key[len(prefix):]
            if not key.startswith('language_model_'):
                key = 'language_model_' + key
            break
    return key


def _config(path):
    source = path.parent / 'adapter_config.json'
    return json.loads(source.read_text(encoding='utf-8')) if source.is_file() else {}


def _identity(path, header):
    keys = [key for key in header if key != '__metadata__']
    if not keys or not is_te_header(header):
        raise ValueError(f'{path.name}: this is not an identified Qwen text-conditioning adapter')
    for key in keys:
        mapped = _map_key(key)
        if _normalize_key(mapped) is None:
            raise ValueError(f'{path.name}: unsupported Qwen adapter tensor {key}')
        if any(part in mapped for part in ('visual.', 'lm_head.', 'embed_tokens.', '.norm.')):
            raise ValueError(f'{path.name}: conditioning adapters support language-layer linears only; vision/head/embedding/norm targets are unsupported')
    cfg = _config(path)
    if any(cfg.get(key) for key in ('use_dora', 'use_rslora', 'fan_in_fan_out', 'rank_pattern', 'alpha_pattern')):
        raise ValueError(f'{path.name}: unsupported PEFT scaling/decomposition configuration')
    if cfg.get('bias', 'none') != 'none':
        raise ValueError(f'{path.name}: adapter bias updates are unsupported')


def _transform(path, state):
    result = {}
    for key, tensor in state.items():
        mapped = _map_key(key)
        if mapped in result:
            raise ValueError(f'{path.name}: duplicate remapped text adapter key {mapped}')
        result[mapped] = tensor
    alpha = _config(path).get('lora_alpha')
    if alpha is not None:
        import torch
        groups = {}
        for key in result:
            raw, side = _normalize_key(key)
            groups.setdefault(raw, set()).add(side)
        for raw, sides in groups.items():
            if {'A', 'B'} <= sides and 'ALPHA' not in sides:
                result[raw + '.alpha'] = torch.tensor(float(alpha))
    return result


def parse_te_adapters(prompt, model_roots):
    from .magic46_settings import _files, _is_magic, _resolve_named
    from .lora import _safetensors_alias
    specs = []
    files = None
    def replace(match):
        nonlocal files
        body = match.group(2).strip()
        name, separator, value = body.rpartition(':')
        if not separator:
            name, value = body, '1'
        try:
            strength = float(value)
        except ValueError:
            raise ValueError('Text adapter strength must be one finite number') from None
        if not name or not math.isfinite(strength):
            raise ValueError('Text adapter needs a name and finite strength')
        if files is None:
            files = _files(model_roots)
        try:
            path = _resolve_named(name, files)
        except ValueError as error:
            aliases = [path for path in files if (_safetensors_alias(path) or '').casefold() == name.casefold()]
            if len(aliases) != 1:
                raise ValueError(str(error).replace('Magic Prompt', 'Text conditioning')) from None
            path = aliases[0]
        if _is_magic(path):
            return match.group(0)
        _identity(path, read_safetensors_header(path))
        specs.append(dict(path=path, name=name, strength=strength))
        return ''
    return _TAGS.sub(replace, str(prompt)).strip(), specs


@contextmanager
def applied_te_adapters(pipe, specs):
    if not specs:
        yield
        return
    model = pipe.text_encoder.model
    if model is None or getattr(model, 'language_model', None) is None:
        raise ValueError('Qwen conditioning adapters need the loaded Qwen3-VL-8B encoder')
    if id(model) in getattr(pipe.memory, '_streamed_models', set()):
        raise ValueError('Qwen conditioning adapters currently require a resident encoder; block streaming is unsupported')
    prepared = []
    for spec in specs:
        path = Path(spec['path'])
        strength = float(spec['strength'])
        if not math.isfinite(strength):
            raise ValueError('Text adapter strength must be finite')
        state, expected, scales = _validated_state(path, model, target_pattern=_TARGET,
            identity_validator=_identity, state_transform=lambda state: _transform(path, state))
        from pi_ideogram_lib.magic46 import _supported_quant_linear
        targets = {_normalize_key(key)[0] for key in state}
        for target in targets:
            module = model.get_submodule(target)
            if not isinstance(module, nn.Linear) and not _supported_quant_linear(module):
                raise ValueError(f'{path.name}: unsupported Qwen linear backend at {target}')
        adapter = RuntimeLoraAdapter(model, state, strength=strength, name=path.stem)
        if adapter._skipped or len(adapter._pairs) + len(adapter._lokr) != expected:
            raise ValueError(f'{path.name}: not every Qwen adapter target can run')
        for target, scale in scales.items():
            w1, w2, _ = adapter._lokr[target]
            adapter._lokr[target] = (w1, w2, scale)
        prepared.append((adapter, expected))
    try:
        with ExitStack() as stack:
            for adapter, expected in prepared:
                stack.callback(adapter.remove)
                if adapter.install() != expected:
                    raise ValueError('Could not install every text-conditioning adapter target')
                stack.enter_context(adapter.active())
            pipe._prompt_feature_cache = None
            yield
    finally:
        pipe._prompt_feature_cache = None
