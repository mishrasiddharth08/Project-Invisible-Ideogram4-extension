"""Optional local Magic Prompt selection; no downloads or model mutations."""
from __future__ import annotations

from pathlib import Path
import re
import sys

ENABLED_KEY = 'pi_i46_magic_prompt_enabled'
ADAPTER_KEY = 'pi_i46_magic_prompt_adapter'


def _files(model_roots):
    folders = []
    for item in model_roots:
        root = Path(item)
        if root.name.casefold() in ('lora', 'loras'):
            folders.append(root)
        elif root.is_dir():
            folders.extend(p for p in root.iterdir() if p.is_dir() and p.name.casefold() in ('lora', 'loras'))
    try:
        from modules import shared
        custom = getattr(shared.cmd_opts, 'lora_dir', None)
        if custom: folders.append(Path(custom))
    except (ImportError, AttributeError):
        pass
    return sorted({p.resolve() for folder in folders if folder.is_dir()
                   for p in folder.rglob('*.safetensors')}, key=lambda p: str(p).casefold())


def _is_magic(path):
    name = re.sub(r'[^a-z0-9]', '', path.stem.casefold())
    return 'magicprompt' in name and 'ideogram' in name and '46' in name


def _option(p, key, default):
    overrides = getattr(p, 'override_settings', None) or {}
    if key in overrides:
        return overrides[key]
    try:
        from modules import shared
        return (getattr(shared.opts, 'data', None) or {}).get(key, default)
    except (ImportError, AttributeError):
        return default


def _resolve_named(name, files):
    normalized = str(name).replace('\\', '/').casefold()
    matches = {p for p in files if normalized in
               (p.name.casefold(), p.stem.casefold(), p.as_posix().casefold())
               or p.as_posix().casefold().endswith('/' + normalized)}
    # Forge's native alias can differ from the filename (ss_output_name metadata).
    networks = sys.modules.get('networks')
    if networks:
        for attr in ('available_networks', 'available_network_aliases'):
            for key, value in (getattr(networks, attr, None) or {}).items():
                aliases = {str(key).casefold(), str(getattr(value, 'alias', '')).casefold()}
                if normalized in aliases:
                    filename = getattr(value, 'filename', None)
                    if filename:
                        candidate = Path(filename).resolve()
                        if candidate in files: matches.add(candidate)
    if not matches:
        raise ValueError(f"Magic Prompt adapter '{name}' was not found in the local LoRA folders. Select its exact filename in Settings.")
    if len(matches) != 1:
        raise ValueError(f"Multiple local Magic Prompt adapters match '{name}'. Select a unique filename or full local path.")
    return matches.pop()


def resolve_magic46(p, model_roots):
    """Resolve optional saved/API selection, with request overrides taking priority."""
    enabled = _option(p, ENABLED_KEY, False)
    if not isinstance(enabled, bool):
        raise ValueError(f'{ENABLED_KEY} must be true or false')
    if not enabled:
        return None
    files = _files(model_roots)
    selected = str(_option(p, ADAPTER_KEY, '') or '').strip()
    if selected:
        return _resolve_named(selected, files)
    matches = [p for p in files if _is_magic(p)]
    if len(matches) != 1:
        problem = 'No local' if not matches else 'Multiple local'
        raise ValueError(f'{problem} Ideogram 4.6 Magic Prompt adapters found. Select the exact local LoRA filename in Settings; nothing is downloaded.')
    return matches[0]


def resolve_magic46_request(p, model_roots, *, prompt=None):
    """Return (adapter, clean prompt); a native Magic Prompt LoRA tag also enables it."""
    if prompt is None:
        prompt = str(getattr(p, 'prompt', '') or '')
    tags = list(re.finditer(r'<lora:([^<>]+)>', prompt, flags=re.IGNORECASE))
    if not tags:
        if '<lyco:' in prompt.casefold():
            raise ValueError('LyCORIS tags are unsupported for Ideogram 4.6 Magic Prompt.')
        return resolve_magic46(p, model_roots), prompt
    if len(tags) != 1:
        raise ValueError('Select one Magic Prompt adapter tag; multiple LoRA tags are unsupported for Ideogram 4.6.')
    spec = tags[0].group(1)
    name, separator, weight = spec.rpartition(':')
    try:
        valid_weight = bool(separator) and float(weight) == 1.0
    except ValueError:
        valid_weight = False
    if not valid_weight:
        raise ValueError('Magic Prompt supports only adapter weight 1. Use <lora:exact-name:1>.')
    selected = _resolve_named(name, _files(model_roots))
    if not _is_magic(selected):
        raise ValueError('This is not an identified Ideogram 4.6 Magic Prompt adapter. Other image/style LoRA tags are unsupported in the 4.6 workflow.')
    configured = resolve_magic46(p, model_roots)
    if configured is not None and configured != selected:
        raise ValueError('The Magic Prompt tag and Settings select different adapters. Select the same adapter or turn the setting off.')
    clean = (prompt[:tags[0].start()] + prompt[tags[0].end():]).strip()
    if not clean:
        raise ValueError('Write a prompt alongside the Magic Prompt adapter tag.')
    if '<lyco:' in clean.casefold():
        raise ValueError('Other adapter tags are unsupported for Ideogram 4.6 Magic Prompt.')
    return selected, clean


def adapter_choices():
    from .paths import models_dirs
    return ['', *[str(p) for p in _files(models_dirs()) if _is_magic(p)]]


def register_magic46_settings(shared, gr):
    section = ('pi_i46_magic_prompt', 'Ideogram 4.6 Magic Prompt')
    for name, info in (
        (ENABLED_KEY, shared.OptionInfo(False, 'Enable local Magic Prompt enhancement', section=section)
         .info('Optional: expands your prompt with the selected local adapter. No files are downloaded.')),
        (ADAPTER_KEY, shared.OptionInfo('', 'Magic Prompt adapter (blank = auto-detect)', gr.Dropdown,
         lambda: {'choices': adapter_choices()}, section=section)),
    ):
        info.category_id = 'sd'
        if name not in shared.opts.data_labels:
            shared.opts.add_option(name, info)
