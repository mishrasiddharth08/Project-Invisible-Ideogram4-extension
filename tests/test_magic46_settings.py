from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from pi_ideogram_forge.magic46_settings import (ADAPTER_KEY, ENABLED_KEY,
    resolve_magic46, resolve_magic46_request)

NAME = 'qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors'


def request(prompt='a cat', **options):
    return SimpleNamespace(prompt=prompt, override_settings=options)


def adapter(tmp_path, sub=''):
    path = tmp_path / 'models' / 'Lora' / sub / NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path.resolve()


def test_optional_local_setting_and_exact_selection(tmp_path):
    path = adapter(tmp_path)
    roots = [tmp_path / 'models']
    assert resolve_magic46(request(), roots) is None
    assert resolve_magic46(request(**{ENABLED_KEY: True}), roots) == path
    assert resolve_magic46(request(**{ENABLED_KEY: True, ADAPTER_KEY: NAME}), roots) == path
    with pytest.raises(ValueError, match='not found'):
        resolve_magic46(request(**{ENABLED_KEY: True, ADAPTER_KEY: 'missing'}), roots)
    adapter(tmp_path, 'second')
    with pytest.raises(ValueError, match='Multiple'):
        resolve_magic46(request(**{ENABLED_KEY: True}), roots)
    with pytest.raises(ValueError, match='Multiple'):
        resolve_magic46(request(**{ENABLED_KEY: True, ADAPTER_KEY: NAME}), roots)
    assert resolve_magic46(request(**{ENABLED_KEY: True, ADAPTER_KEY: str(path)}), roots) == path


def test_missing_and_invalid_settings(tmp_path):
    with pytest.raises(ValueError, match='No local'):
        resolve_magic46(request(**{ENABLED_KEY: True}), [tmp_path])
    with pytest.raises(ValueError, match='true or false'):
        resolve_magic46(request(**{ENABLED_KEY: 'false'}), [tmp_path])


def test_native_tag_and_alias_clean_prompt(tmp_path, monkeypatch):
    path = adapter(tmp_path)
    roots = [tmp_path / 'models']
    value = SimpleNamespace(filename=str(path), alias='Magic Caption')
    monkeypatch.setitem(sys.modules, 'networks', SimpleNamespace(available_network_aliases={'Magic Caption': value}))
    for name in (NAME, Path(NAME).stem, 'Magic Caption'):
        selected, clean = resolve_magic46_request(request(f'green coat <lora:{name}:1>'), roots)
        assert selected == path
        assert clean == 'green coat'
    for weight in ('0.5', 'nan', '-1', '2'):
        with pytest.raises(ValueError, match='weight 1'):
            resolve_magic46_request(request(f'a cat <lora:{path.stem}:{weight}>'), roots)
    other = path.with_name('style.safetensors')
    other.touch()
    with pytest.raises(ValueError, match='Other image/style'):
        resolve_magic46_request(request('cat <lora:style:1>'), roots)
    with pytest.raises(ValueError, match='multiple LoRA'):
        resolve_magic46_request(request(f'cat <lora:{path.stem}:1> <lora:style:1>'), roots)
