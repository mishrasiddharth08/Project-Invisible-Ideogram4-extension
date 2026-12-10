from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_ideogram_lora.runtime_lora import RuntimeLoraAdapter, _lora_side_path
from pi_ideogram_forge import adapters46
from test_adapters46 import fixture, lora_state


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('noncontiguous', [False, True])
@torch.no_grad()
def test_chunked_fp32_lora_parity_bounded_rows_and_preserved_base(dtype, noncontiguous):
    torch.manual_seed(41)
    x = torch.randn(37, 2, 8).transpose(0, 1) if noncontiguous else torch.randn(2, 37, 8)
    x = x.to(dtype)
    output = torch.randn(2, 37, 12).to(dtype)
    before = output.clone()
    a, b = torch.randn(3, 8) * .1, torch.randn(12, 3) * .1
    reference = output + (((x.float() @ a.t()) @ b.t()) * -.75).to(dtype)
    budget = 1024
    matrix_rows = []
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.mm.default:
                matrix_rows.append(args[0].shape[0])
            return func(*args, **(kwargs or {}))
    with Observe():
        result = _lora_side_path(x, output, a, b, -.75, budget)
    row_bytes = max(4 * (8 + 3), 4 * (3 + 12), (4 + output.element_size()) * 12)
    assert len(matrix_rows) > 2 and max(matrix_rows) * row_bytes <= budget
    torch.testing.assert_close(result, reference, rtol=1e-6 if dtype == torch.float32 else .01,
                               atol=1e-7 if dtype == torch.float32 else .001)
    assert result.data_ptr() != output.data_ptr()
    assert torch.equal(output, before)


@torch.no_grad()
def test_small_activations_keep_single_pair_without_allocation_loop():
    x, output = torch.randn(1, 2, 8), torch.randn(1, 2, 12)
    a, b = torch.randn(3, 8), torch.randn(12, 3)
    expected = output + ((x @ a.t()) @ b.t())
    with patch.object(torch, 'empty_like', side_effect=AssertionError('small call must not allocate chunk result')):
        actual = _lora_side_path(x, output, a, b, 1., 128 * 1024**2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_budget_scoped_to_46_image_hooks_and_cleanup(tmp_path, monkeypatch):
    pipe, x = fixture()
    model = pipe.conditional_transformer
    path = tmp_path / 'style.safetensors'
    save_file(lora_state(), str(path))
    captured = []
    original = adapters46.RuntimeLoraAdapter
    class Capture(original):
        def __init__(self, *args, activation_budget_bytes=None, **kwargs):
            captured.append(activation_budget_bytes)
            super().__init__(*args, activation_budget_bytes=activation_budget_bytes, **kwargs)
    monkeypatch.setattr(adapters46, 'RuntimeLoraAdapter', Capture)
    before = model.input_proj(x)
    with pytest.raises(InterruptedError):
        with adapters46.applied_adapters(pipe, [{'path': path, 'strength': 1}]):
            assert not torch.equal(model.input_proj(x), before)
            raise InterruptedError()
    assert captured == [128 * 1024**2]
    assert not model.input_proj._forward_hooks
    assert torch.equal(model.input_proj(x), before)
    ordinary = RuntimeLoraAdapter(model, lora_state())
    assert ordinary._activation_budget_bytes is None
