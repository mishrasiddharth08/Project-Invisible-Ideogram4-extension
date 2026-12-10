"""CPU numerical checks of the I46-only optional attention router."""
from types import SimpleNamespace
import sys

import pytest
import torch
from torch.nn import functional as F

from pi_ideogram_lib import kernels46


class CudaView:
    """Only device metadata is mocked; all transposes/math use real CPU tensors."""
    def __init__(self, tensor):
        self.tensor = tensor
        self.device = torch.device('cuda', 0)
        self.dtype, self.shape = tensor.dtype, tensor.shape

    def transpose(self, *args):
        return self.tensor.transpose(*args)


@pytest.fixture(autouse=True)
def isolated_attention(monkeypatch):
    monkeypatch.setattr(kernels46, '_flash_unavailable', set())
    loader = kernels46._flash_attention
    loader.cache_clear()
    monkeypatch.delenv('PI_I46_FLASH_ATTENTION', raising=False)
    yield
    loader.cache_clear()


def tensors(head=256, dtype=torch.bfloat16, cuda=True):
    torch.manual_seed(28)
    values = [torch.randn(1, 2, 3, head).to(dtype) for _ in range(3)]
    return [CudaView(t) for t in values] if cuda else values


def unwrap(value):
    return value.tensor if isinstance(value, CudaView) else value


def host(name):
    return SimpleNamespace(__name__=name)


def fallback(q, k, v, attn_mask=None):
    return F.scaled_dot_product_attention(*map(unwrap, (q, k, v)), attn_mask=attn_mask)


def flash(q, k, v, causal):
    assert causal is False
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                        v.transpose(1, 2)).transpose(1, 2)


def test_sage_256_routes_installed_flash_preserving_computation(monkeypatch):
    calls = []
    monkeypatch.setattr(kernels46, 'selected_backend', lambda: host('attention_sage'))
    def recorded(*args, **kwargs):
        calls.append(args[0].shape)
        return flash(*args, **kwargs)
    monkeypatch.setattr(kernels46, '_flash_attention', lambda: recorded)
    monkeypatch.setattr(kernels46, 'ideogram_attention', lambda *a, **k: pytest.fail('unexpected fallback'))
    q, k, v = tensors()
    torch.testing.assert_close(kernels46.attention46(q, k, v), fallback(q, k, v), rtol=0, atol=0)
    assert calls == [torch.Size([1, 3, 2, 256])]


@pytest.mark.parametrize('choice,head,dtype,cuda,masked,disabled', [
    ('attention_sage', 128, torch.bfloat16, True, False, False),
    ('attention_sage', 256, torch.float32, True, False, False),
    ('attention_sage', 256, torch.bfloat16, False, False, False),
    ('attention_sage', 256, torch.bfloat16, True, True, False),
    ('attention_sage', 256, torch.bfloat16, True, False, True),
    ('attention_pytorch', 256, torch.bfloat16, True, False, False),
    ('attention_xformers', 256, torch.bfloat16, True, False, False),
    ('attention_flash', 256, torch.bfloat16, True, False, False),
])
def test_masks_non256_cpu_dtype_and_unrelated_host_choices_preserved(monkeypatch, choice, head, dtype, cuda, masked, disabled):
    monkeypatch.setattr(kernels46, 'selected_backend', lambda: host(choice))
    monkeypatch.setattr(kernels46, '_flash_attention', lambda: pytest.fail('optional kernel must not be queried'))
    calls = []
    def recorded(q, k, v, attn_mask=None):
        calls.append(attn_mask)
        return fallback(q, k, v, attn_mask)
    monkeypatch.setattr(kernels46, 'ideogram_attention', recorded)
    if disabled: monkeypatch.setenv('PI_I46_FLASH_ATTENTION', '0')
    q, k, v = tensors(head, dtype, cuda)
    mask = torch.tensor([[True, False, True]]).expand(3, 3) if masked else None
    torch.testing.assert_close(kernels46.attention46(q, k, v, mask), fallback(q, k, v, mask), rtol=0, atol=0)
    assert len(calls) == 1 and calls[0] is mask


@pytest.mark.parametrize('error', [None, NotImplementedError('unsupported'), RuntimeError('kernel unavailable'), ValueError('shape')])
def test_missing_or_optional_kernel_error_falls_back_exactly(monkeypatch, error):
    monkeypatch.setattr(kernels46, 'selected_backend', lambda: host('attention_sage'))
    def unavailable(*args, **kwargs):
        raise error
    monkeypatch.setattr(kernels46, '_flash_attention', lambda: None if error is None else unavailable)
    monkeypatch.setattr(kernels46, 'ideogram_attention', fallback)
    q, k, v = tensors()
    expected = fallback(q, k, v)
    torch.testing.assert_close(kernels46.attention46(q, k, v), expected, rtol=0, atol=0)
    torch.testing.assert_close(kernels46.attention46(q, k, v), expected, rtol=0, atol=0)
    assert bool(kernels46._flash_unavailable) == (error is not None)


def test_optional_import_missing_and_cuda_oom_propagates(monkeypatch):
    monkeypatch.setitem(sys.modules, 'flash_attn', None)
    assert kernels46._flash_attention() is None
    monkeypatch.setattr(kernels46, 'selected_backend', lambda: host('attention_sage'))
    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError('test oom')
    monkeypatch.setattr(kernels46, '_flash_attention', lambda: oom)
    monkeypatch.setattr(kernels46, 'ideogram_attention', lambda *a, **k: pytest.fail('OOM cannot trigger fallback'))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        kernels46.attention46(*tensors())
    assert not kernels46._flash_unavailable
