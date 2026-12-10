from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_ideogram_lib import kernels46
from pi_ideogram_lib.modeling_ideogram4 import Ideogram4Config, Ideogram4Transformer, Ideogram4TransformerBlock
from pi_ideogram_lib.modeling_ideogram46 import Ideogram46Config, Ideogram46Transformer, Ideogram46TransformerBlock


@torch.no_grad()
def test_kernel_cpu_and_missing_backend_fallback_and_oom():
    torch.manual_seed(2)
    x, residual, gate = torch.randn(2, 7, 32), torch.randn(2, 7, 32), torch.randn(2, 1, 32)
    weight = torch.randn(32)
    reference = residual + gate * F.rms_norm(x, (32,), weight, 1e-5)
    torch.testing.assert_close(kernels46.rms_gated_residual(x, weight, residual, gate, 1e-5), reference, rtol=0, atol=0)
    with patch.object(kernels46, '_eligible', return_value=True):
        with patch.object(kernels46.importlib, 'import_module', side_effect=ImportError('missing')):
            torch.testing.assert_close(kernels46.rms_gated_residual(x, weight, residual, gate, 1e-5), reference)
        def kernel(a, w, r, g, eps):
            return r + g * F.rms_norm(a, w.shape, w, eps)
        with patch.object(kernels46, '_kernel', return_value=kernel):
            torch.testing.assert_close(kernels46.rms_gated_residual(x, weight, residual, gate, 1e-5), reference, rtol=0, atol=0)
        with patch.object(kernels46.importlib, 'import_module', side_effect=torch.cuda.OutOfMemoryError('oom')):
            with pytest.raises(torch.cuda.OutOfMemoryError):
                kernels46.rms_gated_residual(x, weight, residual, gate, 1e-5)


@torch.no_grad()
def test_only_46_uses_optional_kernel_blocks():
    kw = dict(emb_dim=32, num_layers=2, num_heads=2, intermediate_size=48,
              adanln_dim=8, in_channels=4, llm_features_dim=6, mrope_section=(2, 1, 1))
    old = Ideogram4Transformer(Ideogram4Config(**kw))
    new = Ideogram46Transformer(Ideogram46Config(**kw, ref_in_channels=8))
    assert type(old.layers[0]) is Ideogram4TransformerBlock
    assert type(new.layers[0]) is Ideogram46TransformerBlock


@torch.no_grad()
def test_conditioning_chunked_memory_path_matches_differentiable_path():
    torch.manual_seed(3)
    config = Ideogram46Config(emb_dim=32, num_layers=1, num_heads=2, intermediate_size=48,
        adanln_dim=8, in_channels=4, ref_in_channels=8, llm_features_dim=6, mrope_section=(2, 1, 1))
    model = Ideogram46Transformer(config).eval()
    # Cross the chunk boundary with no attention allocation (zero blocks).
    model.layers = torch.nn.ModuleList()
    inputs = dict(llm_features=torch.randn(1, 3, 6), x=torch.randn(1, 2051, 4),
        ref_latents=None, t=torch.tensor([.6]), position_ids=torch.zeros(1, 2051, 3, dtype=torch.long),
        segment_ids=torch.zeros(1, 2051, dtype=torch.long), indicator=torch.tensor([[3]*3+[2]*2048]))
    optimized = model(**inputs)
    with torch.enable_grad():
        reference = model(**inputs)
    torch.testing.assert_close(optimized, reference, rtol=0, atol=0)
