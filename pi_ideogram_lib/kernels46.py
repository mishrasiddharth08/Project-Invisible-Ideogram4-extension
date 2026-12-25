"""Optional I46-only public comfy-kitchen kernel bridge.

No backend installation, global priority changes, or external model patches.
The public kernel rounds each operation to the input dtype, matching the
unfused norm, multiply and residual sum. Unsupported systems use PyTorch.
"""
import importlib
from functools import lru_cache
import os
import torch
from torch.nn import functional as F

from .attention import ideogram_attention, selected_backend

_warned = set()
_native_kernel = None


def _kernel():
    global _native_kernel
    if _native_kernel is None:
        kitchen = importlib.import_module('comfy_kitchen')
        # Some installed releases expose this API only through their eager
        # reference. That is correct but offers no fusion; skip its overhead.
        backends = kitchen.list_backends()
        native = any(name != 'eager' and info.get('available') and not info.get('disabled')
                     and 'rms_gated_residual' in info.get('capabilities', ())
                     for name, info in backends.items())
        _native_kernel = getattr(kitchen, 'rms_gated_residual') if native else False
    return _native_kernel


def _eligible(activation, weight, residual, gate):
    return (not torch.is_grad_enabled() and activation.is_cuda
            and activation.dtype in (torch.float16, torch.bfloat16)
            and activation.dtype == residual.dtype == weight.dtype == gate.dtype
            and activation.device == residual.device == weight.device == gate.device
            and activation.shape == residual.shape and activation.ndim == 3
            and weight.shape == activation.shape[-1:]
            and gate.ndim == 3 and gate.shape[-1] == activation.shape[-1]
            and os.environ.get('PI_I46_FUSED_KERNELS', '1') != '0')


def rms_gated_residual(activation, weight, residual, gate, eps):
    if _eligible(activation, weight, residual, gate):
        try:
            kernel = _kernel()
            if not kernel:
                return residual + gate * F.rms_norm(activation, weight.shape, weight, eps)
            result = kernel(activation, weight, residual, gate, eps=eps)
            if result.shape != residual.shape or result.dtype != residual.dtype or result.device != residual.device:
                raise ValueError('comfy-kitchen returned incompatible residual')
            return result
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, AttributeError, NotImplementedError, RuntimeError, ValueError) as error:
            key = (type(error).__name__, str(error))
            if key not in _warned:
                print(f'[Invisible-I46] fused residual unavailable ({error}); using PyTorch')
                _warned.add(key)
    return residual + gate * F.rms_norm(activation, weight.shape, weight, eps)

@lru_cache(maxsize=1)
def _flash_attention():
    try:
        from flash_attn import flash_attn_func
        return flash_attn_func
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError):
        return None


_flash_unavailable = set()


def attention46(q, k, v, attn_mask=None):
    # Forge SageAttention 1/2 routes 256-wide heads to SDPA. Use the installed
    # FlashAttention 2 kernel for this case only. Leave other host choices alone.
    fn = selected_backend()
    use_flash = (attn_mask is None and q.device.type == "cuda" and q.shape[-1] == 256
                 and q.dtype in (torch.float16, torch.bfloat16)
                 and getattr(fn, "__name__", "") == "attention_sage"
                 and os.environ.get("PI_I46_FLASH_ATTENTION", "1") != "0")
    if (use_flash and (q.device, q.dtype) not in _flash_unavailable
            and torch.cuda.get_device_capability(q.device)[0] >= 8):
        flash = _flash_attention()
        if flash is not None:
            try:
                out = flash(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=False)
                return out.transpose(1, 2)
            except torch.cuda.OutOfMemoryError:
                raise
            except (NotImplementedError, RuntimeError, ValueError) as error:
                _flash_unavailable.add((q.device, q.dtype))
                print(f"[Invisible-I46] FlashAttention unavailable ({error}). Using Forge attention.")
    return ideogram_attention(q, k, v, attn_mask=attn_mask)
