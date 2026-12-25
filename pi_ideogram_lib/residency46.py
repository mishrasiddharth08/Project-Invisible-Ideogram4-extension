"""Conservative phase-by-phase GPU residency. Never changes inference settings."""
import math

import torch

GIB = 1024 ** 3


def available_memory(device):
    """Driver free bytes, capped by device-wide usage when supported."""
    free, total = torch.cuda.mem_get_info(device)
    if not (math.isfinite(free) and math.isfinite(total) and total > 0):
        raise ValueError('Invalid CUDA memory report')
    try:
        used = torch.cuda.device_memory_used(device)
        if math.isfinite(used) and 0 <= used <= total:
            free = min(free, total - used)
    except (AttributeError, ImportError, RuntimeError, OSError, ValueError, TypeError):
        pass
    return max(0, min(free, total)), total


def should_stream(pipe, free, total):
    """Conservative pre-load 4.6 budget; no weights are read or allocated.

    Disk size estimates packed weights, with 15% for scales/unpacked tensors.
    Reserve 6 GiB for workspaces/VAE plus desktop/allocator headroom. The
    12 GiB floor also covers the separate Qwen encoding phase. Unknown files
    use a full-precision trunk estimate. Large canvases still offload by phase.
    """
    from pathlib import Path

    try:
        weight_bytes = Path(pipe.cond_path).stat().st_size
        if weight_bytes <= 0:
            raise ValueError('Empty checkpoint')
    except (AttributeError, OSError, TypeError, ValueError):
        weight_bytes = 20 * GIB
    required = max(12 * GIB, weight_bytes * 1.15 + 6 * GIB)
    required += max(2 * GIB, total * .08)
    return pipe.dtype == torch.float32 or free < required


def has_room(free, total, ram, pixels, element_bytes):
    # Leave enough room for a full-frame VAE (see decode46.should_tile),
    # the VAE weights, allocator growth and the desktop. If in doubt, offload.
    workspace = pixels * 128 * element_bytes * 12 / .75
    return (total >= 23.5 * GIB and ram >= 4 * GIB
            and free >= max(6 * GIB, workspace) + max(2 * GIB, total * .08))


def can_retain(pipe, pixels):
    if torch.device(pipe.device).type != 'cuda' or pipe.memory.stream_weights:
        return False
    try:
        import psutil
        free, total = available_memory(pipe.device)
        return has_room(free, total, psutil.virtual_memory().available, pixels,
                        torch.empty((), dtype=pipe.dtype).element_size())
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError):
        return False


def can_share_encoder(pipe, tokens):
    """Can Qwen run without evicting an already loaded transformer and VAE?"""
    from pathlib import Path

    if torch.device(pipe.device).type != 'cuda' or pipe.memory.stream_weights:
        return False
    try:
        weights = Path(pipe.te_path).stat().st_size
        if weights <= 0:
            return False
        free, total = available_memory(pipe.device)
        # Include quantization workspaces, attention and other GPU users.
        reserve = max(4 * GIB, total * .15) + tokens * 512 * 1024
        required = weights * 1.2 + reserve
        if free >= required:
            return True
        # A previous full-size decode can leave several GiB in the allocator.
        # Try releasing only unused buffers before moving the model to RAM.
        if required - free <= 6 * GIB and total >= required:
            with torch.cuda.device(pipe.device):
                torch.cuda.empty_cache()
            free, _ = available_memory(pipe.device)
        return free >= required
    except (OSError, RuntimeError, ValueError, AttributeError, TypeError):
        return False
