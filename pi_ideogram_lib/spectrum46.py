"""Map 4.6 flow velocities to the installed Forge Spectrum's denoised space."""
import torch


def spectrum_velocity(session, z, t, step_index, forward):
    """Evaluate branch 0; ``forward(x, t, indices)`` returns raw velocities.

    Session creation, invalidation and cleanup belong to the caller. Only the
    installed session forecasts; real velocities never undergo a lossy inverse.
    """
    scalar_time = float(t) if isinstance(t, (float, int)) else None
    t = torch.as_tensor(t, device=z.device)
    if not t.is_floating_point():
        t = t.float()
    if t.ndim == 0:
        t = t.expand(z.shape[0])
    if t.shape != (z.shape[0],):
        raise ValueError('4.6 Spectrum requires one timestep per batch item')
    remaining = 1 - t
    guarded = (scalar_time >= 1 - 1e-3 if scalar_time is not None
               else (t >= 1 - 1e-3).any())
    if session is None or guarded:
        # An endpoint forecast cannot safely be inverted, including mixed batches.
        velocity = forward(z, t, torch.arange(z.shape[0], device=z.device))
        if session is not None:
            session.real_calls += 1
            session.real_items += z.shape[0]
        return velocity

    real = []

    def denoised(x, times, indices):
        velocity = forward(x, times, indices)
        if velocity.shape != x.shape:
            raise ValueError('4.6 velocity shape does not match Spectrum input')
        real.append((indices, velocity))
        scale = (1 - times).reshape((-1,) + (1,) * (x.ndim - 1))
        return x + scale * velocity

    predicted = session.evaluate(0, z, t, denoised, step_index=step_index)
    if len(real) == 1 and len(real[0][0]) == z.shape[0]:
        return real[0][1]
    scale = remaining.reshape((-1,) + (1,) * (z.ndim - 1))
    if not real:
        return (predicted - z) / scale
    # Only partial real batches need a mask; common paths require no mask sync.
    forecast = torch.ones(z.shape[0], dtype=torch.bool, device=z.device)
    dtype = predicted.dtype
    for indices, velocity in real:
        forecast[indices] = False
        dtype = torch.promote_types(dtype, velocity.dtype)
    result = torch.empty_like(z, dtype=dtype)
    for indices, velocity in real:
        result[indices] = velocity
    if forecast.any():
        scale = remaining[forecast].reshape((-1,) + (1,) * (z.ndim - 1))
        result[forecast] = (predicted[forecast] - z[forecast]) / scale
    return result
