"""Explicit model capabilities. A model must supply an audited solver adapter."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .price import check


@dataclass(frozen=True)
class Capability:
    version: str
    channels: int
    cfg: bool
    supports_references: bool


REGISTRY = {
    'ideogram4': Capability('4', 128, True, False),
    'ideogram46': Capability('4.6', 128, False, True),
}


def fingerprint(path):
    if path is None:
        return None
    file = Path(path).resolve(strict=True)
    if file.is_dir():
        return [fingerprint(p) for p in sorted(file.rglob('*')) if p.is_file()]
    stat = file.stat()
    return str(file), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def image_key(im):
    return im.mode, im.size, hashlib.sha256(im.tobytes()).hexdigest()


def identity(name, pipe, prompt, kw, extras):
    cap = REGISTRY.get(name)
    check(cap is not None, 'Model has no native adapter')
    check(not kw.get('first_block_cache') and kw.get('native_spectrum') is None,
          'PRICE disabled while another cache is active')
    check(not any(kw.get(k) for k in ('filter_bypass', 'fixed_img2img_steps',
                                       'bypass_extra_steps', 'sigma_smooth_steps', 'debanner_enabled')),
          'Dynamic weights, corrections or refiner need normal generation')
    check(isinstance(prompt, str) and isinstance(kw.get('seed'), int), 'One seeded image required')
    check(kw.get('strength', 1) > 0, 'No sampling steps')
    req = kw.get('sampler_request') or {}
    if cap.cfg:
        options = req.get('options', {})
        args = options.get('sampler_kwargs', {})
        check(req.get('function_name') == 'sample_euler'
              and req.get('sampler_name') == 'Euler' and args.get('s_churn', 0) == 0
              and not options.get('extra_args') and not kw.get('reference_images'),
              'Use deterministic Euler without churn')
    else:
        check(extras['sampler'] == 'Euler' and extras['scheduler'] in ('Automatic', 'Ideogram4Scheduler')
              and not kw.get('init_image') and not kw.get('schedule'), 'Use Euler and Automatic for 4.6')
    check(not extras.get('dynamic'), 'Dynamic prompt or adapter requires normal generation')
    adapters = [(fingerprint(a['path']), float(a['strength'])) for a in extras.get('adapters', ())]
    if kw.get('first_step_undo') is not None:
        spec = extras.get('first_step')
        check(cap.cfg and isinstance(spec, tuple) and len(spec) == 3,
              'Unknown first-step adapter requires normal generation')
        first, path, strength = spec
        check(path is not None and callable(getattr(first, 'begin', None))
              and callable(getattr(first, 'finish', None)) and first.finish == kw['first_step_undo']
              and first.strength == float(strength), 'First-step adapter changed')
        adapters.append((fingerprint(path), float(strength), 'first-step-only'))
    uncond = getattr(pipe, 'uncond_adapter', None)
    uncond_key = id(uncond) if uncond is not None else None
    if cap.cfg:
        check(not getattr(pipe, '_i4_turbo_merged', False), 'Merged turbo weights require normal generation')
        for label, strength, policy in extras.get('loras', ()):
            path = extras['resolve_adapter'](label)
            check(path is not None, 'Unresolved adapter')
            adapters.append((fingerprint(path), float(strength), policy))
        staged = getattr(pipe, '_i4_uncond_lora', None)
        if staged:
            adapters.append((fingerprint(staged[2]), float(staged[1]), 'unconditional'))
            # Forge removes and reinstalls this wrapper on every Generate.
            # Bind its calibration to the actual file and application settings.
            if uncond is not None and getattr(uncond, '_name', '') == 'uncond-replacement':
                check(uncond._model is pipe.conditional_transformer
                      and uncond._strength == float(staged[1]) and uncond.applied_modules > 0,
                      'Unconditional adapter changed')
                uncond_key = ('runtime-uncond', uncond.applied_modules)
    images = [im for batch in kw.get('reference_images') or [] for im in batch]
    if kw.get('init_image') is not None:
        images.append(kw['init_image'])
    models = [fingerprint(getattr(pipe, k, None)) for k in ('cond_path', 'uncond_path', 'te_path', 'vae_path')]
    check(models[0] is not None, 'No stable checkpoint identity')
    config = {k: kw.get(k) for k in ('width', 'height', 'num_steps', 'mu', 'std', 'alpha',
                                    'guidance_schedule', 'strength', 'vae_decode_mode', 'snapback')}
    data = [1, name, cap.version, models, str(pipe.dtype), str(pipe.device), config, prompt, adapters,
            [image_key(im) for im in images], req.get('scheduler_name'),
            {k: v for k, v in req.get('options', {}).items()
             if k not in ('schedule_count', 'requested_schedule_count', 'schedule_adjustment')},
            extras.get('scheduler'), uncond_key,
            # Quantized Forge .to() can re-materialize parameter wrappers on
            # every pass. Track the loaded models here and check revisions
            # inside the actual trajectory, after the weights are resident.
            [id(getattr(pipe, attr, None)) for attr in
             ('conditional_transformer', 'unconditional_transformer', 'text_encoder', 'autoencoder')]]
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()

