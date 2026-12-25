"""Forge integration. Risk tables live only for this loaded pipeline."""
import logging
import sys
from collections import OrderedDict
from contextvars import ContextVar
from threading import RLock
from weakref import WeakKeyDictionary

import torch

from .price import Trajectory, Unavailable, check
from .registry import REGISTRY, identity

log = logging.getLogger(__name__)
_active = ContextVar('pi_accelerator', default=None)
_tables = WeakKeyDictionary()
_lock = RLock()
PROTOCOL = 1
FIELD = 'PI Accelerator'
OPTIONS = ['Auto', 'Off', 'Exact', 'Calibrate PRICE', 'PRICE']


def selection(p):
    args = getattr(p, 'script_args', ()) or ()
    for script in getattr(getattr(p, 'scripts', None), 'alwayson_scripts', ()):
        if getattr(script, 'pi_accelerator_protocol', None) == 1:
            pos = script.args_from
            if 0 <= pos < len(args):
                return args[pos]
    return 'Off'


def spectrum_for(p, name, manual):
    """Choose the tested Forge profile without touching saved Spectrum controls."""
    choice = selection(p)
    if choice == 'Exact' or (choice == 'Auto' and name == 'ideogram4'):
        return None
    if choice != 'Auto' or name != 'ideogram46':
        return manual
    try:
        from pi_ideogram_lib.native_spectrum import DEFAULTS, _installed_node
        _installed_node()
        return DEFAULTS.copy()
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        log.warning('Forge Spectrum unavailable for Auto: %s', exc)
        return None


def report(p, message):
    p.extra_generation_params[FIELD] = message
    log.warning("Project Invisible Accelerator | %s", message)
    if message.startswith('Normal'):
        comment = getattr(p, 'comment', None)
        if callable(comment):
            comment(message)
        warning = getattr(sys.modules.get('gradio'), 'Warning', None)
        if callable(warning) and 'modules.shared' in sys.modules:
            try:
                warning('Project Invisible Accelerator — ' + message)
            except (RuntimeError, AttributeError, TypeError):
                log.info('No interactive warning channel available.')


class Pass:
    def __init__(self, mode, cap, table, first_step=False):
        self.mode, self.cap, self.table = mode, cap, table
        self.first_step = first_step
        self.probe = mode == 'uniform'
        self.traj = None

    def bind(self, grid, guide):
        check(self.traj is None, 'Repeated solver start')
        n = len(guide)
        check(self.cap.cfg or all(g == 1 for g in guide), 'Unexpected guidance')
        self.traj = Trajectory(self.mode, grid, guide, n - max(1, round(n * .15)), self.table)

    def begin(self, i, x, time, guidance):
        check(self.traj is not None and x.shape[-1] == self.cap.channels, 'Unsupported latent format')
        self.traj.begin(i, x, time, guidance)

    def end(self, v):
        self.traj.end(v)
        if self.first_step and len(self.traj.actions) == 1:
            self.traj.first_step_finished()


def stack(model, branch, hidden, full):
    active = _active.get()
    if active is None:
        return full()
    check(active.traj is not None, 'Missing solver binding')
    return active.traj.stack(model, branch, hidden, full)


def _one(pipe, prompt, kw, attempt):
    token = _active.set(attempt)
    try:
        result = pipe(prompt, **kw, accelerator=attempt)
        check(attempt.traj is not None, 'Unsupported solver')
        t = attempt.traj
        data = t.finish()
        details = (f'{len(t.actions) - sum(t.actions)} full / {sum(t.actions)} reused steps'
                   f' | {t.full_calls} full / {t.hits} reused stacks')
        return result, data, details
    finally:
        if attempt.traj is not None:
            attempt.traj.close()
        _active.reset(token)


def _progress(kw, second, version):
    options = dict(kw)
    step = options.get('step_callback')
    if step:
        def callback(index, total):
            # Keep the original progress total, including effective img2img step count.
            zero = int(version == 'ideogram4')
            mapped = (index + zero + int(second) * total) // 2
            step(max(0, mapped - zero), total)
        options['step_callback'] = callback
    if second:
        options.update(preview_callback=None, on_actual_steps=None, phase_callback=None)
    return options


def invoke(p, pipe, name, extras, prompt, **kw):
    choice = selection(p)
    getattr(p, 'extra_generation_params', {}).pop(FIELD, None)
    if choice == 'Off':
        return pipe(prompt, **kw)
    if choice in ('Exact', 'Auto') and name in REGISTRY:
        if 'first_block_cache' in kw:
            kw['first_block_cache'] = 0.
        if choice == 'Exact':
            kw['native_spectrum'] = None
            return pipe(prompt, **kw)
        if name == 'ideogram46':
            if kw.get('native_spectrum') is None:
                report(p, 'Normal generation | Built-in Spectrum unavailable')
            else:
                report(p, 'Auto | Forge Spectrum')
            return pipe(prompt, **kw)
        kw['native_spectrum'] = None
    original = None
    key = None
    first = None
    try:
        check(choice in OPTIONS, 'Unknown accelerator option')
        key = identity(name, pipe, prompt, kw, extras)
        cap = REGISTRY[name]
        if kw.get('first_step_undo') is not None:
            first = extras['first_step'][0]
        with _lock:
            tables = _tables.setdefault(pipe, OrderedDict())
            table = tables.get(key)
            if choice == 'Calibrate PRICE':
                tables.pop(key, None)
        if choice == 'PRICE' or (choice == 'Auto' and table is not None):
            check(table is not None, 'Select Calibrate PRICE for these settings first')
            images, _, details = _one(pipe, prompt, kw, Pass('price', cap, table, first is not None))
            report(p, 'PRICE | ' + details)
            return images
        original, data, _ = _one(pipe, prompt, _progress(kw, False, name), Pass('measure', cap, None, first is not None))
        _check_cancelled(extras, kw)
        if first is not None:
            first.begin()
        _, bank, details = _one(pipe, prompt, _progress(kw, True, name), Pass('uniform', cap, data, first is not None))
        _check_cancelled(extras, kw)
        # Validate before publishing, including a zero or non-finite risk bank.
        Trajectory('price', bank['grid'], bank['guidance'], bank['budget'], bank).close()
        check(key == identity(name, pipe, prompt, kw, extras), 'Configuration changed during calibration')
        with _lock:
            tables[key] = bank
            while len(tables) > 16:
                tables.popitem(last=False)
        report(p, 'Calibrated PRICE | exact image | probe ' + details)
        return original
    except InterruptedError:
        raise
    except (Unavailable, OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError, OverflowError) as error:
        if key is not None:
            with _lock:
                _tables.get(pipe, {}).pop(key, None)
        reason = str(error) if isinstance(error, Unavailable) else type(error).__name__
        if not isinstance(error, Unavailable):
            log.exception('PRICE interrupted. Discarding accelerator state.')
        report(p, 'Normal generation | ' + reason)
        oom = isinstance(error, torch.cuda.OutOfMemoryError)
    if oom and torch.cuda.is_available():
        torch.cuda.empty_cache()
    _check_cancelled(extras, kw)
    if original is not None:
        return original
    if first is not None:
        first.begin()
    return pipe(prompt, **kw)


def _check_cancelled(extras, kw):
    cancel = kw.get('cancel_callback') or extras.get('cancel')
    if cancel and cancel():
        raise InterruptedError()

