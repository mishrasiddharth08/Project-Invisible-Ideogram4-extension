"""Apache-2.0. PRICE adapted from Westlake-AGI-Lab/PRICE (see NOTICE).

Modified for explicit flow solver callbacks, native block stacks and CFG.
Only scalar risk statistics may survive a single trajectory.
"""
import math
from statistics import median

import torch


class Unavailable(Exception):
    """A safe full run is required."""


def check(condition, reason):
    if not condition:
        raise Unavailable(reason)


def finite(values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def norm(tensor):
    return torch.linalg.vector_norm(tensor, dtype=torch.float32).item()


def revision(model):
    """The host serializes weight changes. Also catch tensor swaps and tracked edits."""
    if model is None or not hasattr(model, 'parameters'):
        return ()
    # Inference tensors have no version counter. Model/adapter replacement
    # is still detected; the host lock is required for untracked tensor writes.
    return tuple((id(p), None if p.is_inference() else p._version)
                 for p in model.parameters() if p.numel() > 0)


def sensitivities(rows):
    check(rows and rows[0] and all(len(row) == len(rows[0]) and finite(row)
                                  and all(x >= 0 for x in row) for row in rows), "Invalid calibration")
    return [0.] + [median(column) for column in zip(*rows)]


def propagation(L, h):
    w = [1.] * len(L)
    for i in reversed(range(len(L) - 1)):
        w[i] = w[i + 1] * (1 + h[i + 1] * L[i + 1])
    check(finite(w), "Non-finite propagation weights")
    return w


def eligible(guide):
    # Upstream forces 0, 1, 2 and last. Also refresh on a CFG topology change.
    return [i for i in range(3, len(guide) - 1) if (guide[i] == 1) == (guide[i - 1] == 1)]


def uniform(E, quota):
    return {E[(2 * r + 1) * len(E) // (2 * quota)] for r in range(quota)}


def threshold(bank, j, m):
    # K*m-th smallest entry, pooling the suffix for all K trajectories.
    return sorted(v for row in bank for v in row[j:])[len(bank) * m - 1]


class Trajectory:
    def __init__(self, mode, grid, guide, budget, table=None):
        self.mode = mode
        self.grid, self.guide = list(grid), list(guide)
        self.n = len(self.guide)
        check(mode in ('measure', 'uniform', 'price'), "Unknown trajectory mode")
        check(len(self.grid) == self.n + 1 and 6 <= self.n <= 128 and finite(self.grid)
              and finite(self.guide) and self.grid[0] >= 0 and self.grid[-1] <= 1.000001,
              "Unsupported solver grid or guidance")
        self.h = [b - a for a, b in zip(self.grid, self.grid[1:])]
        check(min(self.h) > 0, "Repeated or reversed solver step")
        self.E = eligible(self.guide)
        check(type(budget) is int and 0 < self.n - budget <= len(self.E), "Invalid PRICE budget")
        self.budget = budget
        self.remaining = self.n - budget
        self.uniform = uniform(self.E, self.remaining)
        if mode != "measure":
            check(isinstance(table, dict) and table.get('grid') == self.grid
                  and table.get('guidance') == self.guide and table.get('budget') == budget,
                  "Calibration does not match this trajectory")
            self.L = table.get('L')
            check(isinstance(self.L, list) and len(self.L) == self.n and finite(self.L)
                  and self.L[0] == 0 and all(v >= 0 for v in self.L)
                  and max(self.L[i] for i in self.E) > 0, "Invalid or zero sensitivity")
            self.w = propagation(self.L, self.h)
            if mode == 'price':
                self.bank = table.get('bank')
                check(isinstance(self.bank, list) and 1 <= len(self.bank) <= 64
                      and all(isinstance(row, list) and len(row) == len(self.E)
                              and finite(row) and min(row) >= 0 and max(row) > 0
                              for row in self.bank), "Invalid or empty risk bank")
        self.actions, self.secants, self.risks = [], [], []
        self.full_calls = self.hits = 0
        self._seen, self._layout, self._residuals = set(), {}, {}
        self._x = self._anchor = self._previous = self._signature = None

    def begin(self, i, x, t, guidance):
        check(i == len(self.actions) and i < self.n and self._x is None
              and abs(self.grid[i] - t) < 1e-6 and guidance == self.guide[i],
              "Repeated, missing or off-grid model evaluation")
        sig = (x.shape, x.dtype, x.device)
        check(x.ndim == 3 and x.shape[0] == 1 and self._signature in (None, sig),
              "Changed latent layout or non-serial batch")
        self._signature = sig
        self._x = x.detach().float()
        self._seen.clear()
        self.reuse = False
        if self.mode != 'measure' and i in self.E:
            r = self.L[i] * norm(self._x - self._anchor) * self.h[i] * self.w[i]
            check(math.isfinite(r), "Non-finite risk")
            self.risks.append(r)
            j = self.E.index(i)
            left = len(self.E) - j
            if self.mode == 'uniform':
                self.reuse = i in self.uniform
            elif self.remaining:
                self.reuse = self.remaining == left or r <= threshold(self.bank, j, self.remaining)
            self.remaining -= int(self.reuse)
        if self.mode != 'measure' and not self.reuse:
            self._anchor = self._x.clone()
            self._residuals.clear()
        self.actions.append(self.reuse)

    def stack(self, model, branch, hidden, run_full):
        check(self._x is not None and branch in ('cond', 'uncond') and branch not in self._seen,
              "Unexpected block call")
        self._seen.add(branch)
        layout = (id(model), hidden.shape, hidden.device, hidden.dtype, len(model.layers), revision(model))
        check(self._layout.setdefault(branch, layout) == layout, "Block layout or weights changed")
        if self.reuse:
            check(branch in self._residuals, "Missing branch residual")
            self.hits += 1
            return hidden + self._residuals[branch]
        self.full_calls += 1
        out = run_full()
        if self.mode != 'measure' and len(self.actions) < self.n and self.remaining > 0:
            check(out.shape == hidden.shape and out.dtype == hidden.dtype, "Invalid stack output")
            self._residuals[branch] = (out - hidden).detach()
        return out

    def end(self, velocity):
        i = len(self.actions) - 1
        check(self._x is not None and self._seen == (
            {'cond'} if self.guide[i] == 1 else {'cond', 'uncond'}), "Missing CFG branch")
        check(velocity.shape == self._x.shape and bool(torch.isfinite(velocity).all())
              and bool(torch.isfinite(self._x).all()), "Non-finite or invalid model output")
        if self.mode == 'measure':
            v = velocity.detach().float()
            if self._previous is not None:
                x0, v0 = self._previous
                dx = norm(self._x - x0)
                check(dx > 0, "Zero calibration displacement")
                self.secants.append(norm(v - v0) / max(dx, 1e-8))
            self._previous = self._x.clone(), v.clone()
        self._x = None

    def first_step_finished(self):
        """Split histories at the known weight change. Steps 1 and 2 are exact."""
        check(len(self.actions) == 1 and not self.reuse, 'Invalid first-step boundary')
        self._residuals.clear()
        self._anchor = self._previous = None
        if self.mode == 'measure':
            # No velocity difference is meaningful across a weight change.
            # This entry is never eligible for reuse or downstream weighting.
            self.secants.append(0.)

    def finish(self):
        check(len(self.actions) == self.n and self._x is None, "Incomplete trajectory")
        if self.mode != 'measure':
            check(self.remaining == 0 and sum(self.actions) == self.n - self.budget,
                  "PRICE budget mismatch")
        return dict(grid=self.grid, guidance=self.guide, budget=self.budget,
                    L=sensitivities([self.secants]) if self.mode == 'measure' else self.L,
                    bank=[self.risks] if self.mode == 'uniform' else [])

    def close(self):
        self._residuals.clear()
        self._layout.clear()
        self._x = self._anchor = self._previous = None

