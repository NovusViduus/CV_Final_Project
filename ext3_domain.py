"""Real-to-ABC adapter for the team's pipeline. Depth and error are fractions."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from sim2real import SimToReal
from sim2real.models import MIN_BINS

REFERENCE = Path(__file__).resolve().parent / 'sim2real' / 'reference'


@lru_cache(maxsize=1)
def _load():
    model = SimToReal.load(REFERENCE / 'transfer.pt')
    with np.load(REFERENCE / 'inverse.npz', allow_pickle=False) as fit:
        if not np.array_equal(model.wl, fit['wl']):
            raise ValueError("Inverse and encoder need the same wavelength grid.")
        return model, fit['weights']


def features(model, z, seen):
    """Same inputs for fitting on synthetic pairs and applying to real rows."""
    return np.column_stack([z, seen, model.embed(z, seen), np.ones(len(z))])


def adapt(depth, err, mask):
    """Return (N, 52) adapted depths on the original grid, preserving gaps.

    The forward GAN makes ABC shapes resemble JWST. A separate ridge model
    learns to undo its perturbations. The real observation sets the units.
    """
    return adapt_with_fit(depth, err, mask, *_load())


def adapt_with_fit(depth, err, mask, model, weights):
    """Use explicitly supplied weights when validating a new fit."""
    x, e = np.asarray(depth, float), np.asarray(err, float)
    mask = np.asarray(mask, bool)
    if x.ndim != 2 or x.shape[1] != 52 or x.shape != e.shape or x.shape != mask.shape:
        raise ValueError("depth, err and mask must all have shape (N, 52)")
    seen = mask & np.isfinite(x) & np.isfinite(e) & (e > 0)
    out = x.copy()
    # Skip sparse or constant observations. The team pipeline requires 26 bins.
    count = seen.sum(1, keepdims=True).clip(min=1)
    mean = np.where(seen, x, 0).sum(1, keepdims=True) / count
    centered = np.where(seen, x - mean, 0)
    scale = np.sqrt((centered ** 2).sum(1, keepdims=True) / count)
    use = ((count >= MIN_BINS) & (scale > 1e-12)).ravel()
    if not use.any():
        return out
    m = seen[use]
    z = centered[use] / scale[use]
    delta = np.where(m, features(model, z, m) @ weights, 0)
    # A common shrink factor preserves the mean and keeps every correction
    # within one reported error. Unobserved bins never receive a prediction.
    delta -= m * (delta.sum(1, keepdims=True) / count[use])
    delta *= scale[use]
    ratio = np.divide(np.abs(delta), e[use], out=np.zeros_like(delta), where=m)
    correction = delta / np.maximum(1., ratio.max(1, keepdims=True))
    out[use] = np.where(m, x[use] + correction, x[use])
    return out
