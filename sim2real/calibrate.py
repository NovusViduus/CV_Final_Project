"""Fit the reverse mapping on simulated training pairs and check it on validation."""
from pathlib import Path
import argparse

import numpy as np
import torch

from ext3_domain import REFERENCE, adapt_with_fit, features
from .data import load_data
from .models import standardize
from .transfer import SimToReal


def pairs(data, model, seed):
    """Reuse train masks for training and validation masks for the independent check."""
    rng = np.random.default_rng(seed)
    m = data.mask[rng.integers(len(data.mask), size=len(data.sim))].numpy()
    x = data.sim.numpy()
    clean = standardize(data.sim, torch.from_numpy(m)).numpy()
    styled = np.empty_like(clean)
    for i in range(0, len(x), 2048):
        sl = slice(i, i + 2048)
        styled[sl] = model.refine(x[sl], m[sl], seed + i)
    return clean, np.where(m, styled, 0), m


def fit(train, model):
    clean, styled, m = pairs(train, model, 5330)
    design = features(model, styled, m)
    # Fit each bin only where measured. The target is a residual in z units.
    weights = np.zeros((design.shape[1], m.shape[1]))
    residual = clean - styled
    for j, valid in enumerate(m.T):
        a = design[valid]
        y = residual[valid, j]
        weights[:, j] = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ y)
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data/shared')
    parser.add_argument('--out', type=Path, default=Path('results/ext3/inverse.npz'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = SimToReal.load(REFERENCE / 'transfer.pt')
    wl, data = load_data(args.data)
    if not np.allclose(model.wl, wl):
        raise ValueError('ABC wavelengths differ from those used by the GAN')
    weights = fit(data['train'], model)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out, weights=weights, wl=wl)

    # Use the same bounds as the team hook, with the simulation's quoted noise.
    val = data['val']
    _, styled, m = pairs(val, model, 5331)
    src = np.where(m, val.sim.numpy().astype(float), np.nan)
    scale = np.nanstd(src, axis=1, keepdims=True)
    fake = np.where(m, np.nanmean(src, axis=1, keepdims=True) + styled * scale, np.nan)
    restored = adapt_with_fit(fake, val.noise.numpy(), m, model, weights)
    for name, d in [('GAN', fake), ('adapted', restored)]:
        print(name, 'validation mean absolute difference from clean ABC (ppm):',
              np.nanmean(np.abs(d - src)) * 1e6)


if __name__ == '__main__':
    main()
