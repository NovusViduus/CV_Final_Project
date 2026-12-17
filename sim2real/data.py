"""Use the team's native wavelength order and keep real repeat visits together."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from spectra_loader import assign_split, load_abc, load_real

from .models import MIN_BINS


def observed(real):
    return (real.mask & np.isfinite(real.depth) & np.isfinite(real.err)
            & (real.err > 0))


def physical(depth, noise):
    """Reject nonphysical forward models before computing shapes or adding noise."""
    return ((np.isfinite(depth) & (depth > 0) & (depth < 1)
             & np.isfinite(noise) & (noise > 0)).all(1) & (np.ptp(depth, axis=1) > 0))


def select_jwst(real):
    """Both JWST facility spellings occur in the archive. Preserve source row indices."""
    meta = real.meta.copy()
    meta['bins'] = observed(real).sum(1)
    use = (meta.facility.str.contains('JWST', case=False, na=False)
           & meta.pl_name.notna() & (meta.bins >= MIN_BINS))
    rows = meta.loc[use].copy()
    # Strip the final planet letter, preserving names such as "WASP-94 A".
    rows['host'] = rows.pl_name.str.strip().str.replace(r'\s+[b-z]$', '', regex=True).str.casefold()
    rows['split'] = assign_split(rows.host.to_numpy())
    return rows


@dataclass
class Spectra:
    sim: torch.Tensor
    noise: torch.Tensor
    depth: torch.Tensor
    err: torch.Tensor
    mask: torch.Tensor
    rows: pd.DataFrame
    sim_id: np.ndarray
    targets: pd.DataFrame


def load_data(folder):
    """Each partition has independent sets of ABC and JWST host stars."""
    abc, real = load_abc(folder), load_real(folder)
    if (len(abc.wl) != 52 or abc.wl.shape != real.wl.shape
            or not np.allclose(abc.wl, real.wl) or not np.allclose(abc.width, real.width)):
        raise ValueError("Expected the shared 52-bin ABC grid and matching NASA bins.")
    if pd.DataFrame({'id': abc.system_id, 'split': abc.split}).groupby('id').split.nunique().max() != 1:
        raise ValueError("ABC contains a star in multiple splits.")
    eligible = physical(abc.spectra, abc.noise)
    rows = select_jwst(real)
    mask = observed(real)
    partitions = {}
    for split in ('train', 'val', 'test'):
        subset = rows[rows.split == split]
        ix = subset.index.to_numpy()
        selected = abc.subset(eligible & (abc.split == split))
        if len(subset) == 0 or len(selected) == 0:
            raise ValueError(f"Empty {split} split. Check the shared data and JWST metadata.")
        partitions[split] = Spectra(
            torch.Tensor(selected.spectra), torch.Tensor(selected.noise),
            torch.Tensor(np.where(mask[ix], real.depth[ix], 0)),
            torch.Tensor(np.where(mask[ix], real.err[ix], 0)),
            torch.from_numpy(mask[ix]), subset.reset_index(drop=True),
            selected.planet_id, selected.targets)
    return abc.wl, partitions
