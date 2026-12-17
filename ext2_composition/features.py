"""
Extra inputs made by hand from the spectrum. Every function works on a batch of normalised
spectra z (N, 52) with a mask, and gives 0 where the needed bins are missing.

Channels (one value per bin)       Scalars (a few values per planet)
  snr    spectrum over its noise     bands    depth of each gas band against its surroundings
  diff   first and second steps      ratios   each band compared with the water bands
                                     slope    tilt at short wavelengths, a sign of haze
                                     offsets  jumps between neighbouring Ariel channels
                                     height   feature size in units of the atmosphere height
"""

import numpy as np
import torch

# name: (band, continuum on one or both sides), in micron
BANDS = {
    "H2O_1.4": ((1.35, 1.47), ((1.20, 1.32), (1.50, 1.75))),
    "H2O_1.9": ((1.83, 1.93), ((1.50, 1.75), (2.00, 2.20))),
    "H2O_2.7": ((2.55, 2.85), ((2.10, 2.25), (3.63, 3.80))),
    "CH4_2.3": ((2.24, 2.42), ((2.03, 2.15), (2.48, 2.57))),
    "CH4_3.3": ((3.22, 3.42), ((2.97, 3.08), (3.63, 3.80))),
    "CO2_4.3": ((4.20, 4.40), ((3.63, 3.80), (5.10, 5.40))),
    "CO_4.6": ((4.50, 4.70), ((3.63, 3.80), (5.10, 5.40))),
    "NH3_3.0": ((2.91, 3.07), ((2.48, 2.57), (3.63, 3.80))),
    "NH3_6.1": ((5.90, 6.45), ((5.10, 5.70), (6.70, 7.40))),
}
RATIO_TO = "H2O_2.7"
CHANNEL_EDGES = (1.10, 1.95, 3.90)  # borders between the Ariel instrument channels
EXTRA_CHANNELS = {"snr": 1, "diff": 2}
EXTRA_SCALARS = {
    "bands": 2 * len(BANDS),
    "ratios": len(BANDS) - 1,
    "slope": 1,
    "offsets": len(CHANNEL_EDGES),
    "height": 2,
}


def _mean_in(z, m, wl, ranges):
    """Mean of z inside the wavelength ranges, and whether any bin was seen there."""
    inside = torch.zeros_like(wl, dtype=torch.bool)
    for lo, hi in ranges:
        inside |= (wl >= lo) & (wl <= hi)
    w = m * inside.float()
    n = w.sum(1)
    return (z * w).sum(1) / n.clamp_min(1), n > 0


def band_depths(z, m, wl):
    """Band minus continuum for every band. Returns (N, n_bands) values and seen flags."""
    vals, seen = [], []
    for band, cont in BANDS.values():
        a, sa = _mean_in(z, m, wl, [band])
        b, sb = _mean_in(z, m, wl, cont)
        ok = sa & sb
        vals.append(torch.where(ok, a - b, torch.zeros_like(a)))
        seen.append(ok.float())
    return torch.stack(vals, 1), torch.stack(seen, 1)


def band_ratios(depths, seen):
    """(a - b) / (|a| + |b|) against the 2.7 micron water band. Always between -1 and 1."""
    j = list(BANDS).index(RATIO_TO)
    others = [i for i in range(len(BANDS)) if i != j]
    a, b = depths[:, others], depths[:, j : j + 1]
    return (a - b) / (a.abs() + b.abs() + 1e-3) * seen[:, others] * seen[:, j : j + 1]


def short_slope(z, m, wl, limit=1.1):
    """Slope of a straight line through the bins below 1.1 micron, against log wavelength."""
    w = m * (wl < limit).float()
    n = w.sum(1, keepdim=True).clamp_min(1)
    x = wl.log()[None].expand_as(z)
    dx = (x - (x * w).sum(1, keepdim=True) / n) * w
    dz = (z - (z * w).sum(1, keepdim=True) / n) * w
    slope = (dx * dz).sum(1) / (dx**2).sum(1).clamp_min(1e-4)
    return torch.where(w.sum(1) >= 2, slope, torch.zeros_like(slope))[:, None].clamp(-10, 10)


def channel_offsets(z, m, wl):
    """Jump across each channel border, from the two bins on either side."""
    out = []
    for edge in CHANNEL_EDGES:
        order = wl.argsort()  # works for either direction of the grid
        left = order[wl[order] < edge][-2:]
        right = order[wl[order] >= edge][:2]
        ok = (m[:, left].sum(1) > 0) & (m[:, right].sum(1) > 0)
        a = (z[:, left] * m[:, left]).sum(1) / m[:, left].sum(1).clamp_min(1)
        b = (z[:, right] * m[:, right]).sum(1) / m[:, right].sum(1).clamp_min(1)
        out.append(torch.where(ok, b - a, torch.zeros_like(a)))
    return torch.stack(out, 1)


def height_features(log_scale, log_aux):
    """Two logs built from planet radius, gravity and star radius. Planet distance is not used.

    The size of the features in a spectrum grows as Rp * T / (g * Rs^2). The first value is
    log(Rp / (g * Rs^2)). The second is log(feature size) minus that, so it follows T.
    """
    star_radius, planet_radius, gravity = log_aux[:, 0], log_aux[:, 3], log_aux[:, 5]
    size = planet_radius - gravity - 2 * star_radius
    return torch.stack([size, log_scale - size], 1)


def differences(z, m):
    """First and second steps along wavelength. A step counts only if all its bins were seen."""
    d1, d2 = torch.zeros_like(z), torch.zeros_like(z)
    d1[:, 1:] = (z[:, 1:] - z[:, :-1]) * m[:, 1:] * m[:, :-1]
    d2[:, 1:-1] = (z[:, 2:] - 2 * z[:, 1:-1] + z[:, :-2]) * m[:, 2:] * m[:, 1:-1] * m[:, :-2]
    return d1, d2


def snr_channel(z, noise_z, m):
    """Spectrum over its noise, squeezed so that very bright planets do not blow up."""
    return torch.asinh(z / noise_z.clamp_min(1e-3)) / 2 * m


def wavelengths(wl, device):
    return torch.as_tensor(np.asarray(wl), dtype=torch.float32, device=device)
