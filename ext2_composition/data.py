"""
Turn spectra into model inputs. Training, testing and real spectra all use the same steps:

  1. add noise (ABC spectra are noise free) and hide blocks of bins, training only
  2. normalise each spectrum with its visible bins, the same way as normalize_spectra
  3. build the side inputs: depth, feature size, noise level, star and planet facts
  4. add the hand made features from features.py that the config asks for
"""

import numpy as np
import pandas as pd
import torch

from . import features as F

TARGETS = ["planet_temp", "log_H2O", "log_CO2", "log_CO", "log_CH4", "log_NH3"]
AUX = [
    "star_radius_m",
    "star_mass_kg",
    "star_temperature",
    "planet_radius_m",
    "planet_mass_kg",
    "planet_surface_gravity",
]
N_SCALARS = 3  # log depth, log scale, log noise level
SIDE_MODES = ("full", "scale", "none")  # none: only the shape of the spectrum
EPS = 1e-15


def input_sizes(features=()):
    """Number of input channels and side inputs for a list of hand made features."""
    channels = 2 + sum(F.EXTRA_CHANNELS.get(k, 0) for k in features)
    side = N_SCALARS + 2 * len(AUX) + sum(F.EXTRA_SCALARS.get(k, 0) for k in features)
    return channels, side


def pick_device(name="auto"):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def aux_array(aux, n):
    """Log of the six star and planet columns. Anything missing becomes NaN."""
    if aux is None:
        return np.full((n, len(AUX)), np.nan, np.float32)
    values = pd.DataFrame(aux).reindex(columns=AUX).to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log10(values)
    return np.where(np.isfinite(out), out, np.nan).astype(np.float32)


def normalise(depth, noise, mask):
    """Same result as spectra_loader.normalize_spectra, but in torch and in batches."""
    m = mask.float()
    n = m.sum(1, keepdim=True)
    mean = (depth * m).sum(1, keepdim=True) / n
    scale = (((depth - mean) ** 2 * m).sum(1, keepdim=True) / n).sqrt() + EPS
    z = (depth - mean) / scale * m
    level = (noise / scale * m).sum(1, keepdim=True) / n
    scalars = torch.cat(
        [
            mean.clamp_min(1e-9).log10(),
            scale.clamp_min(1e-12).log10(),
            level.clamp_min(1e-6).log10(),
        ],
        1,
    )
    return z, scalars, scale


def hide_blocks(mask, min_keep=0.4, p=0.5):
    """Hide one to three blocks of neighbouring bins in about half of the spectra."""
    n, b = mask.shape
    dev = mask.device
    pos = torch.arange(b, device=dev)[None]
    out = mask.clone()
    for k in range(3):
        use = torch.rand(n, 1, device=dev) < (p if k == 0 else p / 2)
        length = torch.randint(3, 27, (n, 1), device=dev)
        start = torch.randint(-8, b, (n, 1), device=dev)
        trial = out & ~(use & (pos >= start) & (pos < start + length))
        enough = trial.float().mean(1, keepdim=True) >= min_keep
        out = torch.where(enough, trial, out)
    return out


def ariel_mask(wl):
    """True for the bins that a spectrum from Extension 1 fills."""
    wl = np.asarray(wl)
    return ((wl >= 1.95) & (wl <= 3.9)) | ((wl > 0.6) & (wl < 0.8))


class Scaler:
    """Mean and spread of the side inputs and targets, from the train split only."""

    def __init__(self, stats):
        self.stats = {k: list(map(float, v)) for k, v in stats.items()}

    @classmethod
    def fit(cls, data):
        _, scalars, scale = normalise(
            *(torch.tensor(a, dtype=torch.float32) for a in (data.spectra, data.noise)),
            torch.ones(data.spectra.shape, dtype=torch.bool)
        )
        aux = aux_array(data.aux, len(data))
        height = F.height_features(scale[:, 0].log10(), torch.tensor(aux)).numpy()
        y = data.targets[TARGETS].to_numpy(float)
        return cls(
            dict(
                scalar_mean=scalars.mean(0),
                scalar_std=scalars.std(0),
                aux_mean=np.nanmean(aux, 0),
                aux_std=np.nanstd(aux, 0),
                height_mean=np.nanmean(height, 0),
                height_std=np.nanstd(height, 0),
                y_mean=y.mean(0),
                y_std=y.std(0),
                wl=data.wl,
            )
        )

    def t(self, key, device="cpu"):
        return torch.tensor(self.stats[key], dtype=torch.float32, device=device)


def extra_side(features, z, m, wl, scale, aux, known, scaler):
    """The hand made scalars named in `features`, joined into one block."""
    out = []
    if "bands" in features or "ratios" in features:
        depths, seen = F.band_depths(z, m, wl)
        if "bands" in features:
            out += [depths, seen]
        if "ratios" in features:
            out.append(F.band_ratios(depths, seen))
    if "slope" in features:
        out.append(F.short_slope(z, m, wl))
    if "offsets" in features:
        out.append(F.channel_offsets(z, m, wl))
    if "height" in features:
        h = F.height_features(scale[:, 0].clamp_min(1e-12).log10(), torch.nan_to_num(aux))
        h = (h - scaler.t("height_mean", z.device)) / scaler.t("height_std", z.device)
        ok = known[:, [0, 3, 5]].all(1, keepdim=True)
        out.append(torch.where(ok, h.clamp(-5, 5), torch.zeros_like(h)))
    return out


def build_inputs(depth, noise, mask, aux, scaler, side_mode="full", features=(), aux_keep=None):
    """Return (x, side). x is (N, channels, 52): spectrum, mask, then any extra channels.

    side is one vector per planet. side_mode "none" leaves only the shape of the spectrum.
    """
    dev = depth.device
    z, scalars, scale = normalise(depth, noise, mask)
    m = mask.float()
    channels = [z, m]
    if "snr" in features:
        channels.append(F.snr_channel(z, noise / scale, m))
    if "diff" in features:
        channels += F.differences(z, m)
    s = ((scalars - scaler.t("scalar_mean", dev)) / scaler.t("scalar_std", dev)).clamp(-5, 5)
    known = torch.isfinite(aux)
    if aux_keep is not None:
        known = known & aux_keep
    if side_mode != "full":
        known = torch.zeros_like(known)
    a = (torch.nan_to_num(aux) - scaler.t("aux_mean", dev)) / scaler.t("aux_std", dev)
    a = torch.where(known, a.clamp(-5, 5), torch.zeros_like(a))
    if side_mode == "none":
        s = s * 0
    wl = F.wavelengths(scaler.stats["wl"], dev) if features else None
    extra = extra_side(features, z, m, wl, scale, aux, known, scaler)
    return torch.stack(channels, 1), torch.cat([s, a, known.float(), *extra], 1)


class Split:
    """One split of the ABC data, kept on the device so that training is fast."""

    def __init__(self, data, scaler, device, noise_seed=None, masks=None):
        depth = data.spectra.astype(np.float64)
        if noise_seed is not None:  # one fixed noisy copy, the same every run
            depth = depth + np.random.default_rng(noise_seed).normal(0.0, data.noise)
        self.depth_np = depth
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.depth, self.noise = f(depth), f(data.noise)
        self.aux = f(aux_array(data.aux, len(data)))
        y = f(data.targets[TARGETS].to_numpy(float))
        self.y = (y - scaler.t("y_mean", device)) / scaler.t("y_std", device)
        self.mask = (
            torch.ones_like(self.depth, dtype=torch.bool)
            if masks is None
            else torch.tensor(masks, dtype=torch.bool, device=device)
        )
        self.scaler, self.device = scaler, device

    def __len__(self):
        return len(self.depth)

    def train_batch(self, idx, side_mode, features=(), ariel_share=0.0):
        """Noisy spectra with hidden bins. ariel_share of them keep only the Extension 1 bins."""
        depth, noise = self.depth[idx], self.noise[idx]
        depth = depth + noise * torch.randn_like(noise)  # fresh noise every time
        mask = hide_blocks(self.mask[idx])
        n = len(idx)
        if ariel_share > 0:
            ariel = torch.tensor(ariel_mask(self.scaler.stats["wl"]), device=self.device)
            pick = torch.rand(n, 1, device=self.device) < ariel_share
            mask = torch.where(pick, self.mask[idx] & ariel, mask)
        # sometimes hide all facts, or single facts, because real planets can lack them
        keep = (torch.rand(n, 1, device=self.device) > 0.2) & (
            torch.rand(n, len(AUX), device=self.device) > 0.1
        )
        x, side = build_inputs(
            depth, noise, mask, self.aux[idx], self.scaler, side_mode, features, keep
        )
        return x, side, self.y[idx]

    def eval_batch(self, idx, side_mode, features=()):
        x, side = build_inputs(
            self.depth[idx],
            self.noise[idx],
            self.mask[idx],
            self.aux[idx],
            self.scaler,
            side_mode,
            features,
        )
        return x, side, self.y[idx]


def random_masks(n, b, seed):
    """Fixed block masks, used to check validation planets with partial spectra."""
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    m = hide_blocks(torch.ones(n, b, dtype=torch.bool), p=1.0).numpy()
    torch.set_rng_state(state)
    return m
