"""
Step 5: how the error depends on the true amount of each gas, on the val split.

Two levels are reported for each gas. "Seen above" is where the mean prediction starts to rise
from its floor. "Measured above" is where the typical error and the predicted sigma both stay
below 0.5 dex (a factor of 3). Both are needed: a model stuck on its low guess is sometimes right
by luck, but then its sigma is large.

Planets are also split by how large their features should be, from temperature and size, over the
noise. Splitting by the real feature size would be unfair: it depends on the gases themselves.

    python -m ext2_composition.analysis.detectability
"""

import numpy as np
import pandas as pd

from spectra_loader import load_abc

from ..data import TARGETS
from ..predict import CompositionModel
from ..train import RUNS, VAL_NOISE_SEED
from . import OUT

STEP = 0.5  # width of the abundance groups, in dex
GOOD = 0.5  # typical error that counts as measured, in dex
RISE = 0.3  # the prediction must rise this much (dex) to count as a detection


def table_for(y, mean, sigma, label, spread):
    """Error, mean prediction and mean sigma in groups of true abundance."""
    rows = []
    for lo in np.arange(np.floor(y.min()), y.max(), STEP):
        k = (y >= lo) & (y < lo + STEP)
        if k.sum() >= 30:
            rows.append(
                dict(
                    group=label,
                    true_low=lo,
                    true_high=lo + STEP,
                    n=int(k.sum()),
                    rmse=np.sqrt(((y - mean)[k] ** 2).mean()),
                    mean_prediction=mean[k].mean(),
                    mean_sigma=sigma[k].mean(),
                    prior_sigma=spread,
                )
            )
    return rows


def detection_level(t):
    """Lowest abundance where the mean prediction leaves its floor and stays above it."""
    floor = t["mean_prediction"].iloc[:2].mean()
    above = (t["mean_prediction"] > floor + RISE).to_numpy()
    first = len(above) - np.argmin(above[::-1]) if not above.all() else 0
    return t["true_low"].iloc[first] if first < len(t) else np.nan


def measured_level(t):
    """Lowest abundance from which the error and the sigma both stay below GOOD."""
    good = ((t["rmse"] < GOOD) & (t["mean_sigma"] < GOOD)).to_numpy()
    first = len(good) - np.argmin(good[::-1]) if not good.all() else 0
    if first == len(t):
        return np.nan
    return np.fmax(t["true_low"].iloc[first], detection_level(t))  # seen first, then measured


def expected_signal(data):
    """Size the features should have (in relative units) over the noise, whatever the gases."""
    a = data.aux
    height = data.targets["planet_temp"] / a["planet_surface_gravity"]
    size = a["planet_radius_m"] * height / a["star_radius_m"] ** 2
    return size.to_numpy() / np.median(data.noise, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = load_abc("data/shared").subset("val")
    cm = CompositionModel.load(RUNS / "best")
    depth = val.spectra + np.random.default_rng(VAL_NOISE_SEED).normal(0, val.noise)
    p = cm.predict(depth, val.noise, aux=val.aux)
    signal = expected_signal(val)
    low, high = np.quantile(signal, [1 / 3, 2 / 3])
    groups = {
        "all planets": signal > 0,
        "hardest third of planets": signal < low,
        "easiest third of planets": signal >= high,
    }
    rows, levels = [], []
    for target in TARGETS[1:]:
        y = val.targets[target].to_numpy()
        for label, k in groups.items():
            t = pd.DataFrame(
                table_for(
                    y[k],
                    p["mean"][target].to_numpy()[k],
                    p["sigma"][target].to_numpy()[k],
                    label,
                    y.std(),
                )
            )
            t.insert(0, "target", target)
            rows.append(t)
            levels.append(
                dict(
                    target=target,
                    group=label,
                    n=int(k.sum()),
                    seen_above=detection_level(t),
                    measured_above=measured_level(t),
                )
            )
    pd.concat(rows).to_csv(OUT / "detectability.csv", index=False, float_format="%.4f")
    levels = pd.DataFrame(levels)
    levels.to_csv(OUT / "detection_levels.csv", index=False)
    print(levels.to_string(index=False))


if __name__ == "__main__":
    main()
