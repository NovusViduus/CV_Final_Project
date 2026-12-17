"""Small synthetic detector files for local checks. No challenge observations."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import ext1

GAIN, OFFSET = 0.4369, -1000.0
WL = np.r_[0.7, np.linspace(1.951761, 3.895036, 282)]


def simulate(root, n_planets=1, pairs=748, seed=0, jitter=0.05, visits=1, noise=1.0):
    """Write a small copy of the Kaggle folder: same file names, columns, shapes and units."""
    rng, root = np.random.default_rng(seed), Path(root)
    ids = np.sort(rng.choice(np.arange(10**6, 10**9), n_planets, replace=False))
    (root / "train").mkdir(parents=True)
    pd.DataFrame([WL], columns=[f"wl_{i + 1}" for i in range(283)]).to_csv(
        root / "wavelengths.csv", index=False)
    pd.DataFrame({f"{s}_adc_{k}": [v] for s in ext1.SENSORS for k, v in
                  (("gain", GAIN), ("offset", OFFSET))}).to_csv(root / "adc_info.csv", index=False)
    step = 7.8 / pairs
    hours = (np.arange(pairs)[:, None] * step + [0, step * 0.5]).ravel()
    axis_um = np.full(356, np.nan)
    d = WL[2] - WL[1]
    axis_um[:] = WL[1] + (np.arange(356) - 39) * d
    col = {"AIRS-CH0-axis0-h": hours, "AIRS-CH0-axis2-um": axis_um}
    pd.DataFrame({k: pd.Series(v) for k, v in col.items()}).to_parquet(root / "axis_info.parquet")
    star = pd.DataFrame(dict(planet_id=ids, Rs=1.0, Ms=1.0, Ts=5500.0, Mp=1.0, e=0.0,
                             P=rng.uniform(3, 7, n_planets), sma=rng.uniform(8, 14, n_planets),
                             i=rng.uniform(88, 90, n_planets)))
    star.to_csv(root / "train_star_info.csv", index=False)
    bumps = np.exp(-0.5 * ((WL[None] - np.array([[2.7], [3.3], [0.7]])) / 0.12) ** 2)
    level = rng.uniform(0.006, 0.03, (n_planets, 1))
    truth = level * (1 + rng.normal(0, 0.02, (n_planets, 3)) @ bumps)
    table = pd.DataFrame(truth, columns=[f"wl_{i + 1}" for i in range(283)])
    table.insert(0, "planet_id", ids)
    table.to_csv(root / "train.csv", index=False)

    rows = np.arange(32)[:, None]
    tracks = {}
    for n, planet in enumerate(ids):
        for v in range(visits):
            walk = np.cumsum(rng.normal(0, 1, (pairs, 2)), 0)
            walk = jitter * (walk - walk.mean(0)) / walk.std()
            tracks[planet, v] = walk
            t = hours.reshape(-1, 2).mean(1)
            s = star.iloc[n]
            mid = rng.uniform(3.5, 4.3)
            drift = 1 + 0.002 * (t / 7.8) - 0.001 * (t / 7.8) ** 2
            for sensor, (h, w) in ext1.SENSORS.items():
                fast = 12 if sensor == "FGS1" else 1
                tr = np.repeat(walk, fast, 0)
                if sensor == "FGS1":
                    dip = 1 - truth[n, 0] * _shape(t, s, mid, truth[n, 0], 0.4)
                    light = np.repeat(dip * drift, fast)[:, None]
                    peak, sy, long, short = np.array([2e4]), 2.5, 0.2, 0.1
                else:
                    peak = 900 * np.exp(-0.5 * ((axis_um - 2.4) / 0.9) ** 2)
                    depth = np.interp(axis_um, WL[1:], truth[n, 1:])
                    base = _shape(t, s, mid, truth[n, 1:].mean(), 0.1)
                    light = (1 - base[:, None] * depth) * drift[:, None]
                    sy, long, short = 2.0, 4.6, 0.1
                prof = np.exp(-0.5 * ((rows[None, :, 0] - 15.5 - tr[:, :1]) / sy) ** 2)
                if sensor == "FGS1":
                    across = np.exp(-0.5 * ((np.arange(w) - 15.5 - tr[:, 1:]) / sy) ** 2)
                else:
                    across = np.ones((len(tr), w))
                # electrons per second, then the same steps as the detector, backwards
                rate = prof[:, :, None] * (across * peak * light)[:, None, :] + 2.0
                flat = rng.normal(1, 0.02, (h, w))
                dark = np.abs(rng.normal(0.02, 0.002, (h, w)))
                dead = rng.random((h, w)) < 0.002
                coef = np.zeros((6, h, w))
                coef[1], coef[2] = 1.0, 1e-7
                reads = np.empty((2 * len(tr), h, w), np.float32)
                reads[0::2] = 300
                gained = rate * (long - short) * flat
                gained = gained + noise * rng.normal(size=gained.shape) * np.sqrt(gained + 50)
                reads[1::2] = 300 + gained + dark * (long - short)
                reads = (-1 + np.sqrt(1 + 4e-7 * reads)) / 2e-7  # undo y = x + 1e-7 x^2
                reads[:, dead] = 0
                counts = np.clip(np.rint((reads - OFFSET) * GAIN), 0, 65535).astype(np.uint16)
                folder = root / "train" / str(planet)
                cal = folder / f"{sensor}_calibration_{v}"
                cal.mkdir(parents=True)
                save = lambda a, p: pd.DataFrame(
                    a, columns=[f"column_{i}" for i in range(a.shape[1])]).to_parquet(p)
                save(counts.reshape(len(counts), -1), folder / f"{sensor}_signal_{v}.parquet")
                for name, a in (("flat", flat), ("dark", dark), ("dead", dead), ("read", dark)):
                    save(a, cal / f"{name}.parquet")
                save(coef.reshape(-1, w), cal / "linear_corr.parquet")
    return ids, truth, tracks


def _shape(t, star, t0, depth, u):
    return ext1.blocked_light(t, star, t0, np.sqrt(depth), u) / depth
