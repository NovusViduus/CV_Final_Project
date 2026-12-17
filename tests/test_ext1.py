"""Extension 1 on simulated Ariel files with a known answer. No download needed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ext1_ariel import ext1  # noqa: E402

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


def test_transit_model_matches_a_brute_force_star():
    star = dict(P=4.0, sma=10.0, i=88.5)
    grid = (np.arange(1500) + 0.5) / 750 - 1
    x, y = np.meshgrid(grid, grid)
    r2 = x**2 + y**2
    light = np.where(r2 < 1, 1 - 0.3 * (1 - np.sqrt(np.clip(1 - r2, 0, 1))), 0)
    hours, b = np.array([0.0, 0.8, 1.35, 3.0]), 10 * np.cos(np.radians(88.5))
    got = ext1.blocked_light(hours, star, 0.0, 0.12, 0.3)
    for t, value in zip(hours, got):
        phase = 2 * np.pi * t / 96
        z = np.hypot(10 * np.sin(phase), b * np.cos(phase))
        hidden = light[(x - z) ** 2 + y**2 < 0.12**2].sum() / light.sum()
        assert value == pytest.approx(hidden, abs=1.5e-4)


def test_optical_flow_finds_the_shift_even_when_the_star_dims():
    y, x = np.mgrid[:32, :32]
    rng = np.random.default_rng(0)
    true = rng.normal(0, 0.08, (200, 2))
    true -= true.mean(0)
    star = np.exp(-((y - 15.5 - true[:, :1, None]) ** 2 + (x - 15.5 - true[:, 1:, None]) ** 2) / 12)
    star = 1000 * star * np.linspace(1, 0.97, 200)[:, None, None] + 5
    star[:, 14, 17] = np.nan
    assert np.abs(ext1.optical_flow(star) - true).max() < 0.01
    # an empty background just below zero must not flip the answer
    assert np.abs(ext1.optical_flow(star - 5.002) - true).max() < 0.01


def test_kalman_smoother_beats_the_raw_track():
    rng = np.random.default_rng(1)
    true = np.cumsum(rng.normal(0, 0.01, 3000))
    seen = true + rng.normal(0, 0.05, 3000)
    assert np.std(ext1.kalman_smooth(seen) - true) < 0.45 * np.std(seen - true)
    assert np.allclose(ext1.kalman_smooth(np.zeros(50)), 0)


def test_one_planet_from_files_to_spectrum(tmp_path):
    ids, truth, tracks = simulate(tmp_path / "data", visits=2)
    tables = ext1.load_tables(tmp_path / "data")
    path = ext1.process_planet(ids[0], tables, tmp_path / "curves")
    d = np.load(path)
    z = (d["depth_jitter"] - truth[0]) / d["err_jitter"]
    assert d["visits"] == 2
    assert abs(d["depth_jitter"][1:].mean() / truth[0, 1:].mean() - 1) < 0.02
    assert np.median(np.abs(z)) < 1.5  # errors are honest
    seen = d["track_smooth"][:, 0] - d["track_smooth"][:, 0].mean()
    real = tracks[ids[0], 0][:600, 0]
    assert np.corrcoef(seen, real)[0, 1] > 0.95
    assert not list((tmp_path / "curves").glob("*.tmp*"))


def test_reversed_detector_axis_is_followed(tmp_path):
    simulate(tmp_path / "data", pairs=2)
    tables = ext1.load_tables(tmp_path / "data")
    up = ext1.airs_columns(tables)
    assert up[0] == 39 and up[-1] == 320
    name = "AIRS-CH0-axis2-um"
    tables["axis"] = pd.DataFrame({name: tables["axis"][name].dropna().to_numpy()[::-1]})
    assert (ext1.airs_columns(tables) == 355 - up).all()


def test_jitter_correction_does_not_eat_the_spectrum(tmp_path):
    """Without noise the corrected spectrum must be as good as the plain one."""
    ids, truth, _ = simulate(tmp_path / "data", jitter=0.2, noise=0.0)
    d = np.load(ext1.process_planet(ids[0], ext1.load_tables(tmp_path / "data"), tmp_path / "c"))
    miss = np.abs(d["depth_jitter"] - truth[0])[1:]
    assert 1e6 * np.median(miss) < 60


def fake_run(tmp_path, n=60):
    """Fitted spectra with noise, a fixed bias and a few failed fits, without making frames."""
    rng = np.random.default_rng(3)
    ids = np.arange(1000, 1000 + n)
    bumps = np.exp(-0.5 * ((WL[None] - np.array([[2.7], [3.3], [0.7]])) / 0.12) ** 2)
    truth = rng.uniform(0.006, 0.03, (n, 1)) * (1 + rng.normal(0, 0.02, (n, 3)) @ bumps)
    (tmp_path / "curves").mkdir()
    for i, t in zip(ids, truth):
        err = np.full(283, 1e-4)
        d = t * (1 + 0.02 * np.sin(WL)) + rng.normal(0, err)
        if i % 20 == 0:
            d = 3 * d
        np.savez(tmp_path / "curves" / f"{i}.npz", depth_plain=d + rng.normal(0, err),
                 err_plain=err * 1.4, depth_jitter=d, err_jitter=err)
    width = np.r_[0.2, np.gradient(WL[1:])]
    return dict(wl=WL, width=width, truth=pd.DataFrame(truth, index=ids)), ids


def test_learning_improves_the_spectra_and_exports_the_agreed_format(tmp_path):
    tables, ids = fake_run(tmp_path)
    run = ext1.learn(tmp_path / "curves", tables, tmp_path / "ext1", seeds=1, epochs=40)
    m = pd.read_csv(tmp_path / "ext1" / "metrics.csv")
    assert list(m.columns) == ["model", "target", "metric", "value"]
    assert list(m.model.unique()) == ext1.MODELS
    v = m[(m.metric == "median_abs_error_ppm") & (m.target == "AIRS-CH0")].set_index("model").value
    assert v["+ PCA"] < 0.7 * v["+ jitter"] < v["Baseline"]
    files = sorted((tmp_path / "ext1" / "spectra").glob("*.npz"))
    assert [int(f.stem) for f in files] == sorted(ids[run["test"]])  # unseen planets only
    f = np.load(files[0])
    assert all(f[k].shape == (283,) for k in ("wl", "width", "depth", "err"))
    assert f["width"][0] == 0.2 and (f["width"] > 0).all() and (f["err"] > 0).all()


def test_too_few_planets_is_a_clear_error(tmp_path):
    tables, _ = fake_run(tmp_path, n=5)
    with pytest.raises(ValueError, match="only 5 planets"):
        ext1.learn(tmp_path / "curves", tables, tmp_path / "ext1")


def test_notebook_holds_the_current_code():
    from ext1_ariel import make_notebook

    path = Path(make_notebook.__file__).with_name("ext1_kaggle.ipynb")
    assert path.read_text() == make_notebook.build(), "run python ext1_ariel/make_notebook.py"
