"""Extension 1 on simulated Ariel files with a known answer. No download needed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ext1_ariel import ext1  # noqa: E402

from ext1_ariel.simulated import WL, simulate  # noqa: E402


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


def test_training_normalization_ignores_the_evaluation_rows():
    depth = np.full((6, 283), .02)
    err = np.full_like(depth, .0002)
    sigma = err.copy()
    train = np.array([0, 1])
    first = ext1.cnn_inputs(depth, err, depth, sigma, train)
    sigma[2:] *= 5
    second = ext1.cnn_inputs(depth, err, depth, sigma, train)
    np.testing.assert_allclose(first[train], second[train])


def test_failed_fits_cannot_leave_too_few_training_planets(tmp_path):
    tables, ids = fake_run(tmp_path, n=32)
    for planet in ids:
        path = tmp_path / "curves" / f"{planet}.npz"
        with np.load(path) as archive:
            data = dict(archive)
        for key in ("depth_plain", "depth_jitter"):
            data[key] *= 8
        np.savez(path, **data)
    with pytest.raises(ValueError, match="usable training"):
        ext1.learn(tmp_path / "curves", tables, tmp_path / "ext1", seeds=1, epochs=1)


def test_grazing_planet_has_an_identifiable_transit():
    """Ariel 3062170297. At radius 0.10, the planet never intersects the star."""
    star = dict(P=7.532734136637172, sma=16.829360408679374, i=86.16961755832372)
    hours = np.linspace(0, 7.8, 187)
    design = ext1.design(hours, None)
    assert not ext1.blocked_light(hours, star, 3.9, .10, .2).any()
    # Test a known synthetic radius, without using the challenge spectrum as an input.
    dip = ext1.blocked_light(hours, star, 3.9, .16, .3)
    flux = 1 - dip + np.random.default_rng(0).normal(0, 1e-6, len(hours))
    shape = ext1.fit_shape(hours, flux, star, design)
    depth, err = ext1.fit_depths(hours, flux[:, None], star, shape, design)
    assert depth[0] == pytest.approx(.16**2, abs=5e-4)
    assert np.isfinite(err[0]) and err[0] > 0


def test_no_possible_transit_is_explicit():
    hours = np.linspace(0, 7.8, 187)
    star = dict(P=7.5, sma=17., i=80.)
    with pytest.raises(ValueError, match="overlap"):
        ext1.fit_shape(hours, np.ones_like(hours), star, ext1.design(hours, None))


def test_full_notebook_uses_the_same_detector():
    """Logging callbacks are the only instrumentation in the 1,100-planet run."""
    import json
    import re

    root = Path(ext1.__file__).parent
    book = json.loads((root / "ext1_full.ipynb").read_text())
    embedded = "".join(book["cells"][1]["source"]).split("\n", 1)[1]
    detector = re.sub(r"(?ms)^ *# Begin progress\n.*?^ *# End progress\n", "", embedded)
    assert detector == (root / "ext1.py").read_text()
