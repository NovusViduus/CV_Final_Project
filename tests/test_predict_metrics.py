"""The API for teammates, the metrics and physics sanity checks."""

import json
import time

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import ROOT, tiny_model

from ext2_composition.data import TARGETS
from ext2_composition.evaluate import evaluate_split, scores
from ext2_composition.predict import CompositionModel, file_id
from ext2_composition.train import VAL_NOISE_SEED
from spectra_loader import load_abc


# metrics -----------------------------------------------------------------------------------
def test_scores_on_known_numbers():
    y, mean = np.array([0.0, 1, 2, 3]), np.array([0.0, 1, 2, 5])
    s = scores(y, mean, np.array([1.0, 1, 1, 1.5]))
    assert s["rmse"] == pytest.approx(1.0)
    assert s["r2"] == pytest.approx(1 - 4 / 5)
    assert s["coverage68"] == 0.75  # the last one misses by 2, sigma is 1.5
    assert s["coverage95"] == 1.0  # but it is inside 1.96 * 1.5


def test_perfect_and_mean_guesses():
    y = np.random.default_rng(0).normal(size=5000)
    assert scores(y, y, np.ones(5000))["r2"] == 1
    flat = scores(y, np.full(5000, y.mean()), np.full(5000, y.std()))
    assert flat["r2"] == pytest.approx(0, abs=1e-9)
    assert flat["coverage68"] == pytest.approx(0.68, abs=0.03)
    assert flat["coverage95"] == pytest.approx(0.95, abs=0.02)


# API ---------------------------------------------------------------------------------------
def test_save_load_predict_round_trip(tiny, fake_abc, tmp_path):
    a = tiny.predict(fake_abc.spectra, fake_abc.noise, aux=fake_abc.aux)
    b = CompositionModel.load(tiny.save(tmp_path / "m")).predict(
        fake_abc.spectra, fake_abc.noise, aux=fake_abc.aux
    )
    for k in ("mean", "sigma"):
        assert list(a[k].columns) == TARGETS and len(a[k]) == len(fake_abc)
        pd.testing.assert_frame_equal(a[k], b[k])
    assert (a["sigma"] > 0).all().all()


def test_nan_bins_and_mask_mean_the_same(tiny, fake_abc):
    depth, noise = fake_abc.spectra[:4].copy(), fake_abc.noise[:4]
    mask = np.ones(depth.shape, bool)
    mask[:, 5:20] = False
    by_mask = tiny.predict(depth, noise, mask)["mean"]
    depth[:, 5:20] = np.nan
    pd.testing.assert_frame_equal(by_mask, tiny.predict(depth, noise)["mean"])
    assert np.isfinite(by_mask.to_numpy()).all()


@pytest.mark.parametrize("cfg", [dict(model="vit"), dict(model="mlp", features=["bands", "snr"])])
def test_few_bins_and_one_spectrum(scaler, fake_abc, cfg):
    model = tiny_model(scaler, **cfg)
    mask = np.zeros(52, bool)
    mask[[0, 10, 20, 30, 40]] = True
    out = model.predict(fake_abc.spectra[0], fake_abc.noise[0], mask)
    assert out["mean"].shape == (1, 6) and np.isfinite(out["sigma"].to_numpy()).all()


def test_clear_errors(tiny, fake_abc):
    with pytest.raises(ValueError, match="52"):
        tiny.predict(np.ones((2, 283)), np.ones((2, 283)))
    with pytest.raises(ValueError, match="52"):
        tiny.predict(fake_abc.spectra[:2], fake_abc.noise[:1])
    with pytest.raises(ValueError, match="at least 5"):
        tiny.predict(fake_abc.spectra[:1], fake_abc.noise[:1], np.arange(52)[None] < 4)


def test_works_without_mps(tiny, fake_abc, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    model = CompositionModel.load(tiny.save(tmp_path / "m"))
    assert model.device == "cpu"
    model.predict(fake_abc.spectra[:2], fake_abc.noise[:2])


def test_a_thousand_spectra_in_under_five_seconds(tiny):
    depth = np.random.default_rng(0).normal(0.01, 1e-4, (1000, 52))
    start = time.perf_counter()
    tiny.predict(depth, np.full_like(depth, 2e-5))
    assert time.perf_counter() - start < 5


def test_evaluate_split_gives_every_metric(tiny, fake_abc):
    table = evaluate_split("m", tiny, fake_abc, fake_abc.spectra)
    assert set(table.metric) == {"rmse", "r2", "coverage68", "coverage95"}
    assert set(table.target) == set(TARGETS) and np.isfinite(table.value).all()


# physics, with the real trained model ---------------------------------------------------------
NOISE = 2e-5


def with_band(wl, centre, width, height):
    return 0.01 + height * np.exp(-0.5 * ((wl - centre) / width) ** 2)


def ask(model, depth):
    out = model.predict(depth, np.full(52, NOISE))
    return out["mean"].iloc[0], out["sigma"].iloc[0]


def test_water_bands_raise_water(best_model):
    wl = best_model.wl
    bump = sum(
        with_band(wl, c, w, h) - 0.01
        for c, w, h in (
            (1.41, 0.07, 2e-4),
            (1.88, 0.07, 2.5e-4),
            (2.7, 0.15, 4e-4),
            (6.3, 0.6, 4e-4),
        )
    )
    flat, _ = ask(best_model, np.full(52, 0.01))
    wet, _ = ask(best_model, 0.01 + bump)
    assert wet["log_H2O"] > flat["log_H2O"] + 0.5


def test_co2_band_raises_co2(best_model):
    flat, _ = ask(best_model, np.full(52, 0.01))
    co2, _ = ask(best_model, with_band(best_model.wl, 4.31, 0.15, 5e-4))
    assert co2["log_CO2"] > flat["log_CO2"] + 0.5


@pytest.fixture(scope="module")
def flat_planets(best_model):
    """Error and sigma on the val planets with the flattest spectra, without star facts."""
    val = load_abc(ROOT / "data" / "shared").subset("val")
    k = val.spectra.std(1) / np.median(val.noise, 1) < 1.5
    val = val.subset(np.flatnonzero(k))
    assert len(val) > 100
    depth = val.spectra + np.random.default_rng(VAL_NOISE_SEED).normal(0, val.noise)
    out = best_model.predict(depth, val.noise)
    return val.targets[TARGETS].reset_index(drop=True) - out["mean"], out["sigma"]


def test_error_bars_are_honest_on_flat_spectra(flat_planets):
    """About 68 and 95 percent of the true values must be inside the 1 and 1.96 sigma bars."""
    error, sigma = flat_planets
    for gas in TARGETS[1:]:
        assert 0.58 < (error[gas].abs() <= sigma[gas]).mean() < 0.80, gas
        assert (error[gas].abs() <= 1.96 * sigma[gas]).mean() > 0.88, gas


def test_flat_spectrum_is_not_confident(best_model, best_config, flat_planets):
    """
    A perfectly flat noisy spectrum must give low gases and a sigma that is not too small.

    The limit on sigma has a physical reason. A planet with a lot of a gas shows its bands, above
    all carbon dioxide at 4.31 micron. So a flat spectrum does rule out high values, and the
    flatter it is, the fewer amounts still fit. In the training data the true spread of carbon
    dioxide falls from 0.76 to 0.46 dex as the limit on signal over noise goes from 1.5 to 1.3. A
    fixed share of the full spread is therefore the wrong limit. Instead, sigma may not be clearly
    smaller than the real error of the model on the flattest planets.
    """
    rng = np.random.default_rng(0)
    depth = 0.01 + rng.normal(0, NOISE, (200, 52))
    out = best_model.predict(depth, np.full_like(depth, NOISE))
    stats, error = best_config["scaler"], flat_planets[0]
    for gas, average, spread in zip(TARGETS[1:], stats["y_mean"][1:], stats["y_std"][1:]):
        assert out["sigma"][gas].median() > 0.8 * np.sqrt((error[gas] ** 2).mean()), gas
        assert out["mean"][gas].median() < average + 0.25 * spread, gas


# regression ----------------------------------------------------------------------------------
@pytest.mark.slow
def test_saved_model_still_gives_the_saved_scores(best_model, best_config):
    """Uses val on purpose. The test split is scored once, by evaluate.py, and never by a test."""
    path = ROOT / "results" / "ext2" / "analysis" / "ablation.csv"
    if not path.exists():
        pytest.skip("run ext2_composition.analysis.ablation first")
    val = load_abc(ROOT / "data" / "shared").subset("val")
    depth = val.spectra + np.random.default_rng(VAL_NOISE_SEED).normal(0, val.noise)
    new = evaluate_split("now", best_model, val, depth).query("metric == 'r2'")
    old = pd.read_csv(path).set_index("run").loc[best_config["name"]]
    for target, value in zip(new.target, new.value):
        assert value == pytest.approx(old[f"r2_{target}"], abs=0.005), target


def test_saved_test_scores_belong_to_the_best_model():
    """The test split was scored one time, and the winner there is the model we ship."""
    path = ROOT / "results" / "ext2" / "test_run.json"
    if not path.exists():
        pytest.skip("run ext2_composition.evaluate first")
    runs = json.loads(path.read_text())
    assert len(runs) == 1
    assert runs[0]["weights"][runs[0]["best_on_val"]] == file_id(
        ROOT / "ext2_composition/runs/best"
    )


def test_second_test_run_is_refused(tmp_path, monkeypatch):
    from ext2_composition import evaluate

    (tmp_path / "test_run.json").write_text("[]")
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr("sys.argv", ["evaluate"])
    with pytest.raises(SystemExit, match="already scored"):
        evaluate.main()


def test_best_model_has_the_lowest_gas_loss_on_val(best_config):
    from ext2_composition.evaluate import CANDIDATES

    path = ROOT / "results" / "ext2" / "analysis" / "val_losses.csv"
    if not path.exists():
        pytest.skip("run ext2_composition.evaluate first")
    loss = pd.read_csv(path).set_index("run")["val_nll_gases"]
    assert loss[[r for r in CANDIDATES if r in loss]].idxmin() == best_config["name"]
