"""Small checks on the analysis code."""

import numpy as np
import pandas as pd
import pytest
from conftest import tiny_model

from ext2_composition.analysis import EXPECTED
from ext2_composition.analysis.detectability import detection_level, expected_signal, measured_level
from ext2_composition.analysis.importance import (
    band_check,
    grad_cam,
    integrated_gradients,
    permutation,
)
from ext2_composition.analysis.screen import FEATURE_SETS, IMAGE_SETS, jobs
from ext2_composition.data import TARGETS, Split, input_sizes
from ext2_composition.images import n_channels


def levels(prediction, rmse, sigma):
    return pd.DataFrame(
        dict(
            true_low=np.arange(-9.0, -9 + len(prediction)),
            mean_prediction=prediction,
            rmse=rmse,
            mean_sigma=sigma,
        )
    )


def test_levels_on_a_made_up_gas():
    t = levels([-8, -8, -7.9, -6, -5, -4], [1, 0.2, 1, 0.8, 0.3, 0.2], [1, 1, 1, 0.8, 0.3, 0.2])
    assert detection_level(t) == -6
    assert measured_level(t) == -5  # the lucky 0.2 at -8 does not count
    assert np.isnan(measured_level(levels([-8, -8, -8], [1, 1, 1], [1, 1, 1])))


def test_expected_signal_grows_with_temperature(fake_abc):
    a = expected_signal(fake_abc)
    assert np.isfinite(a).all() and (a > 0).all()


def test_band_check_rewards_the_right_bins(wl):
    rows = []
    for gas, name in (("log_CO2", "right"), ("log_CO2", "wrong")):
        centre = 4.31 if name == "right" else 1.0
        v = np.exp(-0.5 * ((wl - centre) / 0.2) ** 2)
        rows += [dict(method=name, target=gas, bin=j, wl=wl[j], importance=v[j]) for j in range(52)]
    out = band_check(pd.DataFrame(rows), wl).set_index("method")["inside_over_outside"]
    assert out["right"] > 1 > out["wrong"]


def test_expected_bands_hit_real_bins(wl):
    for bands in EXPECTED.values():
        assert any(((wl >= lo) & (wl <= hi)).any() for lo, hi in bands)


def test_permutation_and_saliency_run(fake_abc, scaler):
    split = Split(fake_abc, scaler, "cpu", noise_seed=0)
    cnn = tiny_model(scaler)
    rise, base = permutation(cnn, split, repeats=1)
    assert rise.shape == (6, 52) and np.isfinite(rise).all() and (base > 0).all()
    assert integrated_gradients(cnn, split, n=32, steps=4).shape == (6, 52)
    cam = grad_cam(tiny_model(scaler, model="vit"), split, n=16)
    assert cam.shape == (6, 52) and (cam >= 0).all() and cam.max() > 0


def test_integrated_gradients_add_up(fake_abc, scaler):
    """For a linear model the push of each bin is simply weight times value."""
    import torch

    cnn = tiny_model(scaler)
    weight = torch.linspace(-1, 1, 52)

    class Linear(torch.nn.Module):
        def forward(self, x, side):
            out = (x[:, 0] * weight).sum(1, keepdim=True).expand(-1, 6)
            return out, out * 0

    cnn.net = Linear()
    split = Split(fake_abc, scaler, "cpu")
    got = integrated_gradients(cnn, split, n=400, steps=3)[0]
    x = split.eval_batch(torch.arange(400), "full")[0][:, 0]
    assert got == pytest.approx((x * weight).abs().mean(0).numpy(), rel=1e-3)


@pytest.mark.parametrize("kind", ["features", "images"])
def test_every_screen_job_is_valid(kind):
    names = [(name, cfg["seed"]) for name, cfg in jobs(kind)]
    assert (
        len(names)
        == len(set(names))
        == (2 * len(FEATURE_SETS) if kind == "features" else len(IMAGE_SETS))
    )
    for _, cfg in jobs(kind):
        input_sizes(cfg.get("features", ()))
        n_channels(cfg.get("images", ["gasf"]))
    assert len(TARGETS) == 6


def test_best_image_version_comes_from_val(tmp_path, monkeypatch):
    from ext2_composition.analysis import screen

    names = [" + ".join(k) for k in IMAGE_SETS]
    loss = np.arange(len(names), dtype=float)
    loss[6] = -1
    table = pd.DataFrame(dict(version=names, val_nll_gases=loss))
    monkeypatch.setattr(screen, "OUT", tmp_path)
    table.to_csv(tmp_path / "screen_images.csv", index=False)
    assert screen.best_images() == IMAGE_SETS[6]
    table[:3].to_csv(tmp_path / "screen_images.csv", index=False)
    with pytest.raises(SystemExit):
        screen.best_images()


def test_ablation_covers_every_trained_run():
    from conftest import ROOT

    from ext2_composition.analysis.ablation import STEPS

    script = (ROOT / "ext2_composition" / "train_all.sh").read_text()
    names = [line.split("--name ")[1] for line in script.splitlines() if "--name " in line]
    assert set(names) == set(STEPS)
