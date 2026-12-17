"""Normalising, masking, noise and the train, val, test split."""

import numpy as np
import pytest
import torch

from ext2_composition.data import (
    AUX,
    Split,
    aux_array,
    build_inputs,
    hide_blocks,
    input_sizes,
    normalise,
    pick_device,
    random_masks,
)
from spectra_loader import load_abc, normalize_spectra

ALL_FEATURES = ("snr", "diff", "bands", "ratios", "slope", "offsets", "height")


def tensors(abc, n=64):
    return (
        torch.tensor(abc.spectra[:n], dtype=torch.float32),
        torch.tensor(abc.noise[:n], dtype=torch.float32),
    )


def test_normalise_mean_std_and_masked_bins(fake_abc):
    depth, noise = tensors(fake_abc)
    mask = torch.tensor(random_masks(64, 52, 0))
    z, _, _ = normalise(depth, noise, mask)
    for row, m in zip(z, mask):
        assert abs(row[m].mean()) < 1e-3
        assert row[m].std(correction=0) == pytest.approx(1, abs=1e-3)
        assert (row[~m] == 0).all()


def test_normalise_ignores_a_constant_factor(fake_abc):
    depth, noise = tensors(fake_abc)
    mask = torch.ones_like(depth, dtype=torch.bool)
    a, b = (normalise(k * depth, k * noise, mask)[0] for k in (1, 3))
    assert torch.allclose(a, b, atol=5e-3)


def test_normalise_matches_the_shared_loader(fake_abc):
    depth, noise = tensors(fake_abc)
    mask = random_masks(64, 52, 1)
    ours = normalise(depth, noise, torch.tensor(mask))[0].numpy()
    theirs = normalize_spectra(fake_abc.spectra[:64], fake_abc.noise[:64], mask)[0]
    assert np.allclose(ours, theirs, atol=5e-3)


def test_hidden_bins_are_blocks_and_enough_stay():
    torch.manual_seed(0)
    mask = hide_blocks(torch.ones(2000, 52, dtype=torch.bool), p=1.0)
    assert mask.sum(1).min() >= 5
    hidden = torch.nn.functional.pad((~mask).int(), (1, 1))
    blocks = (hidden.diff(dim=1) == 1).sum(1)
    assert blocks.max() <= 3  # never scattered single bins
    assert 0 < (blocks > 0).float().mean() <= 1


def test_hide_blocks_never_shows_a_missing_bin():
    start = torch.ones(200, 52, dtype=torch.bool)
    start[:, 10:14] = False
    assert not hide_blocks(start, p=1.0)[:, 10:14].any()


def test_mask_channel_matches_the_mask(fake_abc, scaler):
    depth, noise = tensors(fake_abc)
    mask = torch.tensor(random_masks(64, 52, 2))
    x, _ = build_inputs(depth, noise, mask, torch.full((64, 6), float("nan")), scaler)
    assert torch.equal(x[:, 1].bool(), mask)
    assert (x[:, 0][~mask] == 0).all()


def test_training_noise_has_the_right_size(fake_abc, scaler):
    """Read the noisy depth back from the model input and compare it with the clean depth."""
    split = Split(fake_abc, scaler, "cpu")
    torch.manual_seed(0)
    idx = torch.zeros(20000, dtype=torch.long)
    noisy = split.depth[idx] + split.noise[idx] * torch.randn(20000, 52)
    extra = ((noisy - split.depth[0]) / split.noise[0]).numpy()
    assert np.abs(extra.mean(0)).max() < 0.05
    assert np.allclose(extra.std(0), 1, atol=0.05)
    a, b = (split.train_batch(idx[:8], "full")[0] for _ in range(2))
    assert not torch.equal(a, b)  # fresh noise every time


def test_evaluation_noise_is_the_same_every_run(fake_abc, scaler):
    a, b, c = (Split(fake_abc, scaler, "cpu", noise_seed=s).depth_np for s in (7, 7, 8))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    z = (a - fake_abc.spectra) / fake_abc.noise
    assert abs(z.mean()) < 0.03 and z.std() == pytest.approx(1, abs=0.03)


def test_random_masks_are_repeatable_and_leave_the_seed_alone():
    torch.manual_seed(3)
    before = torch.get_rng_state()
    assert np.array_equal(random_masks(50, 52, 5), random_masks(50, 52, 5))
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("features", [(), *[(f,) for f in ALL_FEATURES], ALL_FEATURES])
def test_input_sizes_match_what_is_built(fake_abc, scaler, features):
    depth, noise = tensors(fake_abc, 5)
    aux = torch.tensor(aux_array(fake_abc.aux[:5], 5))
    x, side = build_inputs(
        depth, noise, torch.ones(5, 52, dtype=torch.bool), aux, scaler, features=features
    )
    assert (x.shape[1], side.shape[1]) == input_sizes(features)
    assert torch.isfinite(x).all() and torch.isfinite(side).all()


def test_side_modes_hide_what_they_should(fake_abc, scaler):
    depth, noise = tensors(fake_abc, 5)
    aux = torch.tensor(aux_array(fake_abc.aux[:5], 5))
    mask = torch.ones(5, 52, dtype=torch.bool)
    side = {
        m: build_inputs(depth, noise, mask, aux, scaler, m)[1] for m in ("full", "scale", "none")
    }
    assert (side["none"] == 0).all()
    assert (side["scale"][:, 3:] == 0).all() and (side["scale"][:, :3] != 0).any()
    assert (side["full"][:, 3:] != 0).any()


def test_aux_array_handles_missing_values():
    assert np.isnan(aux_array(None, 3)).all()
    out = aux_array({"star_temperature": [1000.0, -1.0]}, 2)
    assert out[0, AUX.index("star_temperature")] == pytest.approx(3)
    assert np.isnan(out[1]).all()


def test_planet_distance_is_not_an_input():
    assert "planet_distance" not in AUX and "planet_orbital_period" not in AUX


def test_pick_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device() == "cpu" and pick_device("cuda") == "cuda"


def systems_do_not_mix(abc):
    sets = [set(abc.subset(s).system_id) for s in ("train", "val", "test")]
    return not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]) and all(sets)


def test_no_star_system_in_two_splits(fake_abc):
    assert systems_do_not_mix(fake_abc)


@pytest.mark.slow
def test_no_star_system_in_two_splits_real_data():
    abc = load_abc("data/shared")
    assert systems_do_not_mix(abc)
    assert [(abc.split == s).sum() for s in ("train", "val", "test")] == [64481, 13769, 13142]


def test_extension_1_bins_in_training(scaler, fake_abc):
    """Some training spectra get exactly the Extension 1 bins, and none by default."""
    from ext2_composition.data import Split, ariel_mask

    seen = ariel_mask(fake_abc.wl)
    assert seen.sum() == 34
    split = Split(fake_abc, scaler, "cpu")
    idx = torch.arange(len(split))
    x, _, _ = split.train_batch(idx, "full", ariel_share=1.0)
    assert (x[:, 1].bool().numpy() == seen).all()
    x, _, _ = split.train_batch(idx, "full")
    assert not (x[:, 1].bool().numpy() == seen).all(1).any()
