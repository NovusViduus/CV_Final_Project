"""The networks, the loss and a short training run."""

import math

import numpy as np
import pytest
import torch

from ext2_composition.data import input_sizes
from ext2_composition.models import MODELS, build_model, gaussian_nll
from ext2_composition.train import fit, load_splits

CONFIGS = [
    dict(model="mlp"),
    dict(model="cnn"),
    dict(model="vit"),
    dict(model="cnn", features=["snr", "bands"]),
    dict(model="vit", images=["gasf", "lineplot"]),
    dict(model="vit", features=["snr"]),
]


def fake_input(cfg, n, visible=52):
    ch, side = input_sizes(cfg.get("features", ()))
    x = torch.randn(n, ch, 52)
    x[:, 1] = 0
    x[:, 1, :visible] = 1
    return x * x[:, 1:2], torch.randn(n, side)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: "_".join(map(str, c.values())))
@pytest.mark.parametrize("n,visible", [(1, 52), (64, 52), (3, 5)])
def test_output_shape_and_values(cfg, n, visible):
    model = build_model(cfg).eval()
    mean, logvar = model(*fake_input(cfg, n, visible))
    sigma = torch.exp(0.5 * logvar)
    assert mean.shape == logvar.shape == (n, 6)
    assert torch.isfinite(mean).all() and torch.isfinite(sigma).all() and (sigma > 0).all()


def test_loss_matches_a_hand_computed_value():
    mean, logvar, y = (
        torch.tensor([[v, w]]) for v, w in ((0.0, 1.0), (0.0, math.log(4)), (1.0, 3.0))
    )
    # target 1: (0 + 1) / 2 = 0.5.  target 2: (log 4 + 4 / 4) / 2 = 1.1931
    assert gaussian_nll(mean, logvar, y).item() == pytest.approx((0.5 + 1.193147) / 2, abs=1e-5)


@pytest.mark.parametrize("name", list(MODELS))
def test_can_memorise_32_samples(name):
    torch.manual_seed(0)
    cfg = dict(model=name)
    model = build_model(cfg)
    for part in model.modules():  # no dropout, we want it to memorise
        if isinstance(part, torch.nn.Dropout):
            part.p = 0.0
    x, side = fake_input(cfg, 32)
    y = torch.randn(32, 6)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(150):
        loss = ((model(x, side)[0] - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1  # guessing the mean would give about 1


def test_fit_learns_and_saves(fake_abc, tmp_path, monkeypatch):
    monkeypatch.setattr("ext2_composition.train.load_abc", lambda _: fake_abc)
    splits = load_splits("unused", "cpu", train_share=0.9)
    assert len(splits["train"]) == int(0.9 * (fake_abc.split == "train").sum())
    cfg = dict(name="t", model="mlp", epochs=3, batch=32, seed=1)
    a = fit(cfg, splits, tmp_path / "a")
    b = fit(cfg, splits, quiet=True)
    assert a["val_nll"] == pytest.approx(b["val_nll"], abs=1e-5)  # same seed, same result
    assert np.isfinite(a["val_nll_gases"])
    assert {p.name for p in (tmp_path / "a").iterdir()} == {
        "model.pt",
        "config.json",
        "history.csv",
    }


def test_vit_uses_the_extra_channel():
    """The spectrum over noise must reach the ViT, not only the CNN."""
    torch.manual_seed(0)
    cfg = dict(model="vit", features=["snr"])
    net = build_model(cfg).eval()
    x, _ = fake_input(cfg, 2)
    other = x.clone()
    other[:, 2] += 1
    with torch.no_grad():
        assert not torch.allclose(net.embed(x), net.embed(other))
