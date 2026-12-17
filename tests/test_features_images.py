"""Hand made features and the image versions of a spectrum."""

import numpy as np
import pytest
import torch

from ext2_composition import features as F
from ext2_composition import images as I


@pytest.fixture
def grid(wl):
    return F.wavelengths(wl, "cpu")


def boxed(grid, lo, hi, height=2.0):
    z = torch.zeros(1, 52)
    z[:, (grid >= lo) & (grid <= hi)] = height
    return z, torch.ones(1, 52)


def test_band_depth_on_a_known_band(grid):
    z, m = boxed(grid, 4.20, 4.40)
    depth, seen = F.band_depths(z, m, grid)
    got = dict(zip(F.BANDS, depth[0].tolist()))
    assert got["CO2_4.3"] == pytest.approx(2.0)
    assert got["H2O_1.4"] == got["CH4_3.3"] == 0
    assert (seen == 1).all()


def test_band_depth_is_zero_when_the_band_is_hidden(grid):
    z, m = boxed(grid, 4.20, 4.40)
    m[:, (grid >= 4.20) & (grid <= 4.40)] = 0
    depth, seen = F.band_depths(z, m, grid)
    j = list(F.BANDS).index("CO2_4.3")
    assert depth[0, j] == 0 and seen[0, j] == 0


def test_every_band_and_continuum_has_bins(grid):
    _, seen = F.band_depths(torch.zeros(1, 52), torch.ones(1, 52), grid)
    assert (seen == 1).all()


def test_ratios(grid):
    depth = torch.zeros(1, len(F.BANDS))
    depth[0, list(F.BANDS).index("CO2_4.3")] = 3.0
    depth[0, list(F.BANDS).index(F.RATIO_TO)] = 1.0
    ratios = F.band_ratios(depth, torch.ones_like(depth))
    others = [b for b in F.BANDS if b != F.RATIO_TO]
    assert ratios[0, others.index("CO2_4.3")] == pytest.approx(0.5, abs=1e-3)
    assert ratios.abs().max() <= 1


def test_slope_of_a_straight_line(grid):
    z = (-1.5 * grid.log())[None]
    assert F.short_slope(z, torch.ones(1, 52), grid).item() == pytest.approx(-1.5, abs=1e-4)
    assert F.short_slope(z, torch.zeros(1, 52), grid).item() == 0


def test_offset_found_only_at_its_border(grid):
    z = (grid >= 1.95).float()[None] * 0.7  # step up at 1.95 micron
    jumps = F.channel_offsets(z, torch.ones(1, 52), grid)[0].tolist()
    assert jumps == pytest.approx([0, 0.7, 0])


def test_differences():
    z = torch.zeros(1, 52)
    z[0, 10] = 1.0
    m = torch.ones(1, 52)
    d1, d2 = F.differences(z, m)
    assert d1[0, 9:13].tolist() == [0, 1, -1, 0]
    assert d2[0, 9:12].tolist() == [1, -2, 1]
    m[0, 10] = 0
    assert all((d == 0).all() for d in F.differences(z * m, m))


def test_height_feature_follows_temperature():
    """With the same star and planet, features twice as big mean an atmosphere twice as hot."""
    aux = torch.zeros(2, 6)
    h = F.height_features(torch.tensor([0.0, np.log10(2)], dtype=torch.float32), aux)
    assert (h[1, 1] - h[0, 1]).item() == pytest.approx(np.log10(2), abs=1e-5)
    assert h[0, 0] == h[1, 0]


KINDS = [(k,) for k in I.IMAGES] + [("gasf", "mtf"), ("gasf", "gadf", "mtf"), ("gasf", "lineplot")]


@pytest.mark.parametrize("kinds", KINDS)
def test_images(kinds):
    torch.manual_seed(0)
    x = torch.randn(6, 2, 52)
    x[:, 1] = 1
    x[:, 1, 20:30] = 0
    x[:, 0] *= x[:, 1]
    im = I.spectrum_to_image(x, kinds)
    assert im.shape == (6, I.n_channels(kinds), 52, 52)
    assert torch.isfinite(im).all()
    assert im.min() >= -1 and im.max() <= 1
    assert torch.equal(im, I.spectrum_to_image(x, kinds))
    assert (im[:, :, :, 20:30] == 0).all()  # nothing drawn where nothing was seen


def test_gasf_values():
    c = torch.tensor([[1.0, 0.0, -1.0]])
    g = I.gasf(c, torch.ones(1, 3))[0]
    assert torch.allclose(g, torch.tensor([[1.0, 0, -1], [0, -1, 0], [-1, 0, 1]]), atol=1e-6)


def test_upper_half_is_enough_for_paired_images():
    x = torch.randn(2, 2, 52)
    x[:, 1] = 1
    s, d = (I.spectrum_to_image(x, (k,))[:, 0] for k in ("gasf", "gadf"))
    assert torch.allclose(s, s.transpose(1, 2), atol=1e-6)
    assert torch.allclose(d, -d.transpose(1, 2), atol=1e-6)
    assert I.upper_only(("gasf", "mtf")) and not I.upper_only(("gasf", "lineplot"))
