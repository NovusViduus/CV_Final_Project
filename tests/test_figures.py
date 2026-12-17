"""Every figure must build from saved results, with wavelength running from short to long."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from conftest import ROOT

import make_figures as M

WITH_WAVELENGTH = {"example": 2, "images": 6, "importance": 1, "bins": 1, "cards": 4}


def reversed_wavelength_axes(fig):
    """Wavelength axes whose limits or tick labels go from long to short."""
    bad, seen = [], 0
    fig.canvas.draw()
    for ax in fig.axes:
        for axis, label, lim in (
            (ax.xaxis, ax.get_xlabel(), ax.get_xlim()),
            (ax.yaxis, ax.get_ylabel(), ax.get_ylim()),
        ):
            if "wavelength" not in label.lower():
                continue
            seen += 1
            ticks = [(t, s.get_text()) for t, s in zip(axis.get_ticklocs(), axis.get_ticklabels())]
            named = sorted((t, float(s)) for t, s in ticks if s.replace(".", "", 1).isdigit())
            values = [v for _, v in named]
            if lim[0] >= lim[1] or len(values) < 2 or (np.diff(values) <= 0).any():
                bad.append((ax.get_title(), label, values))
    return bad, seen


@pytest.mark.parametrize("name", list(M.FIGURES))
def test_figure_builds_and_wavelength_runs_short_to_long(name, monkeypatch):
    monkeypatch.chdir(ROOT)
    found = []

    def check(fig, _):
        found.append(reversed_wavelength_axes(fig))
        plt.close(fig)

    monkeypatch.setattr(M, "save", check)
    M._style()
    try:
        M.FIGURES[name]()
    except FileNotFoundError as e:
        pytest.skip(f"results not made yet: {e.filename}")
    assert found, "the figure was never saved"
    assert not [b for bad, _ in found for b in bad]
    assert sum(n for _, n in found) >= WITH_WAVELENGTH.get(name, 0)


def test_the_axis_check_catches_a_reversed_axis():
    fig, (a, b, c) = plt.subplots(1, 3)
    for ax in (a, b, c):
        ax.plot([1, 2, 3], [1, 2, 3])
        ax.set_xlabel("Wavelength (µm)")
    b.set_xlim(3, 1)  # limits reversed
    c.set_xticks([0, 1, 2], ["7.3", "3.0", "0.6"])  # labels reversed, as in raw bin order
    bad, seen = reversed_wavelength_axes(fig)
    plt.close(fig)
    assert seen == 3 and len(bad) == 2


def test_image_data_is_flipped_with_its_labels(wl):
    """A bright patch at the longest wavelength must be drawn at the right and top."""
    im = np.zeros((52, 52))
    im[0, 0] = 1  # bin 0 is the longest wavelength
    fig, ax = plt.subplots()
    M.show_image(fig, ax, im, wl, "x")
    drawn = ax.images[0]
    assert drawn.get_array()[51, 51] == 1 and drawn.origin == "lower"
    plt.close(fig)
