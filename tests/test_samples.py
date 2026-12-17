"""The presentation samples must use held out scores and fixed rules."""

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

import presentation.make_samples as P


@pytest.fixture(scope="module")
def signals():
    with pytest.MonkeyPatch.context() as m:
        m.chdir(ROOT)
        return P.labelled_signals()


def test_only_held_out_scores(signals):
    """Every labelled signal was in training for the final model, so its score must be held out."""
    s = pd.read_csv(ROOT / P.SCORES_CSV).merge(signals[["TIC ID", "TOI"]], on=["TIC ID", "TOI"])
    assert len(s) == len(signals) == 2636
    assert (s.score_type == "held out").all()


def test_picks_are_three_planets_and_three_false_positives(signals):
    p = P.pick_signals(signals)
    assert list(p.label) == [1, 1, 1, 0, 0, 0]
    assert p.TOI.is_unique and p[list(P.FEATURES)].notna().all().all()
    assert (p["TFOPWG Disposition"].iloc[:3].isin(["CP", "KP"])).all()
    assert p["TFOPWG Disposition"].iloc[5] == "FA"
    pd.testing.assert_frame_equal(p, P.pick_signals(signals.sample(frac=1, random_state=0)))


def test_typical_planet_has_the_middle_error():
    y = np.zeros((5, 6))
    mean = y + np.array([5.0, 1, 3, 2, 4])[:, None]
    assert P.typical_planet({"y": y, "best": "m", "mean_m": mean}) == 2
