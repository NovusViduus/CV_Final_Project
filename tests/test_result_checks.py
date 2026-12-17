"""Keep the poster comparison tied to the original inputs and held-out predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.check_results import injected_anomalies, simulated_gases, temperature_check
from sim2real.team import compare


@pytest.mark.slow
def test_transfer_uses_original_temperature_records():
    got = temperature_check().set_index("pl_name")
    original = pd.read_csv("results/ext2/analysis/real_temperature.csv").set_index("planet")
    assert got.index.is_unique and set(got.index) == set(original.index)
    np.testing.assert_allclose(got.before_K, original.loc[got.index, "planet_temp_mean"], atol=0.02)
    np.testing.assert_allclose(got.catalog_K, original.loc[got.index, "known"], atol=0.01)
    assert np.isfinite(got.after_K).all() and (got.after_sigma_K > 0).all()
    assert (abs(got.after_K - got.before_K) > 1).any()


@pytest.mark.slow
def test_replay_preserves_test_log_and_threshold():
    path = Path("results/ext2/test_run.json")
    initial = path.read_bytes()
    r2 = simulated_gases()
    assert len(r2) == 5 and r2.loc["log_CO", "cnn_v2"] == pytest.approx(.63542, abs=1e-4)
    assert path.read_bytes() == initial
    result = injected_anomalies().set_index("method").loc["combined"]
    assert result.auc_all == pytest.approx(.968, abs=.002)
    assert result.recall_1pct_all == pytest.approx(.342, abs=.002)
    assert result.false_alarm_rate_test == pytest.approx(.0083, abs=.0005)


@pytest.mark.slow
def test_held_out_jwst_comparison_uses_the_winning_checkpoint():
    from ext2_composition.predict import file_id
    result = compare()
    assert result.spec_id.is_unique and len(result) == 17 and result.pl_name.nunique() == 7
    assert (result.bins >= 26).all()
    assert (result.model_id == file_id(Path("ext2_composition/runs/best"))).all()
    assert (result.mean_abs_change_ppm > 0).all()
