"""Rerun the analysis scripts with the shipped model. They must give the saved tables again."""

import json
import shutil

import pandas as pd
import pytest
from conftest import BEST, ROOT

from ext2_composition import evaluate
from ext2_composition.analysis import ablation, ariel_mask, detectability, know_data, limits

SAVED = ROOT / "results" / "ext2" / "analysis"
pytestmark = pytest.mark.slow


@pytest.fixture
def workplace(tmp_path, monkeypatch):
    """The scripts write to an empty folder, and see only the shipped model."""
    if not BEST.exists() or not SAVED.exists():
        pytest.skip("no trained model or results")
    monkeypatch.chdir(ROOT)
    runs, out = tmp_path / "runs", tmp_path / "out"
    name = json.loads((BEST / "config.json").read_text())["name"]
    for folder in (name, "best"):
        shutil.copytree(BEST, runs / folder)
    for module in (ablation, ariel_mask, detectability, limits, evaluate):
        monkeypatch.setattr(module, "RUNS", runs)
    for module in (ablation, ariel_mask, detectability, limits, know_data):
        monkeypatch.setattr(module, "OUT", out)
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(evaluate, "VAL_LOSSES", tmp_path / "analysis" / "val_losses.csv")
    monkeypatch.setattr("sys.argv", ["script"])
    return tmp_path, out, name


def same(new, name, rtol=0.02, atol=0.02):
    pd.testing.assert_frame_equal(
        pd.read_csv(new / name), pd.read_csv(SAVED / name), rtol=rtol, atol=atol
    )


def test_data_tables_come_out_the_same(workplace):
    know_data.main()
    tables = sorted(p.name for p in workplace[1].glob("*.csv"))
    assert len(tables) >= 5
    for name in tables:
        same(workplace[1], name)


def test_limits_come_out_the_same(workplace):
    limits.main()
    for name in ("hidden_gases.csv", "real_temperature.csv"):
        same(workplace[1], name)


def test_detection_levels_come_out_the_same(workplace):
    detectability.main()
    same(workplace[1], "detection_levels.csv")


def test_extension_1_table_comes_out_the_same(workplace):
    ariel_mask.main()
    same(workplace[1], f"ariel_mask_{workplace[2]}.csv")


def test_ablation_row_comes_out_the_same(workplace):
    ablation.main()
    new = pd.read_csv(workplace[1] / "ablation.csv").set_index("run")
    old = pd.read_csv(SAVED / "ablation.csv").set_index("run")
    assert list(new.index) == [workplace[2]]
    pd.testing.assert_frame_equal(new, old.loc[new.index], rtol=0.02, atol=0.02)


def test_choosing_the_best_never_scores_the_test_set(workplace, monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate", "--choose-only"])
    monkeypatch.setattr(evaluate, "noisy_test", lambda *a: pytest.fail("the test set was used"))
    evaluate.main()
    files = {p.name for p in workplace[0].rglob("*.*") if "runs" not in p.parts}
    assert files == {"val_losses.csv"}


def test_real_predictions_come_out_the_same(workplace):
    from ext2_composition.predict import CompositionModel

    evaluate.predict_real(CompositionModel.load(BEST))
    new = pd.read_csv(workplace[0] / "real_predictions.csv")
    old = pd.read_csv(ROOT / "results" / "ext2" / "real_predictions.csv")
    pd.testing.assert_frame_equal(new, old, rtol=0.02, atol=0.02)
