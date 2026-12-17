"""The pipeline end to end, the adapters for Extensions 1 and 3, and the matching."""

import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
from conftest import BEST, ROOT, WL, tiny_model

from detection.exoplanet_ensemble import TESS_CSV, engineer_tess, load_tess
from ext2_composition.data import TARGETS
from ext2_composition.predict import file_id
from pipeline.detection_only import MEDIUM, REFINED, detection_only_features, tess_features
from pipeline.extensions import NotAvailable, ext1_spectrum, ext3_adapt, rebin_ext1
from pipeline.match import nearest_period
from pipeline.run import CASES, Pipeline, planet_aux, run, show

needs_data = pytest.mark.skipif(
    not (ROOT / "data/shared/nasa_transmission_binned.npz").exists(), reason="shared data missing"
)
ARIEL_WL = np.concatenate([[0.7], np.linspace(1.95, 3.90, 282)])  # 283 wavelengths
ARIEL_WIDTH = np.concatenate([[0.2], np.full(282, 1.95 / 281)])
WIDTH = np.where(WL > 3.9, WL * 0.066, np.where(WL > 1.95, WL * 0.02, WL * 0.1))

# widths of the 52 shared bins, rounded
WIDTH_REAL = np.array(
    [
        0.477,
        0.447,
        0.419,
        0.392,
        0.367,
        0.344,
        0.322,
        0.302,
        0.283,
        0.265,
        0.074,
        0.073,
        0.071,
        0.07,
        0.068,
        0.067,
        0.066,
        0.064,
        0.063,
        0.062,
        0.061,
        0.06,
        0.058,
        0.057,
        0.056,
        0.055,
        0.054,
        0.053,
        0.052,
        0.051,
        0.05,
        0.049,
        0.048,
        0.047,
        0.046,
        0.045,
        0.044,
        0.043,
        0.042,
        0.042,
        0.041,
        0.04,
        0.039,
        0.184,
        0.167,
        0.151,
        0.137,
        0.125,
        0.113,
        0.308,
        0.204,
        0.101,
    ]
)


# Extension 1 ---------------------------------------------------------------------------------
def test_ext1_flat_spectrum_stays_flat():
    d, e, m = rebin_ext1(ARIEL_WL, ARIEL_WIDTH, np.full(283, 0.01), np.full(283, 1e-4), WL, WIDTH)
    assert d.shape == e.shape == m.shape == (52,)
    assert 30 <= m.sum() < 52  # only the part Ariel frames cover
    assert np.allclose(d[m], 0.01) and np.isnan(d[~m]).all()
    assert (e[m] <= 1e-4 * 1.001).all()  # averaging makes errors smaller


def test_ext1_keeps_a_band_in_place_in_any_order():
    depth = 0.01 + 1e-3 * np.exp(-0.5 * ((ARIEL_WL - 2.7) / 0.1) ** 2)
    a = rebin_ext1(ARIEL_WL, ARIEL_WIDTH, depth, np.full(283, 1e-4), WL, WIDTH)[0]
    b = rebin_ext1(ARIEL_WL[::-1], ARIEL_WIDTH[::-1], depth[::-1], np.full(283, 1e-4), WL, WIDTH)[0]
    assert abs(WL[np.nanargmax(a)] - 2.7) < 0.06
    assert np.allclose(a, b, equal_nan=True)


def test_ext1_file_and_errors(tmp_path):
    with pytest.raises(NotAvailable, match="not available yet"):
        ext1_spectrum("WASP-39 b", WL, WIDTH, tmp_path)
    good = dict(wl=ARIEL_WL, width=ARIEL_WIDTH, depth=np.full(283, 0.02), err=np.full(283, 1e-4))
    np.savez(tmp_path / "WASP-39_b.npz", **good)
    d, _, m = ext1_spectrum("WASP-39 b", WL, WIDTH, tmp_path)
    assert np.allclose(d[m], 0.02)
    with pytest.raises(ValueError, match="same length"):
        rebin_ext1(ARIEL_WL, ARIEL_WIDTH, np.ones(5), np.ones(283), WL, WIDTH)
    with pytest.raises(ValueError, match="above zero"):
        rebin_ext1(ARIEL_WL, ARIEL_WIDTH * 0, np.ones(283), np.ones(283), WL, WIDTH)
    np.savez(tmp_path / "K2-18_b.npz", **{k: v for k, v in good.items() if k != "width"})
    with pytest.raises(ValueError, match="has no width"):
        ext1_spectrum("K2-18 b", WL, WIDTH, tmp_path)


def test_ext1_single_short_point_lands_in_one_bin():
    """The 0.7 micron point covers 0.6 to 0.8 micron, so it must fill the 0.70 bin only."""
    d, _, m = rebin_ext1([0.7], [0.2], [0.02], [1e-4], WL, WIDTH_REAL)
    assert WL[m].tolist() == [0.70] and d[m] == pytest.approx(0.02)
    full = rebin_ext1(
        ARIEL_WL, ARIEL_WIDTH, np.full(283, 0.01), np.full(283, 1e-4), WL, WIDTH_REAL
    )[2]
    assert WL[full & (WL < 1.9)].tolist() == [0.70]
    assert not full[(WL > 4.0)].any()  # no bin for CO2 or carbon monoxide


# Extension 3 ---------------------------------------------------------------------------------
def test_ext3_missing_then_present_then_wrong(monkeypatch):
    x = np.ones((2, 52))
    with pytest.raises(NotAvailable, match="not available yet"):
        ext3_adapt(x, x, x > 0, module="missing_extension_for_test")
    fake = types.ModuleType("ext3_domain")
    monkeypatch.setitem(sys.modules, "ext3_domain", fake)
    fake.adapt = lambda depth, err, mask: depth * 2
    assert (ext3_adapt(x, x, x > 0) == 2).all()
    fake.adapt = lambda depth, err, mask: depth[:, :10]
    with pytest.raises(ValueError, match="expected"):
        ext3_adapt(x, x, x > 0)


# matching ------------------------------------------------------------------------------------
def test_nearest_period():
    rows = pd.DataFrame({"p": [3.0, 10.0, 10.05]})
    assert nearest_period(rows, "p", 10.04)["p"] == 10.05
    assert nearest_period(rows, "p", 5.0) is None
    assert nearest_period(rows[:0], "p", 5.0) is None
    assert nearest_period(rows, "p", np.nan) is None


def test_aux_units_for_earth_and_sun():
    a = planet_aux(
        pd.DataFrame(
            dict(pl_rade=[1.0], pl_bmasse=[1.0], st_rad=[1.0], st_mass=[1.0], st_teff=[5772.0])
        )
    ).iloc[0]
    assert a["planet_surface_gravity"] == pytest.approx(9.82, abs=0.02)
    assert a["star_radius_m"] == pytest.approx(6.957e8)


# end to end ----------------------------------------------------------------------------------
@pytest.fixture
def pipe(scaler):
    return Pipeline(composition=tiny_model(scaler))


@needs_data
def test_pipeline_end_to_end(pipe, tmp_path):
    names = ["WASP-39 b", "K2-18 b", "Not A Planet b"]
    cards = run(names, pipe, tmp_path)
    assert [c["planet"] for c in cards] == names
    for c in cards:
        assert {
            "detection",
            "spectrum",
            "extension_1",
            "composition",
            "oddness",
            "extension_3",
        } <= set(c)
        assert c["planet"] in show(c)
    for c in cards[:2]:
        assert c["composition"]["status"] == c["oddness"]["status"] == "ok"
        assert set(c["composition"]["values"]) == set(TARGETS)
        assert all(v["sigma"] > 0 for v in c["composition"]["values"].values())
        assert "not available yet" in c["extension_1"]["status"]
        adapted = c["extension_3"]
        assert adapted["status"] == "ok"
        assert set(adapted["values"]) == set(TARGETS)
        for v in adapted["values"].values():
            assert np.isfinite(v["mean"]) and np.isfinite(v["sigma"]) and v["sigma"] > 0
    assert cards[2]["spectrum"]["status"] != "ok" and cards[2]["composition"]["status"] != "ok"
    d = cards[0]["detection"]
    assert 0 <= d["probability_detection_only"] <= 1 and 0 <= d["probability"] <= 1
    assert "original score" in show(cards[0]) and "detection only" in show(cards[0])
    files = {p.name for p in (tmp_path / "cards").iterdir()}
    assert {"WASP-39_b.json", "WASP-39_b.txt", "K2-18_b.json"} <= files
    assert json.loads((tmp_path / "cards" / "WASP-39_b.json").read_text()) == cards[0]


def test_untrained_model_cannot_write_final_cards(pipe):
    assert pipe.composition.model_id is None
    with pytest.raises(ValueError, match="never trained"):
        run(["WASP-39 b"], pipe)


def test_final_cards_come_from_the_best_model():
    """Fails if a saved card was made with a stand in or with an older model."""
    cards = [json.loads(p.read_text()) for p in (ROOT / "results/pipeline/cards").glob("*.json")]
    if not (BEST / "model.pt").exists() or not cards:
        pytest.skip("no final model or no final cards yet")
    assert {c["planet"] for c in cards} >= set(CASES)
    for c in cards:
        assert c["composition_model"] == file_id(BEST), f"rerun pipeline.run for {c['planet']}"


def test_follow_up_columns_are_all_removed():
    df = load_tess(TESS_CSV)
    X, y = detection_only_features(df)
    full = engineer_tess(df)[0].select_dtypes(include=[np.number])
    gone = set(full.columns) - set(X.columns)
    assert gone == {
        "Imaging Observations",
        "Spectroscopy Observations",
        "Time Series Observations",
        "Master",
        "SG1A",
        "SG1B",
        "SG2",
        "SG3",
        "SG4",
        "SG5",
        "total_observations",
        "sg_sum",
        *REFINED,
    }
    assert X.shape == (2636, 47) and len(y) == 2636
    assert len(MEDIUM) == 18 and set(MEDIUM) <= set(X.columns)  # kept, a known limit
    assert tess_features(df, REFINED + MEDIUM)[0].shape[1] == 29


@pytest.mark.slow
def test_detection_scores_a_planet_and_a_false_positive():
    """Slow because the first run trains the ensemble."""
    from detection.exoplanet_ensemble import KEPLER_CSV
    from detection.model import DetectionModel

    table = pd.read_csv(KEPLER_CSV, comment="#")
    planet = table[table["kepid"] == 10593626]  # Kepler 22 b
    false_positive = table[table["av_training_set"] == "AFP"].iloc[:1]
    model = DetectionModel.load("kepler")
    assert model.score(planet)[0] > 0.5 > model.score(false_positive)[0]


@pytest.mark.slow
@needs_data
def test_match_table_is_sensible():
    from pipeline.match import PLANETS_CSV, match

    pipe_real = Pipeline.__init__.__globals__["load_real"](ROOT / "data/shared")
    out = match(pipe_real, pd.read_csv(PLANETS_CSV))
    assert out["pl_name"].is_unique
    scored = out["prob_planet"].dropna()
    assert len(scored) > 10 and scored.between(0, 1).all()
    assert (out.loc[scored.index, "catalog"].isin(["kepler", "tess"])).all()


def test_temperature_note():
    from pipeline.run import temperature_note

    assert temperature_note(50) == temperature_note(6000) == "outside training range"
    assert "fewer than 5 percent" in temperature_note(284)  # K2-18 b
    assert temperature_note(1209) == "inside training range"
    assert temperature_note(None) == "no known temperature"


def test_training_range_matches_the_data():
    from pipeline.run import TEMP_LOW, TEMP_RANGE
    from spectra_loader import load_abc

    t = load_abc(ROOT / "data" / "shared").subset("train").targets["planet_temp"]
    assert TEMP_RANGE[0] <= t.min() + 1 and TEMP_RANGE[1] >= t.max() - 1
    assert abs(np.percentile(t, 5) - TEMP_LOW) < 2


@needs_data
def test_case_study_shows_both_passes_and_keeps_archive_score(tmp_path):
    """Compare the real card to a second direct prediction with the shipped weights."""
    pipe = Pipeline()
    card, = run(["WASP-39 b"], pipe, tmp_path)
    i, _ = pipe.best_spectrum(card["planet"])
    depth, err, mask = (x[i:i+1] for x in (pipe.real.depth, pipe.real.err, pipe.real.mask))
    adjusted = ext3_adapt(depth, err, mask)
    before = pipe.compose(card["planet"], depth, err, mask)
    after = pipe.compose(card["planet"], adjusted, err, mask)
    assert before != after
    assert card["composition"]["values"] == before
    assert card["extension_3"]["values"] == after
    assert card["oddness"]["score"] == round(float(pipe.hunter.score(depth, err, mask)["combined"][0]), 2)
    text = (tmp_path / "cards" / "WASP-39_b.txt").read_text()
    for values in (before, after):
        for estimate in values.values():
            assert f"{estimate['mean']:.2f} +/- {estimate['sigma']:.2f}" in text
    assert "after domain adaptation" in text


@needs_data
def test_numbered_ariel_planet_runs_without_a_nasa_match(tmp_path, monkeypatch):
    from ext1_ariel.ext1 import export

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "results/ext1/spectra"
    tables = {"wl": ARIEL_WL, "width": ARIEL_WIDTH}
    d = .02 + .0004 * np.sin(8 * ARIEL_WL)
    export(folder, 123456, tables, d, np.full_like(d, .0001))
    pipe = Pipeline()
    card, = run(["123456"], pipe, tmp_path)
    assert card["extension_1"]["bins"] == 34
    assert card["spectrum"]["status"] == "ok"
    assert card["spectrum"]["file"] == "123456.npz"
    depth, err, mask = ext1_spectrum("123456", pipe.real.wl, pipe.real.width)
    args = [a[None, :] for a in (depth, err, mask)]
    expected = pipe.compose("123456", *args)
    for gas in ("log_CO", "log_CO2"):
        expected.pop(gas)
    assert card["composition"]["values"] == expected
    assert card["oddness"]["score"] == round(float(pipe.hunter.score(*args)["combined"][0]), 2)
    assert "Ariel" in card["extension_3"]["status"] and "values" not in card["extension_3"]
    assert "Ariel" in show(card) and "carbon monoxide" not in show(card)

    # The mask cannot borrow wavelengths from an unrelated archive spectrum.
    export(folder, 123457, {"wl": ARIEL_WL[:3], "width": ARIEL_WIDTH[:3]}, d[:3], np.full(3, .001))
    sparse = pipe.card("123457")
    assert sparse["composition"]["status"] != "ok" and sparse["oddness"]["status"] != "ok"
