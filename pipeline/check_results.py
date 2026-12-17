"""Reproduce the poster numbers with frozen models and the original test predictions.

Run from the project root with python -m pipeline.check_results. No fitting or model
selection takes place here. Each comparison uses the same inputs on both passes.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

from ext2_composition.data import TARGETS
from ext2_composition.predict import CompositionModel
from oddball_hunter import OddballHunter, build_test_set, evaluate
from spectra_loader import load_abc, load_real
from .extensions import ext3_adapt
from .match import MIN_COVERAGE, PLANETS_CSV
from .run import planet_aux


def simulated_gases():
    """Recompute R² from the saved test predictions without touching the test log."""
    with np.load("results/ext2/test_predictions.npz") as saved:
        scores = {}
        for name in ("mlp", "vit_v2", "cnn_v2"):
            scores[name] = r2_score(saved["y"], saved["mean_" + name], multioutput="raw_values")
    result = pd.DataFrame(scores, index=TARGETS).iloc[1:]
    reference = pd.read_csv("results/ext2/metrics.csv").query("metric == 'r2'")
    ref = reference.pivot(index="target", columns="model", values="value")
    np.testing.assert_allclose(result, ref.loc[result.index, result.columns], atol=1e-4)
    return result


def injected_anomalies():
    """Replay the noise and injection draws used by the saved autoencoder."""
    abc = load_abc("data/shared")
    signal = abc.spectra.std(1) / np.median(abc.noise, axis=1)
    test = abc.subset((abc.split == "test") & (signal >= 3))
    hunter = OddballHunter.load("model")
    x, labels, kinds, *_ = build_test_set(
        test.spectra, test.noise, abc.wl, abc.width, frac=0.5, seed=1, add_noise=True
    )
    scores = hunter.score(x, test.noise)
    metrics = evaluate(scores, labels, kinds, hunter.calib)
    print(f"Injected anomalies in {labels.sum()} of {len(test)} test spectra.")
    return metrics


def temperature_check():
    """Repeat the original 27-planet check before and after the correction.

    Keep the first record on coverage ties, as in analysis.limits. This descriptive
    check includes training hosts. Use sim2real.team for the held-out JWST subset.
    """
    real = load_real("data/shared")
    rows = real.meta[["pl_name", "spec_id"]].reset_index(drop=True)
    rows["coverage"] = real.coverage
    rows = rows[rows.coverage >= MIN_COVERAGE].sort_values(
        "coverage", ascending=False, kind="stable"
    ).drop_duplicates("pl_name")
    facts = pd.read_csv(PLANETS_CSV).set_index("pl_name").reindex(rows.pl_name)
    rows["catalog_K"] = facts.pl_eqt.to_numpy()
    rows = rows.dropna(subset=["catalog_K"])
    aux = planet_aux(facts.loc[rows.pl_name])
    index = rows.index.to_numpy()
    x, err, mask = real.depth[index], real.err[index], real.mask[index]
    model = CompositionModel.load("ext2_composition/runs/best")
    for name, depth in (("before", x), ("after", ext3_adapt(x, err, mask))):
        pred = model.predict(depth, err, mask, aux)
        rows[f"{name}_K"] = pred["mean"]["planet_temp"].to_numpy()
        rows[f"{name}_sigma_K"] = pred["sigma"]["planet_temp"].to_numpy()
        error = abs(rows[f"{name}_K"] - rows.catalog_K)
        inside = (error <= rows[f"{name}_sigma_K"]).sum()
        print(f"{name}: median absolute error {error.median():.1f} K, {inside}/{len(rows)} within 1 sigma")
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = Path("results/checks")
    out.mkdir(parents=True, exist_ok=True)
    gases = simulated_gases()
    print(gases.round(4))
    gases.to_csv(out / "gas_r2.csv")
    temperatures = temperature_check()
    temperatures.to_csv(out / "temperatures.csv", index=False)
    metrics = injected_anomalies()
    print(metrics[["method", "auc_all", "recall_1pct_all", "false_alarm_rate_test"]])
    metrics.to_csv(out / "injections.csv", index=False)
