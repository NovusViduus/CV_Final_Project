"""
Pick the best model on the val split, then score every model on the test split.

    python -m ext2_composition.evaluate

The test planets get one fixed noise draw, so the numbers are the same on every run.
Nothing is chosen with the test split.
"""

import argparse
import json
import shutil
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from spectra_loader import feature_snr, load_abc, load_real

from .data import TARGETS
from .predict import CompositionModel
from .train import RUNS

OUT = Path("results/ext2")
TEST_NOISE_SEED = 2024
MAIN_MODELS = ("mlp", "cnn", "vit", "cnn_v2", "vit_v2")  # ablation runs are not candidates
SNR_EDGES = (0, 1, 2, 3, 5, 10, np.inf)


def scores(y, mean, sigma):
    err = y - mean
    return {
        "rmse": np.sqrt((err**2).mean()),
        "r2": 1 - (err**2).sum() / ((y - y.mean()) ** 2).sum(),
        "coverage68": (np.abs(err) <= sigma).mean(),
        "coverage95": (np.abs(err) <= 1.96 * sigma).mean(),
    }


def rows(model, y, mean, sigma, **extra):
    return [
        dict(model=model, target=t, metric=k, value=v, **extra)
        for i, t in enumerate(TARGETS)
        for k, v in scores(y[:, i], mean[:, i], sigma[:, i]).items()
    ]


def evaluate_split(name, model, data, depth, mask=None, use_aux=True):
    """Score a CompositionModel on one split, given the noisy depths."""
    p = model.predict(depth, data.noise, mask=mask, aux=data.aux if use_aux else None)
    y = data.targets[TARGETS].to_numpy(float)
    return pd.DataFrame(rows(name, y, p["mean"].to_numpy(), p["sigma"].to_numpy()))


def noisy_test(data="data/shared"):
    """The test split with its one fixed noise draw."""
    test = load_abc(data).subset("test")
    return test, test.spectra + np.random.default_rng(TEST_NOISE_SEED).normal(0.0, test.noise)


def predict_real(best):
    """Composition of every real spectrum that fills at least half of the bins."""
    from pipeline.run import PLANETS_CSV, planet_aux

    real = load_real("data/shared")
    real = real.subset(real.coverage >= 0.5)
    facts = real.meta[["pl_name"]].merge(pd.read_csv(PLANETS_CSV), on="pl_name", how="left")
    p = best.predict(real.depth, real.err, real.mask, planet_aux(facts))
    out = pd.DataFrame(
        dict(
            planet=real.meta.pl_name.to_numpy(),
            file=real.meta.spec_id.to_numpy(),
            instrument=real.meta.instrument.to_numpy(),
            coverage=real.coverage,
        )
    )
    for t in TARGETS:
        out[f"{t}_mean"], out[f"{t}_sigma"] = p["mean"][t].to_numpy(), p["sigma"][t].to_numpy()
    out["note"] = "before domain adaptation"
    out.to_csv(OUT / "real_predictions.csv", index=False, float_format="%.4f")
    print(f"\n{len(out)} real spectra of {out.planet.nunique()} planets scored")


def choose_best():
    """Copy the run with the lowest val loss to runs/best. The test split plays no part."""
    runs = {
        p.parent.name: json.loads(p.read_text())
        for p in sorted(RUNS.glob("*/config.json"))
        if p.parent.name != "best"
    }
    val = pd.Series({k: c["val_nll"] for k, c in runs.items()}).sort_values()
    print("Val loss (lower is better):\n", val.round(4).to_string())
    best = val[[m for m in MAIN_MODELS if m in val]].idxmin()
    shutil.rmtree(RUNS / "best", ignore_errors=True)
    shutil.copytree(RUNS / best, RUNS / "best")
    print("Best model on val:", best)
    return best, list(runs)


def main():
    ap = argparse.ArgumentParser(description="Score the models")
    ap.add_argument(
        "--choose-only", action="store_true", help="pick the best on val, skip the test"
    )
    args = ap.parse_args()
    best, runs = choose_best()
    if args.choose_only:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    test, depth = noisy_test()
    train_y = load_abc("data/shared").subset("train").targets[TARGETS].to_numpy(float)
    y = test.targets[TARGETS].to_numpy(float)
    snr = feature_snr(depth, test.noise)  # fine here, because depth has noise in it
    real = load_real("data/shared")
    patterns = real.mask[real.coverage >= 0.5]
    mask = patterns[np.random.default_rng(TEST_NOISE_SEED).integers(len(patterns), size=len(y))]

    # a baseline that ignores the spectrum, then every trained model
    preds = {
        "train_mean": (np.tile(train_y.mean(0), (len(y), 1)), np.tile(train_y.std(0), (len(y), 1)))
    }
    partial = []
    for name in runs:
        model = CompositionModel.load(RUNS / name)
        p = model.predict(depth, test.noise, aux=test.aux)
        preds[name] = (p["mean"].to_numpy(), p["sigma"].to_numpy())
        # the same planets seen only where real telescopes saw theirs, and with no facts
        partial.append(evaluate_split(name, model, test, depth, mask, use_aux=False))
        if name == best:
            predict_real(model)
    table = pd.DataFrame([r for k, p in preds.items() for r in rows(k, y, *p)])
    table.to_csv(OUT / "metrics.csv", index=False, float_format="%.5f")
    partial = pd.concat(partial)
    partial.to_csv(OUT / "metrics_partial.csv", index=False, float_format="%.5f")

    by_snr = []
    for lo, hi in pairwise(SNR_EDGES):
        k = (snr >= lo) & (snr < hi)
        for name, (m, s) in preds.items():
            by_snr += rows(name, y[k], m[k], s[k], snr_low=lo, snr_high=hi, n=int(k.sum()))
    pd.DataFrame(by_snr).to_csv(OUT / "metrics_by_snr.csv", index=False, float_format="%.5f")
    np.savez_compressed(
        OUT / "test_predictions.npz",
        targets=np.array(TARGETS),
        y=y,
        feature_snr=snr,
        planet_id=np.asarray(test.planet_id, dtype=str),
        best=np.array(best),
        **{f"mean_{k}": m.astype(np.float32) for k, (m, _) in preds.items()},
        **{f"sigma_{k}": s.astype(np.float32) for k, (_, s) in preds.items()},
    )

    for metric in ("rmse", "r2", "coverage68", "coverage95"):
        print(f"\n{metric} on test\n", wide(table, metric))
    print("\nr2 on test with the gaps of real telescopes and no facts\n", wide(partial, "r2"))


def wide(table, metric):
    t = table[table.metric == metric].pivot(index="model", columns="target", values="value")
    return t[TARGETS].round(3).to_string()


if __name__ == "__main__":
    main()
