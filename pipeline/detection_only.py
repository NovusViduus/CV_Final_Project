"""
A second TESS score, made without follow up columns.

The TESS table has columns that were filled in after people studied a planet. On known planets
these give the answer away. Here the same ensemble is trained with the same 5 folds, but without:

  FOLLOW_UP  12 columns that count or rank follow up work (matched by is_follow_up)
  REFINED     6 columns that are measured again, or only measured, during follow up

The cards use this version (47 features). MEDIUM lists 18 more columns that may have been improved
by later data. They stay in, and are written down as a known limit. The Kepler table has no follow
up columns, so its scores do not change.

    python -m pipeline.detection_only
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_predict

from detection.exoplanet_ensemble import METRICS_DIR, SKF, TESS_CSV, engineer_tess, load_tess
from detection.model import build_pipeline

OUT = Path("results/pipeline")
SCORES_CSV = OUT / "tess_detection_only_scores.csv"
METRICS_CSV = OUT / "detection_metrics.csv"
IDS = ["TIC ID", "TOI"]
REFINED = [
    "Period (days) err",
    "Period (days)_snr",
    "Epoch (BJD)",
    "Epoch (BJD) err",
    "Stellar Metallicity",
    "Stellar Metallicity err",
]
MEDIUM = [
    "Duration (hours) err",
    "Depth (mmag) err",
    "Depth (ppm) err",
    "Planet Radius (R_Earth) err",
    "TESS Mag err",
    "Stellar Distance (pc) err",
    "Stellar Eff Temp (K) err",
    "Stellar log(g) (cm/s^2) err",
    "Stellar Radius (R_Sun) err",
    "Stellar Mass (M_Sun) err",
    "Planet SNR",
    "log_Planet SNR",
    "depth_over_snr",
    "depth_x_snr",
    "Depth (ppm)_snr",
    "Duration (hours)_snr",
    "Planet Radius (R_Earth)_snr",
    "Planet Num",
]


def is_follow_up(column):
    """True for columns that count or rank follow up work."""
    return "observations" in column.lower() or column == "Master" or column.lower().startswith("sg")


def tess_features(df, drop=()):
    """The usual TESS features without the follow up columns and without those in `drop`."""
    X, y = engineer_tess(df)
    X = X.select_dtypes(include=[np.number])
    return X.drop(columns=[c for c in X.columns if is_follow_up(c) or c in drop]), y


def detection_only_features(df):
    """The 47 features behind the detection only score on the cards."""
    return tess_features(df, REFINED)


def metrics(name, n_features, y, p, on_cards=""):
    return dict(
        catalog="tess",
        version=name,
        features=n_features,
        n=len(y),
        auc_roc=roc_auc_score(y, p),
        avg_precision=average_precision_score(y, p),
        f1=f1_score(y, p >= 0.5),
        on_cards=on_cards,
    )


def held_out_scores(X, y):
    """Scores from the same 5 folds as the original ensemble."""
    return cross_val_predict(build_pipeline(len(X)), X, y, cv=SKF, method="predict_proba")[:, 1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(TESS_CSV)
    df = load_tess(TESS_CSV)
    original = pd.read_csv(METRICS_DIR / "tess_heldout_scores.csv")
    all_numeric = engineer_tess(df)[0].select_dtypes(include=[np.number]).shape[1]
    rows = [metrics("original", all_numeric, original["label"], original["prob_planet"], "yes")]

    for name, drop in (
        ("without follow up counts and flags", ()),
        ("detection only", REFINED),
        ("also without the 18 medium columns", REFINED + MEDIUM),
    ):
        X, y = tess_features(df, drop)
        p = held_out_scores(X, y)
        rows.append(metrics(name, X.shape[1], y, p, "yes" if drop == REFINED else "no"))
        if drop == REFINED:
            labelled = raw.loc[df.index, IDS].assign(prob_detection_only=p, score_type="held out")

    # signals with no final label were never in training, so the final model can score them
    X, y = detection_only_features(df)
    other = raw.loc[raw.index.difference(df.index)]
    Z, _ = engineer_tess(other.assign(label=0))
    model = build_pipeline(len(X)).fit(X, y)
    new = other[IDS].assign(
        prob_detection_only=model.predict_proba(Z[X.columns])[:, 1], score_type="new to the model"
    )
    pd.concat([labelled, new]).to_csv(SCORES_CSV, index=False, float_format="%.4f")
    table = pd.DataFrame(rows)
    table.to_csv(METRICS_CSV, index=False, float_format="%.4f")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
