"""
Stage 1: exoplanet detection ensemble.

Full benchmark from our earlier exoplanet detection project. It runs every model
on the Kepler DR24 TCE table and the TESS TOI table with 5 fold cross validation,
then saves the scores to metrics/ and the plots to figures/.

Run from the repo root:  python -m detection.exoplanet_ensemble
"""

import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
    roc_curve, precision_recall_curve, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    HistGradientBoostingClassifier, StackingClassifier,
    BaggingClassifier, VotingClassifier
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import mutual_info_classif
from sklearn.calibration import CalibratedClassifierCV

np.random.seed(42)

HERE = Path(__file__).resolve().parent
KEPLER_CSV = HERE / "data" / "Kepler_DR24_Threshold_Crossing_Events.csv"
TESS_CSV = HERE / "data" / "tess_objects.csv"
METRICS_DIR = HERE / "metrics"
FIGURES_DIR = HERE / "figures"

N_FOLDS = 5
SKF = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & LABEL ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def load_kepler(path):
    """
    Kepler DR24 TCE, binary: PC (Planet Candidate) = 1
                               AFP + NTP = 0
                               UNK dropped (ambiguous)
    """
    df = pd.read_csv(path, comment="#")

    # Drop 100%-missing and ID cols
    drop_cols = ["tce_rogue_flag", "tce_insol", "tce_insol_err", "kepid"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Label
    label_map = {"PC": 1, "AFP": 0, "NTP": 0}
    df = df[df["av_training_set"].isin(label_map.keys())].copy()
    df["label"] = df["av_training_set"].map(label_map)
    df.drop(columns=["av_training_set"], inplace=True)

    return df


def load_tess(path):
    """
    TESS TOI, binary: KP + CP (Known/Confirmed Planet) = 1
                        FP + FA (False Positive/Alarm)   = 0
                        PC, APC dropped (ambiguous candidates)
    """
    df = pd.read_csv(path)

    # Keep only definitive labels
    keep = {"KP": 1, "CP": 1, "FP": 0, "FA": 0}
    df = df[df["TFOPWG Disposition"].isin(keep.keys())].copy()
    df["label"] = df["TFOPWG Disposition"].map(keep)

    # Drop text/date/ID cols
    drop_cols = [
        "TIC ID", "TOI", "Previous CTOI", "TESS Disposition",
        "TFOPWG Disposition", "Source", "Detection", "Sectors",
        "Comments", "Date TOI Alerted (UTC)", "Date TOI Updated (UTC)",
        "Date Modified"
    ]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_kepler(df):
    """Kepler-specific derived features."""
    X = df.drop(columns=["label"]).copy()

    # Derived ratios (astrophysically motivated)
    X["depth_over_snr"] = X["tce_depth"] / (X["tce_model_snr"] + 1e-8)
    X["prad_over_sradius"] = X["tce_prad"] / (X["tce_sradius"] + 1e-8)
    X["duration_over_period"] = X["tce_duration"] / (X["tce_period"] + 1e-8)
    X["depth_x_snr"] = X["tce_depth"] * X["tce_model_snr"]
    X["impact_x_duration"] = X["tce_impact"] * X["tce_duration"]
    X["period_x_prad"] = X["tce_period"] * X["tce_prad"]
    X["eqt_over_steff"] = X["tce_eqt"] / (X["tce_steff"] + 1e-8)

    # Uncertainty ratios (signal quality indicators)
    X["period_snr"] = X["tce_period"] / (X["tce_period_err"] + 1e-8)
    X["depth_snr"] = X["tce_depth"] / (X["tce_depth_err"] + 1e-8)
    X["duration_snr"] = X["tce_duration"] / (X["tce_duration_err"] + 1e-8)
    X["prad_snr"] = X["tce_prad"] / (X["tce_prad_err"] + 1e-8)

    # Log transforms for heavy-tailed features
    for col in ["tce_period", "tce_depth", "tce_model_snr", "tce_prad"]:
        X[f"log_{col}"] = np.log1p(np.abs(X[col]))

    return X, df["label"]


def engineer_tess(df):
    """TESS-specific derived features."""
    X = df.drop(columns=["label"]).copy()

    # Derived astrophysical ratios
    eps = 1e-8
    if "Depth (ppm)" in X.columns and "Planet SNR" in X.columns:
        X["depth_over_snr"] = X["Depth (ppm)"] / (X["Planet SNR"] + eps)
        X["depth_x_snr"] = X["Depth (ppm)"] * X["Planet SNR"]
    if "Duration (hours)" in X.columns and "Period (days)" in X.columns:
        X["duration_over_period"] = X["Duration (hours)"] / (X["Period (days)"] * 24 + eps)
    if "Planet Radius (R_Earth)" in X.columns and "Stellar Radius (R_Sun)" in X.columns:
        X["prad_over_sradius"] = X["Planet Radius (R_Earth)"] / (X["Stellar Radius (R_Sun)"] * 109.076 + eps)
    if "Planet Equil Temp (K)" in X.columns and "Stellar Eff Temp (K)" in X.columns:
        X["eqt_over_steff"] = X["Planet Equil Temp (K)"] / (X["Stellar Eff Temp (K)"] + eps)

    # Uncertainty ratios
    pairs = [
        ("Period (days)", "Period (days) err"),
        ("Depth (ppm)", "Depth (ppm) err"),
        ("Duration (hours)", "Duration (hours) err"),
        ("Planet Radius (R_Earth)", "Planet Radius (R_Earth) err"),
    ]
    for val, err in pairs:
        if val in X.columns and err in X.columns:
            X[f"{val}_snr"] = X[val] / (X[err].abs() + eps)

    # Observation intensity features
    obs_cols = [c for c in X.columns if "Observations" in c]
    if obs_cols:
        X["total_observations"] = X[obs_cols].sum(axis=1)

    # Log transforms
    for col in ["Period (days)", "Depth (ppm)", "Planet SNR", "Planet Radius (R_Earth)"]:
        if col in X.columns:
            X[f"log_{col}"] = np.log1p(X[col].abs())

    # SG flags as composite
    sg_cols = [c for c in X.columns if c.startswith("SG")]
    if sg_cols:
        X["sg_sum"] = X[sg_cols].sum(axis=1)

    return X, df["label"]


# ─────────────────────────────────────────────────────────────────────────────
# 3. PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def build_preprocessor(X):
    """Impute → RobustScale → QuantileTransform (Gaussian output)."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("robust", RobustScaler()),
        ("quantile", QuantileTransformer(
            n_quantiles=min(1000, len(X)), output_distribution="normal",
            random_state=42
        )),
    ])
    return preprocessor, num_cols


# ─────────────────────────────────────────────────────────────────────────────
# 4. MODEL ZOO
# ─────────────────────────────────────────────────────────────────────────────

def get_models():
    """Return dict of model_name → estimator."""
    models = {}

    # ── Baseline ──
    models["Logistic Regression"] = LogisticRegression(
        C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs",
        random_state=42
    )

    # ── Tree Ensembles ──
    models["Random Forest"] = RandomForestClassifier(
        n_estimators=500, max_depth=20, min_samples_leaf=5,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42
    )

    models["Extra Trees"] = ExtraTreesClassifier(
        n_estimators=500, max_depth=25, min_samples_leaf=3,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42
    )

    # ── Gradient Boosting (sklearn's LightGBM equivalent) ──
    models["HistGBM"] = HistGradientBoostingClassifier(
        max_iter=800, max_depth=6, learning_rate=0.05,
        min_samples_leaf=20, l2_regularization=1.0,
        max_bins=255, early_stopping=True, n_iter_no_change=30,
        validation_fraction=0.15, class_weight="balanced",
        random_state=42
    )

    # ── Deep MLP (multi-layer with batch-norm-like regularization) ──
    models["Deep MLP"] = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64, 32),
        activation="relu", solver="adam",
        alpha=1e-3,  # L2 regularization
        batch_size=64, learning_rate="adaptive",
        learning_rate_init=1e-3, max_iter=500,
        early_stopping=True, n_iter_no_change=20,
        validation_fraction=0.15, random_state=42
    )

    # ── SVM (RBF) with probability calibration ──
    models["SVM-RBF"] = CalibratedClassifierCV(
        SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced",
            random_state=42),
        cv=3, method="sigmoid"
    )

    return models


def build_stacking_ensemble(base_models):
    """Stacking: use top base models as first layer, LR meta-learner."""
    estimators = [(name, model) for name, model in base_models.items()
                  if name not in ["Logistic Regression"]]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        cv=3, stack_method="predict_proba", n_jobs=-1, passthrough=False
    )


# ─────────────────────────────────────────────────────────────────────────────
# 5. EVALUATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_models(X_raw, y, dataset_name):
    """
    Run all models with stratified K-fold CV.
    Returns: results dict, oof predictions for best model.
    """
    print(f"\n{'='*72}")
    print(f"  EXPERIMENT: {dataset_name}")
    print(f"  Samples: {len(y)}  |  Pos: {y.sum()} ({y.mean()*100:.1f}%)  "
          f"|  Neg: {(1-y).sum()} ({(1-y).mean()*100:.1f}%)")
    print(f"{'='*72}")

    # Preprocessing
    preprocessor, num_cols = build_preprocessor(X_raw)
    X_num = X_raw[num_cols].copy()

    # Fit-transform full data for cross_val_predict (each fold does its own fit)
    # But we need to wrap it in the CV loop properly
    models = get_models()

    results = {}
    oof_probas = {}

    for name, model in models.items():
        t0 = time.time()
        print(f"\n  ▶ {name}...", end=" ", flush=True)

        # Full pipeline: preprocess → model
        pipe = Pipeline([
            ("preprocess", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("robust", RobustScaler()),
                ("quantile", QuantileTransformer(
                    n_quantiles=min(1000, len(X_num)),
                    output_distribution="normal", random_state=42
                )),
            ])),
            ("model", model)
        ])

        # OOF predictions via cross_val_predict
        try:
            oof_proba = cross_val_predict(
                pipe, X_num, y, cv=SKF, method="predict_proba", n_jobs=1
            )[:, 1]
            oof_pred = (oof_proba >= 0.5).astype(int)
        except Exception as e:
            print(f"FAILED: {e}")
            continue

        elapsed = time.time() - t0

        auc = roc_auc_score(y, oof_proba)
        ap = average_precision_score(y, oof_proba)
        f1 = f1_score(y, oof_pred)
        prec = precision_score(y, oof_pred)
        rec = recall_score(y, oof_pred)

        results[name] = {
            "AUC-ROC": auc, "Avg Precision": ap,
            "F1": f1, "Precision": prec, "Recall": rec,
            "Time (s)": elapsed
        }
        oof_probas[name] = oof_proba

        print(f"AUC={auc:.4f}  AP={ap:.4f}  F1={f1:.4f}  [{elapsed:.1f}s]")

    # ── Stacking Ensemble ──
    print(f"\n  ▶ Stacking Ensemble...", end=" ", flush=True)
    t0 = time.time()
    base = get_models()
    stacker = build_stacking_ensemble(base)
    pipe_stack = Pipeline([
        ("preprocess", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("robust", RobustScaler()),
            ("quantile", QuantileTransformer(
                n_quantiles=min(1000, len(X_num)),
                output_distribution="normal", random_state=42
            )),
        ])),
        ("model", stacker)
    ])
    try:
        oof_proba_stack = cross_val_predict(
            pipe_stack, X_num, y, cv=SKF, method="predict_proba", n_jobs=1
        )[:, 1]
        oof_pred_stack = (oof_proba_stack >= 0.5).astype(int)
        elapsed = time.time() - t0

        auc = roc_auc_score(y, oof_proba_stack)
        ap = average_precision_score(y, oof_proba_stack)
        f1 = f1_score(y, oof_pred_stack)
        prec = precision_score(y, oof_pred_stack)
        rec = recall_score(y, oof_pred_stack)

        results["Stacking Ensemble"] = {
            "AUC-ROC": auc, "Avg Precision": ap,
            "F1": f1, "Precision": prec, "Recall": rec,
            "Time (s)": elapsed
        }
        oof_probas["Stacking Ensemble"] = oof_proba_stack
        print(f"AUC={auc:.4f}  AP={ap:.4f}  F1={f1:.4f}  [{elapsed:.1f}s]")
    except Exception as e:
        elapsed = time.time() - t0
        print(f"FAILED: {e} [{elapsed:.1f}s]")

    # ── Soft Voting (simpler ensemble) ──
    print(f"\n  ▶ Soft Voting Ensemble...", end=" ", flush=True)
    t0 = time.time()
    # Average OOF probas of top-4 models by AUC
    sorted_models = sorted(results.items(), key=lambda x: x[1]["AUC-ROC"], reverse=True)
    top_names = [n for n, _ in sorted_models[:4] if n in oof_probas]
    if len(top_names) >= 2:
        avg_proba = np.mean([oof_probas[n] for n in top_names], axis=0)
        avg_pred = (avg_proba >= 0.5).astype(int)
        auc = roc_auc_score(y, avg_proba)
        ap = average_precision_score(y, avg_proba)
        f1 = f1_score(y, avg_pred)
        prec = precision_score(y, avg_pred)
        rec = recall_score(y, avg_pred)
        elapsed = time.time() - t0

        results["Soft Voting (Top-4)"] = {
            "AUC-ROC": auc, "Avg Precision": ap,
            "F1": f1, "Precision": prec, "Recall": rec,
            "Time (s)": elapsed
        }
        oof_probas["Soft Voting (Top-4)"] = avg_proba
        print(f"AUC={auc:.4f}  AP={ap:.4f}  F1={f1:.4f}  (avg of: {', '.join(top_names)})")
    else:
        print("skipped (not enough models)")

    return results, oof_probas, y, X_num


# ─────────────────────────────────────────────────────────────────────────────
# 6. FEATURE IMPORTANCE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def compute_feature_importance(X_raw, y, dataset_name):
    """Mutual information between each feature and the label."""
    num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
    X_num = X_raw[num_cols].copy()

    # Impute for MI computation
    imp = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)

    # Mutual Information
    mi = mutual_info_classif(X_imp, y, random_state=42, n_neighbors=5)
    mi_df = pd.DataFrame({"feature": num_cols, "MI": mi}).sort_values("MI", ascending=False)

    return mi_df


# ─────────────────────────────────────────────────────────────────────────────
# 7. VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(results, oof_probas, y, dataset_name, mi_df, save_prefix):
    """Generate comprehensive results plots."""
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(f"Exoplanet Detection: {dataset_name}", fontsize=18, fontweight="bold", y=0.98)
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # ── 1: AUC-ROC Comparison Bar ──
    ax1 = fig.add_subplot(gs[0, 0])
    res_df = pd.DataFrame(results).T.sort_values("AUC-ROC", ascending=True)
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(res_df)))
    bars = ax1.barh(res_df.index, res_df["AUC-ROC"], color=colors, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, res_df["AUC-ROC"]):
        ax1.text(val - 0.005, bar.get_y() + bar.get_height()/2, f"{val:.4f}",
                va="center", ha="right", fontsize=8, fontweight="bold", color="black")
    ax1.set_xlim(res_df["AUC-ROC"].min() - 0.05, 1.0)
    ax1.set_xlabel("AUC ROC (held out folds)")
    ax1.set_title("Model Comparison", fontsize=12, fontweight="bold")
    ax1.axvline(x=0.5, color="red", linestyle="--", alpha=0.5, label="Random")
    ax1.legend(fontsize=8)

    # ── 2: ROC Curves ──
    ax2 = fig.add_subplot(gs[0, 1])
    for name in sorted(results.keys(), key=lambda x: results[x]["AUC-ROC"], reverse=True):
        if name in oof_probas:
            fpr, tpr, _ = roc_curve(y, oof_probas[name])
            ax2.plot(fpr, tpr, label=f"{name} ({results[name]['AUC-ROC']:.4f})", linewidth=1.5)
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax2.set_xlabel("FPR")
    ax2.set_ylabel("TPR")
    ax2.set_title("ROC Curves (held out folds)", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=6, loc="lower right")

    # ── 3: Precision-Recall Curves ──
    ax3 = fig.add_subplot(gs[0, 2])
    for name in sorted(results.keys(), key=lambda x: results[x]["Avg Precision"], reverse=True):
        if name in oof_probas:
            prec, rec, _ = precision_recall_curve(y, oof_probas[name])
            ax3.plot(rec, prec, label=f"{name} ({results[name]['Avg Precision']:.4f})", linewidth=1.5)
    ax3.set_xlabel("Recall")
    ax3.set_ylabel("Precision")
    ax3.set_title("Precision Recall Curves (held out folds)", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=6, loc="upper right")

    # ── 4: Feature Importance (Top 15) ──
    ax4 = fig.add_subplot(gs[1, 0])
    top_mi = mi_df.head(15).sort_values("MI")
    ax4.barh(top_mi["feature"], top_mi["MI"], color="steelblue", edgecolor="black", linewidth=0.3)
    ax4.set_xlabel("Mutual Information")
    ax4.set_title("Top 15 Features (MI)", fontsize=12, fontweight="bold")
    ax4.tick_params(axis="y", labelsize=7)

    # ── 5: Confusion Matrix (best model) ──
    ax5 = fig.add_subplot(gs[1, 1])
    best_name = max(results.keys(), key=lambda x: results[x]["AUC-ROC"])
    best_proba = oof_probas[best_name]
    best_pred = (best_proba >= 0.5).astype(int)
    cm = confusion_matrix(y, best_pred)
    im = ax5.imshow(cm, cmap="Blues", aspect="auto")
    for i in range(2):
        for j in range(2):
            ax5.text(j, i, f"{cm[i,j]}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    ax5.set_xticks([0,1]); ax5.set_yticks([0,1])
    ax5.set_xticklabels(["Not planet", "Planet"])
    ax5.set_yticklabels(["Not planet", "Planet"])
    ax5.set_xlabel("Predicted"); ax5.set_ylabel("Actual")
    ax5.set_title(f"Confusion Matrix: {best_name}", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax5, shrink=0.8)

    # ── 6: Results Table ──
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    table_data = []
    for name in sorted(results.keys(), key=lambda x: results[x]["AUC-ROC"], reverse=True):
        r = results[name]
        table_data.append([
            name[:20], f"{r['AUC-ROC']:.4f}", f"{r['Avg Precision']:.4f}",
            f"{r['F1']:.4f}", f"{r['Precision']:.4f}", f"{r['Recall']:.4f}"
        ])
    table = ax6.table(
        cellText=table_data,
        colLabels=["Model", "AUC-ROC", "Avg Prec", "F1", "Prec", "Recall"],
        cellLoc="center", loc="center",
        colWidths=[0.34, 0.14, 0.14, 0.12, 0.12, 0.12]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.4)
    # Highlight best row
    for j in range(6):
        table[1, j].set_facecolor("#d4edda")
    ax6.set_title("All Results (sorted by AUC-ROC)", fontsize=11, fontweight="bold", pad=20)

    plt.savefig(save_prefix, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\n  ✓ Plot saved → {save_prefix}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. FULL CLASSIFICATION REPORT (best model)
# ─────────────────────────────────────────────────────────────────────────────

def print_best_report(results, oof_probas, y, dataset_name):
    best_name = max(results.keys(), key=lambda x: results[x]["AUC-ROC"])
    best_proba = oof_probas[best_name]
    best_pred = (best_proba >= 0.5).astype(int)

    print(f"\n{'─'*60}")
    print(f"  BEST MODEL: {best_name}")
    print(f"  AUC-ROC = {results[best_name]['AUC-ROC']:.4f}")
    print(f"{'─'*60}")
    print(classification_report(y, best_pred, target_names=["Not planet", "Planet"]))

    # Optimal threshold search
    fpr, tpr, thresholds = roc_curve(y, best_proba)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    opt_thresh = thresholds[best_idx]
    opt_pred = (best_proba >= opt_thresh).astype(int)
    opt_f1 = f1_score(y, opt_pred)
    print(f"  Optimal threshold (Youden's J): {opt_thresh:.4f}")
    print(f"  F1 at optimal threshold: {opt_f1:.4f}")
    print(f"  Recall at optimal threshold: {recall_score(y, opt_pred):.4f}")
    print(f"  Precision at optimal threshold: {precision_score(y, opt_pred):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. SAVE SCORES
# ─────────────────────────────────────────────────────────────────────────────

def save_outputs(results, oof_probas, y, ids, tag):
    """Save the score table, confusion matrix and held out scores."""
    METRICS_DIR.mkdir(exist_ok=True)
    table = pd.DataFrame(results).T.sort_values("AUC-ROC", ascending=False)
    table.drop(columns=["Time (s)"]).to_csv(
        METRICS_DIR / f"{tag}_cv_metrics.csv", index_label="model", float_format="%.4f")

    proba = oof_probas["Stacking Ensemble"]
    cm = confusion_matrix(y, (proba >= 0.5).astype(int))
    pd.DataFrame(cm, index=["actual_non_planet", "actual_planet"],
                 columns=["pred_non_planet", "pred_planet"]
                 ).to_csv(METRICS_DIR / f"{tag}_confusion_matrix.csv")

    out = ids.copy()
    out["label"] = y.values
    out["prob_planet"] = proba.round(4)
    out.to_csv(METRICS_DIR / f"{tag}_heldout_scores.csv", index=False)


def run(tag, title, path, loader, engineer, id_cols):
    df = loader(path)
    X, y = engineer(df)
    ids = pd.read_csv(path, comment="#" if tag == "kepler" else None).loc[df.index, id_cols]
    mi = compute_feature_importance(X, y, title)
    print(f"\n  Feature matrix: {X.shape}")

    results, oof, y, _ = evaluate_models(X, y, title)
    print_best_report(results, oof, y, title)
    save_outputs(results, oof, y, ids, tag)
    FIGURES_DIR.mkdir(exist_ok=True)
    plot_results(results, oof, y, title, mi, FIGURES_DIR / f"{tag}_results.png")


if __name__ == "__main__":
    run("kepler", "Kepler DR24 TCE", KEPLER_CSV, load_kepler, engineer_kepler,
        ["kepid", "tce_plnt_num"])
    run("tess", "TESS TOI", TESS_CSV, load_tess, engineer_tess, ["TIC ID", "TOI"])
