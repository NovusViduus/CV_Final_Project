"""
Train, save, load and use the stacking ensemble.

    from detection.model import DetectionModel
    m = DetectionModel.load("kepler")      # trains once if there is no saved model
    m.score(rows)                          # planet probability for each row

`rows` is a dict or a DataFrame with the raw catalog columns.
Retrain from the repo root with:  python -m detection.model
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler

from .exoplanet_ensemble import (
    KEPLER_CSV, TESS_CSV, build_stacking_ensemble, compute_feature_importance,
    engineer_kepler, engineer_tess, get_models, load_kepler, load_tess,
)

MODEL_DIR = Path(__file__).resolve().parent / "saved_model"
CATALOGS = {
    "kepler": (KEPLER_CSV, load_kepler, engineer_kepler),
    "tess": (TESS_CSV, load_tess, engineer_tess),
}


def build_pipeline(n_samples):
    """Fill gaps, scale, then run the stacking ensemble."""
    return Pipeline([
        ("preprocess", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("robust", RobustScaler()),
            ("quantile", QuantileTransformer(
                n_quantiles=min(1000, n_samples),
                output_distribution="normal", random_state=42)),
        ])),
        ("model", build_stacking_ensemble(get_models())),
    ])


class DetectionModel:
    def __init__(self, catalog, pipeline, features, raw_columns, importance):
        self.catalog = catalog
        self.pipeline = pipeline
        self.features = features          # columns the ensemble sees
        self.raw_columns = raw_columns    # columns the user gives
        self.importance = importance      # top 15 features by mutual information

    @classmethod
    def train(cls, catalog="kepler"):
        path, loader, engineer = CATALOGS[catalog]
        df = loader(path)
        X, y = engineer(df)
        X = X.select_dtypes(include=[np.number])
        mi = compute_feature_importance(X, y, catalog).head(15)
        pipeline = build_pipeline(len(X)).fit(X, y)
        raw = [c for c in df.columns if c in X.columns]
        return cls(catalog, pipeline, list(X.columns), raw, mi.round(4).to_dict("records"))

    def save(self):
        MODEL_DIR.mkdir(exist_ok=True)
        path = MODEL_DIR / f"{self.catalog}.joblib"
        joblib.dump({"sklearn": sklearn.__version__, **self.__dict__}, path, compress=3)
        return path

    @classmethod
    def load(cls, catalog="kepler"):
        """Load the saved model, or train it if it is missing or from another scikit-learn."""
        path = MODEL_DIR / f"{catalog}.joblib"
        if path.exists():
            d = joblib.load(path)
            if d.pop("sklearn") == sklearn.__version__:
                return cls(**d)
        print(f"No saved {catalog} model for this setup, training one now (about a minute)")
        model = cls.train(catalog)
        model.save()
        return model

    def score(self, rows):
        """Planet probability for each row. Missing columns are filled with the median."""
        rows = pd.DataFrame([rows]) if isinstance(rows, dict) else pd.DataFrame(rows)
        raw = rows.reindex(columns=self.raw_columns).apply(pd.to_numeric, errors="coerce")
        X, _ = CATALOGS[self.catalog][2](raw.assign(label=0))
        return self.pipeline.predict_proba(X[self.features])[:, 1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train and save the detection ensemble")
    ap.add_argument("--catalog", choices=list(CATALOGS), default="kepler")
    catalog = ap.parse_args().catalog
    print("Saved", DetectionModel.train(catalog).save())
