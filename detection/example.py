"""Score one known planet and one known false positive from the Kepler table.

Run from the repo root:  python -m detection.example
"""
import pandas as pd

from .exoplanet_ensemble import KEPLER_CSV, METRICS_DIR
from .model import DetectionModel

EXAMPLES = [("Kepler 22 b, a known planet", 10593626, 1)]


def main():
    table = pd.read_csv(KEPLER_CSV, comment="#")
    held_out = pd.read_csv(METRICS_DIR / "kepler_heldout_scores.csv")
    # first astrophysical false positive in the table
    fp = table[table["av_training_set"] == "AFP"].iloc[0]
    examples = EXAMPLES + [(f"KIC {fp.kepid}, a known false positive", fp.kepid, fp.tce_plnt_num)]

    model = DetectionModel.load("kepler")
    for name, kepid, num in examples:
        pick = lambda d: d[(d["kepid"] == kepid) & (d["tce_plnt_num"] == num)]
        print(name)
        print(f"  final model:              {model.score(pick(table))[0]:.3f}")
        print(f"  cross validation (fair):  {pick(held_out)['prob_planet'].iloc[0]:.3f}")


if __name__ == "__main__":
    main()
