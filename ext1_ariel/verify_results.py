"""Recompute the held-out depth errors from the exported spectra and labeled data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ext1 import scores, split_planets


def verify(folder, data):
    labels = pd.read_csv(data / "train.csv").set_index("planet_id")
    recorded = pd.read_csv(folder / "split.csv")
    split = split_planets(labels.index.to_numpy())
    if len(labels) != 1100 or len(recorded) != 1100 or not recorded.planet_id.is_unique:
        raise ValueError("Expected 1,100 distinct labeled planets.")
    for name, expected in split.items():
        if set(recorded.loc[recorded.split == name, "planet_id"]) != set(expected):
            raise ValueError(f"Planet assignments differ in {name}.")
    test = sorted(split["test"])
    if sorted(int(f.stem) for f in (folder / "spectra").glob("*.npz")) != test:
        raise ValueError("The export must contain exactly the 165 test IDs.")
    grid = pd.read_csv(data / "wavelengths.csv").to_numpy().ravel()
    depths, errors = [], []
    for planet in test:
        with np.load(folder / "spectra" / f"{planet}.npz") as row:
            np.testing.assert_allclose(row["wl"], grid)
            for key in ("depth", "err", "wl", "width"):
                if row[key].shape != (283,) or not np.isfinite(row[key]).all():
                    raise ValueError(f"Bad {key} for {planet}.")
            if (row["err"] <= 0).any() or (row["width"] <= 0).any():
                raise ValueError(f"Invalid uncertainty or bin width for {planet}.")
            depths.append(row["depth"])
            errors.append(row["err"])
    truth = labels.loc[test].to_numpy()
    best = json.loads((folder / "selection.json").read_text())["best"]
    result = scores(best, np.stack(depths), np.stack(errors), truth)
    saved = pd.read_csv(folder / "metrics.csv")
    pd.testing.assert_frame_equal(result, saved[saved.model == best].reset_index(drop=True), atol=1e-5)
    # Pool all 282 infrared wavelengths per planet. Preserve every outlier.
    squared = np.square((np.stack(depths) - truth)[:, 1:]).sum(axis=1)
    share = squared.max() / squared.sum()
    print(result.to_string(index=False))
    print(f"Largest contribution to total squared AIRS error: {share:.1%} of {len(test)} planets' error.")
    return result, share


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="extracted results/ext1 directory")
    parser.add_argument("data", type=Path, help="directory with train.csv and wavelengths.csv")
    args = parser.parse_args()
    verify(args.folder, args.data)
