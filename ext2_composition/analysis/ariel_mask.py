"""
How well does a model do when it sees only what Extension 1 can give? Val split only.

Extension 1 covers 1.95 to 3.9 micron plus one bin near 0.7 micron.

    python -m ext2_composition.analysis.ariel_mask --run best
"""

import argparse

import numpy as np
import pandas as pd

from spectra_loader import load_abc

from ..data import TARGETS
from ..evaluate import evaluate_split
from ..predict import CompositionModel
from ..train import RUNS, VAL_NOISE_SEED
from . import OUT


def ariel_mask(wl):
    """True for the bins that a spectrum from Extension 1 fills."""
    wl = np.asarray(wl)
    return ((wl >= 1.95) & (wl <= 3.9)) | ((wl > 0.6) & (wl < 0.8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="best")
    run = ap.parse_args().run
    OUT.mkdir(parents=True, exist_ok=True)
    val = load_abc("data/shared").subset("val")
    depth = val.spectra + np.random.default_rng(VAL_NOISE_SEED).normal(0, val.noise)
    model = CompositionModel.load(RUNS / run)
    seen = ariel_mask(val.wl)
    tables = []
    for name, mask, aux in (
        ("all 52 bins", None, True),
        (f"Extension 1 bins ({seen.sum()})", seen, True),
        ("Extension 1 bins, no planet facts", seen, False),
    ):
        m = None if mask is None else np.repeat(mask[None], len(val), 0)
        tables.append(evaluate_split(name, model, val, depth, m, use_aux=aux))
    table = pd.concat(tables).rename(columns={"model": "input"})
    table.insert(0, "run", model.config["name"])
    table.to_csv(OUT / f"ariel_mask_{model.config['name']}.csv", index=False, float_format="%.4f")
    for metric in ("rmse", "r2", "coverage68"):
        print(f"\n{metric} on val")
        print(
            table[table.metric == metric]
            .pivot(index="input", columns="target", values="value")[TARGETS]
            .round(3)
            .to_string()
        )


if __name__ == "__main__":
    main()
