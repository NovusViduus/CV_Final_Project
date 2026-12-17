"""
Two checks on where the best model fails.

  hidden_gases.csv      a strong gas hides the others: error of each gas against the methane level (val)
  real_temperature.csv  predicted against known temperature for the real planets

    python -m ext2_composition.analysis.limits
"""

import numpy as np
import pandas as pd

from pipeline.match import PLANETS_CSV
from spectra_loader import load_abc

from ..data import TARGETS
from ..evaluate import OUT as RESULTS
from ..predict import CompositionModel
from ..train import RUNS, VAL_NOISE_SEED
from . import OUT

METHANE = (-9, -7, -5, -4, -3)


def hidden_gases():
    """RMSE of the other four gases in groups of true methane."""
    val = load_abc("data/shared").subset("val")
    depth = val.spectra + np.random.default_rng(VAL_NOISE_SEED).normal(0, val.noise)
    mean = CompositionModel.load(RUNS / "best").predict(depth, val.noise, aux=val.aux)["mean"]
    error = val.targets[TARGETS].reset_index(drop=True) - mean
    group = pd.cut(val.targets["log_CH4"].to_numpy(), METHANE)
    others = [t for t in TARGETS[1:] if t != "log_CH4"]
    table = (error[others] ** 2).groupby(group, observed=True).mean() ** 0.5
    table.insert(0, "n", pd.Series(group).value_counts())
    table.insert(0, "methane_to", METHANE[1:])
    table.insert(0, "methane_from", METHANE[:-1])
    return table.reset_index(drop=True)


def real_temperature():
    """One row per real planet: the spectrum with the best coverage and the known temperature."""
    r = pd.read_csv(RESULTS / "real_predictions.csv")
    r = r.sort_values("coverage", ascending=False, kind="stable").drop_duplicates("planet")
    known = pd.read_csv(PLANETS_CSV).set_index("pl_name")["pl_eqt"]
    r["known"] = r["planet"].map(known)
    r["error"] = r["planet_temp_mean"] - r["known"]
    r["inside_1_sigma"] = r["error"].abs() <= r["planet_temp_sigma"]
    cols = ["planet", "instrument", "coverage", "planet_temp_mean", "planet_temp_sigma"]
    return r.dropna(subset=["known"])[[*cols, "known", "error", "inside_1_sigma"]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hidden, real = hidden_gases(), real_temperature()
    hidden.to_csv(OUT / "hidden_gases.csv", index=False, float_format="%.3f")
    real.to_csv(OUT / "real_temperature.csv", index=False, float_format="%.3f")
    print(hidden.round(2).to_string(index=False))
    print(
        f"{len(real)} real planets: median temperature error {real.error.abs().median():.0f} K, "
        f"{real.inside_1_sigma.sum()} inside the 1 sigma bar"
    )


if __name__ == "__main__":
    main()
