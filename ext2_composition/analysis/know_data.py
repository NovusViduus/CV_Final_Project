"""
Step 1: know the data. Writes small tables to results/ext2/analysis/.

    python -m ext2_composition.analysis.know_data
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from spectra_loader import ariel_channels, load_abc, load_real

from ..data import AUX, TARGETS
from . import OUT


def target_tables(abc):
    """Spread of each target, and how targets and aux columns move together."""
    t = abc.targets[TARGETS]
    t.describe(percentiles=[0.05, 0.5, 0.95]).T.to_csv(
        OUT / "target_summary.csv", float_format="%.4f"
    )
    both = pd.concat([t, abc.aux], axis=1).corr("spearman")
    both.loc[TARGETS, TARGETS].to_csv(OUT / "corr_targets.csv", float_format="%.4f")
    both.loc[abc.aux.columns, TARGETS].to_csv(OUT / "corr_aux_targets.csv", float_format="%.4f")
    return both


def what_aux_gives_away(abc):
    """R squared on val when each target is guessed from star and planet columns only."""
    train, val = abc.subset("train"), abc.subset("val")
    rows = []
    for name, cols in (("inputs we use", AUX), ("all aux with distance", list(abc.aux.columns))):
        for target in TARGETS:
            model = HistGradientBoostingRegressor(random_state=0, max_iter=200)
            model.fit(np.log10(train.aux[cols]), train.targets[target])
            rows.append(
                dict(
                    columns=name,
                    target=target,
                    r2=model.score(np.log10(val.aux[cols]), val.targets[target]),
                )
            )
    table = pd.DataFrame(rows).pivot(index="target", columns="columns", values="r2").loc[TARGETS]
    table.to_csv(OUT / "aux_only_r2.csv", float_format="%.4f")
    return table


def signal_per_bin(abc):
    """Size of the features in a spectrum over the noise of each bin, for the train planets."""
    train = abc.subset("train")
    ratio = train.spectra.std(1, keepdims=True) / train.noise
    table = pd.DataFrame(
        dict(
            wl=abc.wl,
            width=abc.width,
            channel=ariel_channels(abc.wl),
            median_signal_over_noise=np.median(ratio, 0),
            share_above_1=(ratio > 1).mean(0),
            share_above_3=(ratio > 3).mean(0),
        )
    )
    table.to_csv(OUT / "signal_per_bin.csv", index=False, float_format="%.4f")
    return table


def real_coverage(real):
    """Share of real spectra that fill each bin, by instrument."""
    label = (
        real.meta["facility"]
        .str.extract(r"\((JWST|VLT)\)")[0]
        .fillna(real.meta["facility"].str.split().str[:2].str.join(" "))
        + " "
        + real.meta["instrument"].str.extract(r"\(([^)]+)\)")[0].fillna(real.meta["instrument"])
    )
    rows = [
        dict(group="all", n=len(real), median_coverage=np.median(real.coverage), **fill(real.mask))
    ]
    good = real.coverage >= 0.5
    rows.append(
        dict(
            group="coverage 0.5 or more",
            n=int(good.sum()),
            median_coverage=np.median(real.coverage[good]),
            **fill(real.mask[good]),
        )
    )
    for name, n in label.value_counts().head(12).items():
        k = (label == name).to_numpy()
        rows.append(
            dict(group=name, n=n, median_coverage=np.median(real.coverage[k]), **fill(real.mask[k]))
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "real_coverage.csv", index=False, float_format="%.3f")
    return table


def fill(mask):
    return {f"bin_{j}": v for j, v in enumerate(mask.mean(0))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    abc = load_abc("data/shared")
    both = target_tables(abc)
    gases = both.loc[TARGETS, TARGETS].to_numpy()
    print("largest link between two targets:", np.abs(gases - np.eye(6)).max().round(4))
    links = both.loc[abc.aux.columns, TARGETS].abs()
    print(
        "aux columns with a link above 0.5:",
        [
            (a, t, round(links.loc[a, t], 3))
            for a in links.index
            for t in TARGETS
            if links.loc[a, t] > 0.5
        ],
    )
    print(what_aux_gives_away(abc).round(3).to_string())
    signal = signal_per_bin(abc)
    print(
        signal.groupby("channel", sort=False)[["median_signal_over_noise", "share_above_1"]]
        .median()
        .round(2)
        .to_string()
    )
    print(real_coverage(load_real("data/shared"))[["group", "n", "median_coverage"]].to_string())


if __name__ == "__main__":
    main()
