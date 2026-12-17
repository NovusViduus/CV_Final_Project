"""
Link the planets that have a real spectrum with the detection tables.

    python -m pipeline.match --download      # fetch the two NASA tables, then match
    python -m pipeline.match                 # match again from the files in data/raw

Kepler planets are found through their kepid, TESS planets through their TIC number. The orbital
period must agree within 1%, because one star can have several planets.
"""

import argparse
import datetime
import hashlib
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from detection.exoplanet_ensemble import KEPLER_CSV, METRICS_DIR, TESS_CSV
from detection.model import DetectionModel
from spectra_loader import load_real

from .detection_only import SCORES_CSV

RAW = Path("data/raw")
PLANETS_CSV = Path(__file__).resolve().parent / "planets.csv"
MATCH_CSV = Path("results/pipeline/crossmatch.csv")
HOST = "exoplanetarchive.ipac.caltech.edu"
QUERIES = {
    "pscomppars.csv": "select pl_name,hostname,tic_id,pl_orbper,pl_rade,pl_bmasse,pl_eqt,st_rad,"
    "st_mass,st_teff from pscomppars",
    "keplernames.csv": "select kepid,koi_name,kepler_name,pl_name from keplernames",
}
MIN_COVERAGE = 0.5
PERIOD_TOLERANCE = 0.01


def download():
    """Get both tables from the NASA Exoplanet Archive and note where they came from."""
    RAW.mkdir(parents=True, exist_ok=True)
    notes = [
        "# Where the files in this folder came from",
        "",
        "| File | Address | Date | Rows | md5 |",
        "|---|---|---|---|---|",
    ]
    for name, query in QUERIES.items():
        url = f"https://{HOST}/TAP/sync?" + urllib.parse.urlencode(dict(query=query, format="csv"))
        with urllib.request.urlopen(url, timeout=120) as reply:
            end = urllib.parse.urlparse(reply.geturl())
            if (end.scheme, end.hostname) != ("https", HOST):
                raise RuntimeError(f"sent to another site: {reply.geturl()}")
            data = reply.read()
        (RAW / name).write_bytes(data)
        table = pd.read_csv(RAW / name)
        wanted = query.split("select ")[1].split(" from")[0].split(",")
        if list(table.columns) != wanted or len(table) < 1000:
            raise RuntimeError(f"{name} does not look right: {table.shape}, {list(table.columns)}")
        md5 = hashlib.md5(data).hexdigest()
        notes.append(f"| {name} | {url} | {datetime.date.today()} | {len(table)} | {md5} |")
        print(f"{name}: {len(table)} rows, {len(data) / 1e3:.0f} kB, md5 {md5}")
    (RAW / "SOURCES.md").write_text("\n".join(notes) + "\n")


def build_planets(real_names):
    """Facts for every planet with a real spectrum, saved in the repo so no download is needed."""
    planets = pd.read_csv(RAW / "pscomppars.csv")
    kepler = pd.read_csv(RAW / "keplernames.csv").drop_duplicates("pl_name")
    planets = planets[planets["pl_name"].isin(real_names)]
    planets = planets.merge(kepler[["pl_name", "kepid"]], on="pl_name", how="left")
    planets.sort_values("pl_name").to_csv(PLANETS_CSV, index=False)
    return planets


def nearest_period(rows, column, period):
    """Row with the closest period, or None if it is more than 1% away."""
    if not len(rows) or not np.isfinite(period):
        return None
    off = (rows[column] - period).abs() / period
    return rows.loc[off.idxmin()] if off.min() <= PERIOD_TOLERANCE else None


def detection_scores(rows, catalog, id_cols):
    """Held out score if the row was in training (fair), else the score of the final model."""
    held_out = pd.read_csv(METRICS_DIR / f"{catalog}_heldout_scores.csv")
    merged = rows.merge(held_out[[*id_cols, "prob_planet"]], on=id_cols, how="left")
    new = merged["prob_planet"].isna().to_numpy()
    kind = np.where(new, "new to the model", "held out")
    if new.any():
        merged.loc[new, "prob_planet"] = DetectionModel.load(catalog).score(merged[new])
    return merged["prob_planet"].to_numpy(), kind


def match(real, planets):
    """One row per planet with a real spectrum: catalog ids, detection score and coverage."""
    meta = real.meta.assign(cov=real.coverage)
    best = meta.groupby("pl_name")["cov"].agg(["max", "size"])
    out = planets.copy()
    out["best_coverage"] = out["pl_name"].map(best["max"])
    out["n_spectra"] = out["pl_name"].map(best["size"])
    for col in ("catalog", "catalog_id", "disposition", "score_type"):
        out[col] = None
    out["prob_planet"] = np.nan
    out["prob_detection_only"] = np.nan
    only = pd.read_csv(SCORES_CSV).drop_duplicates(["TIC ID", "TOI"])

    kepler = pd.read_csv(KEPLER_CSV, comment="#")
    tess = pd.read_csv(TESS_CSV)
    tic = out["tic_id"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    found = {"kepler": [], "tess": []}
    for i, p in out.iterrows():
        hit = nearest_period(kepler[kepler["kepid"] == p["kepid"]], "tce_period", p["pl_orbper"])
        if hit is not None:
            found["kepler"].append((i, hit))
            continue
        hit = nearest_period(tess[tess["TIC ID"] == tic[i]], "Period (days)", p["pl_orbper"])
        if hit is not None:
            found["tess"].append((i, hit))

    for catalog, ids, label in (
        ("kepler", ["kepid", "tce_plnt_num"], "av_training_set"),
        ("tess", ["TIC ID", "TOI"], "TFOPWG Disposition"),
    ):
        if not found[catalog]:
            continue
        index = [i for i, _ in found[catalog]]
        rows = pd.DataFrame([h for _, h in found[catalog]]).reset_index(drop=True)
        rows = rows.astype({c: float for c in ids})
        prob, kind = detection_scores(rows, catalog, ids)
        out.loc[index, "prob_planet"] = prob
        out.loc[index, "score_type"] = kind
        if catalog == "tess":
            prob = rows[ids].merge(only, on=ids, how="left")["prob_detection_only"].to_numpy()
        out.loc[index, "prob_detection_only"] = prob
        out.loc[index, "catalog"] = catalog
        out.loc[index, "disposition"] = rows[label].to_numpy()
        out.loc[index, "catalog_id"] = [
            (
                f"KIC {r.kepid:.0f} signal {r.tce_plnt_num:.0f}"
                if catalog == "kepler"
                else f"TOI {r.TOI}"
            )
            for r in rows.itertuples()
        ]
    return out


def main():
    ap = argparse.ArgumentParser(description="Match real spectra with the detection tables")
    ap.add_argument("--download", action="store_true")
    if ap.parse_args().download:
        download()
    real = load_real("data/shared")
    if (RAW / "pscomppars.csv").exists():
        planets = build_planets(real.meta["pl_name"].unique())
    else:
        planets = pd.read_csv(PLANETS_CSV)
    table = match(real, planets)
    MATCH_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(MATCH_CSV, index=False, float_format="%.6g", lineterminator="\n")
    scored = table["prob_planet"].notna()
    good = table["best_coverage"] >= MIN_COVERAGE
    print(
        f"planets with a real spectrum: {real.meta['pl_name'].nunique()}, "
        f"in the NASA planet table: {len(table)}"
    )
    print(f"with a detection score: {scored.sum()} {table['catalog'].value_counts().to_dict()}")
    print(
        f"with a detection score and half of the bins or more: {(scored & good).sum()} "
        f"of {good.sum()}"
    )


if __name__ == "__main__":
    main()
