"""
Run every stage for one or more real planets and write one card per planet.

    python -m pipeline.run --planet "WASP-39 b"
    python -m pipeline.run --planet "WASP-39 b" "K2-18 b"
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ext2_composition.data import TARGETS
from ext2_composition.predict import CompositionModel
from oddball_hunter import OddballHunter
from spectra_loader import load_real

from .extensions import EXT1_FOLDER, NotAvailable, ext1_spectrum, ext3_adapt, slug
from .match import MATCH_CSV, MIN_COVERAGE, PLANETS_CSV, match

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("results/pipeline")
R_SUN, M_SUN, R_EARTH, M_EARTH, G = 6.957e8, 1.98847e30, 6.371e6, 5.9722e24, 6.6743e-11
CASES = ["WASP-39 b", "K2-18 b", "HD 189733 b", "HD 209458 b"]  # the report case studies
TEMP_RANGE, TEMP_LOW = (101, 5476), 393  # ABC train: full range in K, and its 5th percentile
LABELS = {
    "planet_temp": "temperature (K)",
    "log_H2O": "water",
    "log_CO2": "carbon dioxide",
    "log_CO": "carbon monoxide",
    "log_CH4": "methane",
    "log_NH3": "ammonia",
}


def planet_aux(planets):
    """Star and planet facts in the units of the ABC data (SI)."""
    radius, mass = planets["pl_rade"] * R_EARTH, planets["pl_bmasse"] * M_EARTH
    return pd.DataFrame(
        {
            "star_radius_m": planets["st_rad"] * R_SUN,
            "star_mass_kg": planets["st_mass"] * M_SUN,
            "star_temperature": planets["st_teff"],
            "planet_radius_m": radius,
            "planet_mass_kg": mass,
            "planet_surface_gravity": G * mass / radius**2,
        }
    ).reset_index(drop=True)


def temperature_note(known):
    """How the known temperature sits inside the temperatures the model was trained on."""
    if known is None:
        return "no known temperature"
    if not TEMP_RANGE[0] <= known <= TEMP_RANGE[1]:
        return "outside training range"
    if known < TEMP_LOW:
        return "inside training range, but fewer than 5 percent of training spectra are this cool"
    return "inside training range"


class Pipeline:
    """Loads every stage once, then makes cards."""

    def __init__(self, composition=None, root=ROOT, ariel_dir=EXT1_FOLDER):
        self.ariel_dir = Path(ariel_dir)
        self.real = load_real(root / "data/shared")
        self.planets = pd.read_csv(PLANETS_CSV)
        if (root / MATCH_CSV).exists():
            self.matches = pd.read_csv(root / MATCH_CSV)
        else:
            self.matches = match(self.real, self.planets)
        self.composition = composition or CompositionModel.load(root / "ext2_composition/runs/best")
        self.hunter = OddballHunter.load(root / "model")

    def detection(self, name):
        row = self.matches[self.matches["pl_name"] == name]
        if not len(row) or pd.isna(row["prob_planet"].iloc[0]):
            return {"status": "not in the Kepler or TESS tables"}
        r = row.iloc[0]
        return {
            "status": "ok",
            "probability": round(float(r["prob_planet"]), 4),
            "probability_detection_only": round(float(r["prob_detection_only"]), 4),
            "catalog": r["catalog"],
            "id": r["catalog_id"],
            "score_type": r["score_type"],
        }

    def best_spectrum(self, name):
        """Index of the spectrum with the most bins. Ties go to the smaller error."""
        rows = np.flatnonzero((self.real.meta["pl_name"] == name).to_numpy())
        if not len(rows):
            return None, 0
        error = [
            np.nanmedian(self.real.err[i][self.real.mask[i]]) if self.real.mask[i].any() else np.inf
            for i in rows
        ]
        order = np.lexsort((error, -self.real.coverage[rows]))
        return rows[order[0]], len(rows)

    def compose(self, name, depth, err, mask):
        facts = self.planets[self.planets["pl_name"] == name]
        aux = planet_aux(facts) if len(facts) else None
        p = self.composition.predict(depth, err, mask, aux)
        return {
            t: {
                "mean": round(float(p["mean"][t].iloc[0]), 3),
                "sigma": round(float(p["sigma"][t].iloc[0]), 3),
            }
            for t in TARGETS
        }

    def card(self, name):
        card = {
            "planet": name,
            "composition_model": self.composition.model_id,
            "detection": self.detection(name),
        }
        known = self.planets.loc[self.planets["pl_name"] == name, "pl_eqt"].dropna()
        card["known_temperature_K"] = float(known.iloc[0]) if len(known) else None
        card["temperature_note"] = temperature_note(card["known_temperature_K"])
        i, n = self.best_spectrum(name)
        if i is None:
            card["spectrum"] = {"status": "no real spectrum in our data"}
        else:
            m = self.real.meta.iloc[i]
            card["spectrum"] = {
                "status": "ok",
                "instrument": m["instrument"],
                "file": m["spec_id"],
                "coverage": round(float(self.real.coverage[i]), 3),
                "n_spectra": n,
            }
        try:
            d, e, k = ext1_spectrum(name, self.real.wl, self.real.width, self.ariel_dir)
            card["extension_1"] = {
                "status": "ok",
                "bins": int(k.sum()),
                "median_depth": float(np.median(d[k])) if k.any() else None,
            }
        except NotAvailable as e:
            card["extension_1"] = {"status": str(e)}

        # Ariel IDs represent simulated planets. Never attach a real planet's
        # metadata or apply the JWST correction to the simulated detector data.
        ariel = i is None and card["extension_1"]["status"] == "ok"
        if ariel:
            card["spectrum"] = {
                "status": "ok",
                "instrument": "Ariel simulation (FGS1 and AIRS-CH0)",
                "file": f"{slug(name)}.npz",
                "coverage": round(float(k.mean()), 3),
                "n_spectra": 1,
            }
            depth, err, mask = d[None, :], e[None, :], k[None, :]
        elif i is not None:
            depth, err, mask = (a[i:i+1] for a in (self.real.depth, self.real.err, self.real.mask))
        if card["spectrum"].get("coverage", 0) < MIN_COVERAGE:
            reason = "needs a spectrum with at least half of the 52 bins"
            for stage in ("composition", "oddness", "extension_3"):
                card[stage] = {"status": reason}
            return card
        card["composition"] = {
            "status": "ok",
            "note": "Ariel simulation" if ariel else "before domain adaptation",
            "values": self.compose(None if ariel else name, depth, err, mask),
        }
        s = self.hunter.score(depth, err, mask)
        card["oddness"] = {
            "status": "ok",
            "score": round(float(s["combined"][0]), 2),
            "threshold": round(float(self.hunter.calib["threshold"]), 2),
            "flag": bool(s["flag"][0]),
        }
        if ariel:
            # These wavelengths miss the main CO and CO2 absorption bands.
            for target in ("log_CO", "log_CO2"):
                del card["composition"]["values"][target]
            card["composition"]["limits"] = "CO and CO2 omitted because of wavelength coverage."
            card["extension_3"] = {"status": "JWST correction does not apply to Ariel simulations."}
            return card
        try:
            adapted = ext3_adapt(depth, err, mask)
            card["extension_3"] = {
                "status": "ok",
                "note": "after domain adaptation",
                "values": self.compose(name, adapted, err, mask),
            }
        except NotAvailable as e:
            card["extension_3"] = {"status": str(e)}
        return card


def show(card):
    """The card as plain text."""
    lines = [f"=== {card['planet']} ==="]
    d, s = card["detection"], card["spectrum"]
    if d["status"] == "ok":
        lines += [
            f"Detection    {d['id']}, {d['score_type']} scores",
            f"               original score       {d['probability']:.3f}",
            f"               detection only       {d['probability_detection_only']:.3f}  "
            + "(without follow up columns)",
        ]
    else:
        lines.append(f"Detection    {d['status']}")
    lines.append(
        f"Spectrum     {s['instrument']}, {s['coverage']:.0%} of the bins"
        if s["status"] == "ok"
        else f"Spectrum     {s['status']}"
    )
    c, o = card["composition"], card["oddness"]
    if c["status"] == "ok":
        lines.append("Composition  Model estimates only. Gas abundances are in log10 units.")
        # Use the same order in both columns even if a saved card was sorted by key.
        adapted = card["extension_3"]
        passes = [c, adapted] if adapted["status"] == "ok" else [c]
        lines.append(" " * 33 + "".join(f"{p['note']:>27}" for p in passes))
        for t in TARGETS:
            if t not in c["values"]:
                continue
            estimates = []
            for p in passes:
                v = p["values"][t]
                estimates.append(f"{v['mean']:.2f} +/- {v['sigma']:.2f}")
            lines.append(f"               {LABELS[t]:18s}" + "".join(f"{v:>27}" for v in estimates))
        if "limits" in c:
            lines.append("               " + c["limits"])
        if card["known_temperature_K"]:
            lines.append(
                f"               known temperature {card['known_temperature_K']:9.0f}"
                "        (NASA table, a check on the model)"
            )
            lines.append(f"               {card['temperature_note']}")
        lines.append(
            f"Oddness      {o['score']} (flag above {o['threshold']}): "
            f"{'ODD' if o['flag'] else 'normal'}"
        )
    else:
        lines.append(f"Composition  {c['status']}")
    extraction = card["extension_1"]
    if extraction["status"] == "ok":
        lines.append(f"Raw frames   {extraction['bins']} of 52 bins covered")
    elif s["status"] == "ok":
        lines.append("Source       NASA Exoplanet Archive")
    if c["status"] == "ok" and card["extension_3"]["status"] != "ok":
        lines.append(f"Adaptation   {card['extension_3']['status']}")
    return "\n".join(lines)


def run(names, pipeline=None, out=OUT):
    """Make, print and save the cards. Returns them as a list of dicts."""
    pipeline = pipeline or Pipeline()
    if pipeline.composition.model_id is None and Path(out).resolve() == (ROOT / OUT).resolve():
        raise ValueError(
            "this composition model was never trained and saved, so its cards must "
            "not go to results/pipeline"
        )
    folder = Path(out) / "cards"
    folder.mkdir(parents=True, exist_ok=True)
    cards = []
    for name in names:
        card = pipeline.card(name)
        text = show(card)
        print(text + "\n")
        (folder / f"{slug(name)}.json").write_text(json.dumps(card, indent=2))
        (folder / f"{slug(name)}.txt").write_text(text + "\n")
        cards.append(card)
    return cards


def main():
    ap = argparse.ArgumentParser(description="Analyze NASA spectra or numbered Ariel extractions")
    ap.add_argument("--planet", nargs="+", default=CASES, help="default: the four case studies")
    ap.add_argument("--ariel-dir", type=Path, default=EXT1_FOLDER, help="folder of extracted spectra")
    args = ap.parse_args()
    run(args.planet, Pipeline(ariel_dir=args.ariel_dir))


if __name__ == "__main__":
    main()
