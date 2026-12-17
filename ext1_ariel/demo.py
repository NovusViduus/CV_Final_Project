"""Local raw-frame experiment on simulated planets. No Kaggle files are used."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import ext1
from .simulated import simulate


def generate(work, count=40, pairs=187):
    """Process one planet at a time so large intermediate frames are short-lived."""
    truth = []
    for i in range(count):
        with TemporaryDirectory() as tmp:
            ids, _, _ = simulate(Path(tmp), pairs=pairs, seed=5330 + i)
            tables = ext1.load_tables(tmp)
            truth.append(tables["truth"])
            ext1.process_planet(ids[0], tables, work / "curves")
        if (i + 1) % 5 == 0:
            print(f"{i+1}/{count} simulated planets extracted", flush=True)
    labels = pd.concat(truth, verify_integrity=True)
    labels.to_csv(work / "truth.csv")
    np.savez(work / "grid.npz", wl=tables["wl"], width=tables["width"])


def score(work):
    """Select the extractor on validation rows, then score the six unseen simulations."""
    import matplotlib.pyplot as plt

    with np.load(work / "grid.npz") as grid:
        tables = dict(grid)
    tables["truth"] = pd.read_csv(work / "truth.csv", index_col=0)
    ids = {p.stem for p in (work / "curves").glob("*.npz") if p.stem.isdigit()}
    if ids != set(tables["truth"].index.astype(str)) or len(ids) != 40:
        raise ValueError("Expected the 40 simulated curves for this run. Use an empty output folder.")
    result = ext1.learn(work / "curves", tables, work, seeds=1, epochs=40)
    fig = ext1.figure_results(result, tables)
    fig.suptitle("Local detector simulation • 6 test planets • no Kaggle observations")
    fig.savefig(work / "extraction.pdf")
    plt.close(fig)
    print("Validation choice:", result["best"])
    print(result["metrics"].query("metric == 'median_abs_error_ppm'").to_string(index=False))


def make_cards(work):
    """Use only the test IDs from this simulation, never a named archive planet."""
    from pipeline.run import Pipeline, run

    split = pd.read_csv(work / "split.csv")
    ids = split.loc[split.split == "test", "planet_id"].astype(str).tolist()
    if len(ids) != 6 or not all((work / "spectra" / f"{v}.npz").exists() for v in ids):
        raise SystemExit("Run python -m ext1_ariel.demo first to generate the six test spectra.")
    pipe = Pipeline(ariel_dir=work / "spectra")
    cards = run(ids, pipe, out=work)
    for card in cards:
        for key in ("extension_1", "composition", "oddness"):
            if card[key]["status"] != "ok":
                raise ValueError(f"Failed {key} on {card['planet']}")
    print("Simulated spectra only. These frames have no gas labels.")


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards-only", action="store_true", help="use the six exported test spectra")
    parser.add_argument("--out", type=Path, default=Path("results/ariel_simulation"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    work = args.out
    work.mkdir(parents=True, exist_ok=True)
    if not args.cards_only:
        # The curves and simulated ground truth stay out of both the repo and the ZIP.
        with TemporaryDirectory(dir=work) as tmp:
            scratch = Path(tmp)
            generate(scratch)
            score(scratch)
            for file in (scratch / "spectra").glob("*.npz"):
                (work / "spectra").mkdir(exist_ok=True)
                file.replace(work / "spectra" / file.name)
            for name in ("metrics.csv", "split.csv", "model.pt", "extraction.pdf"):
                (scratch / name).replace(work / name)
    make_cards(work)
