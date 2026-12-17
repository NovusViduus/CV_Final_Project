"""
What each change did to the score. Every run is scored on the val split, never on test.

    python -m ext2_composition.analysis.ablation
"""

import numpy as np
import pandas as pd

from spectra_loader import load_abc

from ..data import TARGETS, ariel_mask
from ..evaluate import evaluate_split, val_losses
from ..predict import CompositionModel
from ..train import RUNS, VAL_NOISE_SEED
from . import OUT

STEPS = {
    "mlp": "small MLP",
    "cnn": "CNN, first version",
    "cnn_snr": "CNN + spectrum over noise",
    "cnn_snr_ext1": "CNN + spectrum over noise + Extension 1 bins in training",
    "cnn_v2": "CNN, final (same, trained longer)",
    "cnn_v2_no_facts": "CNN, final, without star and planet facts",
    "cnn_v2_shape_only": "CNN, final, only the shape of the spectrum",
    "vit": "ViT, first version",
    "vit_image": "ViT + best image version",
    "vit_v2": "ViT, final (+ spectrum over noise + Extension 1 bins)",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val = load_abc("data/shared").subset("val")
    depth = val.spectra + np.random.default_rng(VAL_NOISE_SEED).normal(0, val.noise)
    ext1 = np.repeat(ariel_mask(val.wl)[None], len(val), 0)
    rows, loss = [], val_losses([r for r in STEPS if (RUNS / r / "config.json").exists()])
    for run, step in STEPS.items():
        if not (RUNS / run / "config.json").exists():
            print("skipped, not trained:", run)
            continue
        model = CompositionModel.load(RUNS / run)
        full = evaluate_split(run, model, val, depth).query("metric == 'r2'")
        part = evaluate_split(run, model, val, depth, ext1).query("metric == 'r2'")
        full, part = (t.set_index("target")["value"] for t in (full, part))
        c = model.config
        rows.append(
            {
                "run": run,
                "step": step,
                **loss.loc[run],
                **{f"r2_{t}": full[t] for t in TARGETS},
                "r2_gases_mean": full[TARGETS[1:]].mean(),
                "r2_gases_mean_ext1_bins": part[TARGETS[1:]].mean(),
                "epochs": c["epochs"],
                "minutes": c["minutes"],
                "parameters": c["parameters"],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ablation.csv", index=False, float_format="%.4f")
    print(table.drop(columns="step").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
