"""
Steps 3 and 4: try hand made features with the CNN, and image versions with the ViT.
Everything is judged on the val split. Finished runs are kept, so it can be stopped and resumed.

    python -m ext2_composition.analysis.screen features
    python -m ext2_composition.analysis.screen images
    python -m ext2_composition.analysis.screen best        # name of the winning image version
"""

import argparse
import resource

import pandas as pd
import torch

from ..train import fit, load_splits
from . import OUT

FEATURE_SETS = {
    "first version": [],
    "bands": ["bands"],
    "bands and ratios": ["bands", "ratios"],
    "differences": ["diff"],
    "slope": ["slope"],
    "channel offsets": ["offsets"],
    "height": ["height"],
    "spectrum over noise": ["snr"],
    "everything": ["snr", "diff", "bands", "ratios", "slope", "offsets", "height"],
}
IMAGE_SETS = [
    ["gasf"],
    ["gadf"],
    ["mtf"],
    ["recurrence"],
    ["scalogram"],
    ["lineplot"],
    ["gasf", "mtf"],
    ["gasf", "gadf"],
    ["gasf", "gadf", "mtf"],
    ["gasf", "recurrence"],
]


def jobs(kind):
    """Every run in a screen: label, config and share of the train split."""
    if kind == "features":
        for seed in (0, 1):
            for name, feats in FEATURE_SETS.items():
                yield name, dict(model="cnn", features=feats, epochs=12, seed=seed)
    else:
        for images in IMAGE_SETS:
            yield " + ".join(images), dict(
                model="vit", images=images, epochs=8, lr=5e-4, seed=0, max_minutes=60.0
            )


def best_images():
    """The image version with the lowest val loss on the five gases."""
    done = pd.read_csv(OUT / "screen_images.csv")
    if len(done) < len(IMAGE_SETS):
        raise SystemExit("the image screen is not finished")
    return done.loc[done["val_nll_gases"].idxmin(), "version"].split(" + ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["features", "images", "best"])
    kind = ap.parse_args().kind
    if kind == "best":
        print(" ".join(best_images()))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"screen_{kind}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["version", "seed"])
    splits = load_splits(train_share=1.0 if kind == "features" else 0.5)
    for name, cfg in jobs(kind):
        if ((done["version"] == name) & (done["seed"] == cfg["seed"])).any():
            continue
        s = fit({"name": name, **cfg}, splits, quiet=True)
        memory = (
            torch.mps.driver_allocated_memory()
            if splits["device"] == "mps"
            else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        )
        row = {
            "version": name,
            "seed": cfg["seed"],
            "val_nll": s["val_nll"],
            "val_nll_gases": s["val_nll_gases"],
            "val_nll_full": s["val_nll_full"],
            "val_nll_partial": s["val_nll_partial"],
            "parameters": s["parameters"],
            "minutes": s["minutes"],
            "memory_mb": round(memory / 1e6),
        }
        done = pd.DataFrame([row]) if done.empty else pd.concat([done, pd.DataFrame([row])])
        done.to_csv(path, index=False, float_format="%.5f")
        print(row, flush=True)
        if splits["device"] == "mps":
            torch.mps.empty_cache()
    print(done.groupby("version")[["val_nll", "val_nll_gases"]].mean().sort_values("val_nll_gases"))


if __name__ == "__main__":
    main()
