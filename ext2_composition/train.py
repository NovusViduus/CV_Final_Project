"""
Train one model. Run from the repo root:

    python -m ext2_composition.train --model cnn
    python -m ext2_composition.train --model vit --lr 5e-4
    python -m ext2_composition.train --model cnn --side none --name cnn_shape_only
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spectra_loader import load_abc

from .data import SIDE_MODES, TARGETS, Scaler, Split, pick_device, random_masks
from .features import EXTRA_CHANNELS, EXTRA_SCALARS
from .images import IMAGES
from .models import MODELS, build_model, gaussian_nll

RUNS = Path(__file__).resolve().parent / "runs"
VAL_NOISE_SEED = 101
DEFAULTS = dict(
    name="run",
    model="cnn",
    side="full",
    features=[],
    images=["gasf", "mtf"],
    epochs=40,
    batch=256,
    lr=1e-3,
    patience=10,
    max_minutes=28.0,
    ariel_share=0.0,
    seed=0,
)


@torch.no_grad()
def split_loss(model, split, cfg, batch=1024):
    """Mean loss on a whole split, and the mean for each target."""
    model.eval()
    total = torch.zeros(len(TARGETS), device=split.device)
    for idx in torch.arange(len(split), device=split.device).split(batch):
        x, side, y = split.eval_batch(idx, cfg["side"], cfg["features"])
        mean, logvar = model(x, side)
        total += (0.5 * (logvar + (y - mean) ** 2 * torch.exp(-logvar))).sum(0)
    return (total / len(split)).cpu().numpy()


def load_splits(data="data/shared", device="auto", train_share=1.0):
    """Train split plus two fixed versions of val: all bins seen, and partly hidden."""
    device = pick_device(device)
    abc = load_abc(data)
    train, val = abc.subset("train"), abc.subset("val")
    scaler = Scaler.fit(train)
    if train_share < 1:
        rng = np.random.default_rng(0)
        train = train.subset(np.sort(rng.choice(len(train), int(len(train) * train_share), False)))
    return dict(
        train=Split(train, scaler, device),
        scaler=scaler,
        device=device,
        val=Split(val, scaler, device, noise_seed=VAL_NOISE_SEED),
        val_partial=Split(
            val,
            scaler,
            device,
            noise_seed=VAL_NOISE_SEED,
            masks=random_masks(len(val), val.n_bins, VAL_NOISE_SEED),
        ),
    )


def fit(cfg, splits, out=None, quiet=False):
    """Train one model. Returns a summary, and saves the best weights if `out` is given."""
    cfg = {**DEFAULTS, **cfg}
    device, tr = splits["device"], splits["train"]
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    if not quiet:
        print(f"{cfg['name']}: {n_par:,} parameters on {device}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    steps = cfg["epochs"] * int(np.ceil(len(tr) / cfg["batch"]))  # warm up, then cosine
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / 500, 0.5 * (1 + np.cos(np.pi * min(i / steps, 1))))
    )
    # monotonic time stands still while a laptop sleeps, so sleep does not use up the time limit
    best, bad, history, chosen, t0 = np.inf, 0, [], {}, time.monotonic()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(tr)).to(device).split(cfg["batch"]):
            x, side, y = tr.train_batch(idx, cfg["side"], cfg["features"], cfg["ariel_share"])
            loss = gaussian_nll(*model(x, side), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.detach() * len(idx)
        full, part = (split_loss(model, splits[k], cfg) for k in ("val", "val_partial"))
        score = float(full.mean() + part.mean()) / 2  # full and partial spectra count equally
        minutes = (time.monotonic() - t0) / 60
        history.append(
            dict(
                epoch=epoch,
                train_nll=total.item() / len(tr),
                val_nll_full=full.mean(),
                val_nll_partial=part.mean(),
                minutes=minutes,
            )
        )
        if not quiet:
            print(
                f"  epoch {epoch:3d}  train {history[-1]['train_nll']:.4f}  val full "
                f"{full.mean():.4f}  val partial {part.mean():.4f}  {minutes:.1f} min",
                flush=True,
            )
        if score < best - 1e-4:
            best, bad = score, 0
            chosen = dict(
                best_epoch=epoch,
                val_nll=score,
                val_nll_full=float(full.mean()),
                val_nll_partial=float(part.mean()),
                val_nll_gases=float(full[1:].mean() + part[1:].mean()) / 2,
            )
            if out is not None:
                out.mkdir(parents=True, exist_ok=True)
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "model.pt")
        else:
            bad += 1
        if bad >= cfg["patience"] or minutes > cfg["max_minutes"]:
            break
    summary = dict(**cfg, parameters=n_par, minutes=round(minutes, 1), **chosen)
    if out is not None:
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        stats = splits["scaler"].stats
        (out / "config.json").write_text(
            json.dumps(dict(**summary, wl=stats["wl"], scaler=stats), indent=2)
        )
    return summary


def main():
    ap = argparse.ArgumentParser(description="Train one composition model")
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--name", help="run folder name, default is the model name")
    ap.add_argument("--side", choices=SIDE_MODES, default="full")
    ap.add_argument("--features", nargs="*", default=[], choices=[*EXTRA_CHANNELS, *EXTRA_SCALARS])
    ap.add_argument("--images", nargs="+", default=["gasf", "mtf"], choices=IMAGES)
    ap.add_argument("--data", default="data/shared")
    ap.add_argument("--device", default="auto")
    for key in ("epochs", "batch", "lr", "patience", "max_minutes", "ariel_share", "seed"):
        ap.add_argument(
            "--" + key.replace("_", "-"), type=type(DEFAULTS[key]), default=DEFAULTS[key]
        )
    cfg = vars(ap.parse_args())
    cfg["name"] = cfg["name"] or cfg["model"]
    splits = load_splits(cfg.pop("data"), cfg.pop("device"))
    s = fit(cfg, splits, RUNS / cfg["name"])
    print(f"  best epoch {s['best_epoch']}, val loss {s['val_nll']:.4f}, {s['minutes']} min")


if __name__ == "__main__":
    main()
