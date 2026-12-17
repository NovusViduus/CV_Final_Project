"""
Step 2: which wavelengths matter for each gas, measured in four ways.

  correlation, mutual information   data only, train split
  permutation                       shuffle one bin between planets, see how much worse it gets
  integrated gradients              how much each bin pushes the CNN prediction
  Grad CAM                          which image patches the ViT uses, mapped back to wavelength

    python -m ext2_composition.analysis.importance --cnn cnn --vit vit
"""

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import mutual_info_regression

from spectra_loader import load_abc, normalize_spectra

from ..data import TARGETS, Split, build_inputs, normalise, pick_device
from ..predict import CompositionModel
from ..train import RUNS, VAL_NOISE_SEED
from . import EXPECTED, OUT


def data_only(train, n=12000):
    """Correlation and mutual information between each normalised noisy bin and each target."""
    rng = np.random.default_rng(0)
    part = train.subset(rng.choice(len(train), n, replace=False))
    z = normalize_spectra(part.spectra + rng.normal(0, part.noise), part.noise)[0]
    y = part.targets[TARGETS]
    corr = np.stack(
        [np.abs([np.corrcoef(z[:, j], y[t])[0, 1] for j in range(z.shape[1])]) for t in TARGETS]
    )
    mi = np.stack([mutual_info_regression(z, y[t], random_state=0) for t in TARGETS])
    return corr, mi


@torch.no_grad()
def permutation(cm, split, repeats=2):
    """Rise in squared error, in units of the target variance, when one bin is shuffled."""
    cfg = cm.config
    cm.net.eval()

    def error(depth):
        out = 0
        for i in torch.arange(len(split), device=split.device).split(1024):
            x, side = build_inputs(
                depth[i],
                split.noise[i],
                split.mask[i],
                split.aux[i],
                cm.scaler,
                cfg["side"],
                cfg.get("features", ()),
            )
            out = out + ((cm.net(x, side)[0] - split.y[i]) ** 2).sum(0)
        return out / len(split)

    z, _, scale = normalise(split.depth, split.noise, split.mask)
    mean = split.depth.mean(1, keepdim=True)
    base = error(split.depth)
    gen = torch.Generator().manual_seed(0)
    rise = torch.zeros(len(TARGETS), z.shape[1], device=split.device)
    for j in range(z.shape[1]):
        for _ in range(repeats):
            mixed = z.clone()
            mixed[:, j] = z[torch.randperm(len(z), generator=gen).to(z.device), j]
            rise[:, j] += (error(mean + scale * mixed) - base) / repeats
    return rise.cpu().numpy(), base.cpu().numpy()


def integrated_gradients(cm, split, n=1024, steps=24):
    """Mean size of the push of each bin, starting from a flat spectrum (all zeros)."""
    idx = torch.arange(0, len(split), max(1, len(split) // n), device=split.device)[:n]
    x, side, _ = split.eval_batch(idx, cm.config["side"], cm.config.get("features", ()))
    out = np.zeros((len(TARGETS), x.shape[2]))
    values = x.clone()
    values[:, 1] = 0  # the mask itself stays fixed
    for k in range(len(TARGETS)):
        total = torch.zeros_like(x)
        for a in (np.arange(steps) + 0.5) / steps:
            step = (x - (1 - a) * values).requires_grad_(True)
            total += torch.autograd.grad(cm.net(step, side)[0][:, k].sum(), step)[0] / steps
        push = total * values
        out[k] = push.sum(1).abs().mean(0).detach().cpu().numpy()
    return out


def grad_cam(cm, split, n=1024, batch=256):
    """Grad CAM on the input of the last ViT layer. A patch counts for its row and column bins."""
    net = cm.net
    idx = torch.arange(0, len(split), max(1, len(split) // n), device=split.device)[:n]
    grid = 52 // net.patch.stride[0]
    out = np.zeros((len(TARGETS), 52))
    for part in idx.split(batch):
        x, side, _ = split.eval_batch(part, cm.config["side"], cm.config.get("features", ()))
        with torch.no_grad():
            tokens = net.encoder[:-1](net.embed(x))
        tokens = tokens.detach().requires_grad_(True)
        mean = net.head(net.norm(net.encoder[-1](tokens)[:, 0]), side)[0]
        for k in range(len(TARGETS)):
            g = torch.autograd.grad(mean[:, k].sum(), tokens, retain_graph=True)[0]
            cam = (g * tokens).sum(2).abs()[:, 1:].sum(0).detach().cpu().numpy()
            patch = np.zeros(grid * grid)
            patch[net.used.cpu().numpy()] = cam
            patch = patch.reshape(grid, grid)
            both = patch.sum(0) + patch.sum(1) if len(net.used) < grid**2 else patch.sum(0)
            out[k] += np.repeat(both, net.patch.stride[0])
    return out / len(idx)


def band_check(table, wl):
    """Mean importance inside the expected bands over the mean outside. Above 1 is good."""
    rows = []
    for (method, target), g in table.groupby(["method", "target"], sort=False):
        if target not in EXPECTED:
            continue
        inside = np.zeros(len(wl), bool)
        for lo, hi in EXPECTED[target]:
            inside |= (wl >= lo) & (wl <= hi)
        v = g.sort_values("bin")["importance"].to_numpy()
        top = np.argsort(-v)[:5]
        rows.append(
            dict(
                method=method,
                target=target,
                inside_over_outside=v[inside].mean() / max(v[~inside].mean(), 1e-12),
                top_bins_micron=" ".join(f"{wl[j]:.2f}" for j in top),
                top5_in_bands=int(inside[top].sum()),
            )
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", default="cnn")
    ap.add_argument("--vit", default="vit")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    args.device = pick_device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    abc = load_abc("data/shared")
    wl = abc.wl
    maps = dict(zip(("correlation", "mutual_information"), data_only(abc.subset("train"))))
    val = abc.subset("val")
    del abc
    for name, run, saliency in (
        ("cnn", args.cnn, integrated_gradients),
        ("vit", args.vit, grad_cam),
    ):
        cm = CompositionModel.load(RUNS / run, args.device)
        split = Split(val, cm.scaler, args.device, noise_seed=VAL_NOISE_SEED)
        if name == "cnn":
            maps["permutation_cnn"] = permutation(cm, split)[0]
        maps[f"{saliency.__name__}_{name}"] = saliency(cm, split)
    table = pd.DataFrame(
        [
            dict(method=m, target=t, bin=j, wl=wl[j], importance=v[i, j])
            for m, v in maps.items()
            for i, t in enumerate(TARGETS)
            for j in range(len(wl))
        ]
    )
    table.to_csv(OUT / "importance.csv", index=False, float_format="%.6g")
    check = band_check(table, wl)
    check.to_csv(OUT / "band_check.csv", index=False, float_format="%.3f")
    print(check.to_string(index=False))


if __name__ == "__main__":
    main()
