#!/usr/bin/env python3
"""
Rebuild every report figure from saved results. Nothing is trained here.

    python make_figures.py                 # all figures
    python make_figures.py snr images      # only the ones named

The oddball figures belong to Extension 4 and are not touched.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from ext2_composition.analysis import EXPECTED
from ext2_composition.data import TARGETS
from oddball_hunter import (
    AXIS,
    GRID,
    INK,
    INK2,
    NORMAL,
    SLOTS,
    _ref_line,
    _short_inst,
    _style,
    _wl_axis,
)

FIGS = Path("figures")
EXT2 = Path("results/ext2")
DEEP = EXT2 / "analysis"
RUNS = Path("ext2_composition/runs")
NAMES = {
    "planet_temp": "Temperature (K)",
    "log_H2O": "Water",
    "log_CO2": "Carbon dioxide",
    "log_CO": "Carbon monoxide",
    "log_CH4": "Methane",
    "log_NH3": "Ammonia",
}
MODEL_NAMES = {
    "train_mean": "Always guess the mean",
    "mlp": "Small MLP",
    "cnn": "1D CNN, first",
    "vit": "ViT, first",
    "cnn_v2": "1D CNN, final",
    "vit_v2": "ViT, final",
}
MODEL_COLOR = {
    "train_mean": NORMAL,
    "mlp": SLOTS[3],
    "cnn": SLOTS[0],
    "cnn_v2": SLOTS[0],
    "vit": SLOTS[1],
    "vit_v2": SLOTS[1],
}
GAS_COLOR = dict(zip(TARGETS[1:], SLOTS))


def save(fig, name):
    """Write PNG and PDF, then free the memory."""
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", FIGS / name)


def title(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))


def load_test():
    return np.load(EXT2 / "test_predictions.npz")


def fig_truth():
    d = load_test()
    best = str(d["best"])
    y, mean = d["y"], d[f"mean_{best}"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4))
    for i, (ax, t) in enumerate(zip(axes.flat, TARGETS)):
        lo, hi = np.percentile(y[:, i], [0.2, 99.8])
        ax.hexbin(
            y[:, i],
            mean[:, i],
            gridsize=45,
            extent=(lo, hi, lo, hi),
            bins="log",
            cmap="Blues",
            mincnt=1,
            linewidths=0,
        )
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.2, ls=(0, (5, 3)))
        r2 = 1 - ((y[:, i] - mean[:, i]) ** 2).sum() / ((y[:, i] - y[:, i].mean()) ** 2).sum()
        ax.set(
            xlim=(lo, hi),
            ylim=(lo, hi),
            title=f"{NAMES[t]}   R² {r2:.2f}",
            xlabel="True value" if i else "True value (K)",
            ylabel="Predicted value",
        )
        ax.set_aspect("equal")
    title(fig, f"Predicted against true values on the test planets ({MODEL_NAMES[best]})")
    save(fig, "fig_ext2_truth")


def fig_models():
    m = pd.read_csv(EXT2 / "metrics.csv")
    order = [k for k in MODEL_NAMES if k in set(m.model)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    pos = np.arange(5)[::-1]
    for ax, metric, label in (
        (axes[0], "rmse", "RMSE (dex, lower is better)"),
        (axes[1], "r2", "R² (higher is better)"),
    ):
        for j, k in enumerate(order):
            v = m[(m.model == k) & (m.metric == metric)].set_index("target")["value"][TARGETS[1:]]
            first = k in ("cnn", "vit")
            ax.plot(
                v,
                pos + 0.28 - 0.56 * j / (len(order) - 1),
                ls="",
                ms=8,
                label=MODEL_NAMES[k],
                marker="s" if "vit" in k else "D" if k in ("mlp", "train_mean") else "o",
                mfc="white" if first else MODEL_COLOR[k],
                mec=MODEL_COLOR[k],
                mew=1.6,
            )
        ax.set_yticks(pos, [NAMES[t] for t in TARGETS[1:]])
        ax.set_xlabel(label)
    axes[0].set_title("(a) Typical error")
    axes[1].set_title("(b) Share of the spread explained")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(order))
    title(fig, "How well each model reads the five gases, test planets")
    fig.subplots_adjust(bottom=0.22)
    save(fig, "fig_ext2_models")


def fig_calibration():
    from scipy.stats import norm

    d = load_test()
    best = str(d["best"])
    y, mean, sigma = d["y"], d[f"mean_{best}"], d[f"sigma_{best}"]
    share = np.linspace(0.02, 0.99, 50)
    width = norm.ppf(0.5 + share / 2)
    miss = np.abs(y - mean) / sigma
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1.2, ls=(0, (5, 3)), label="Perfect")
    for i, t in enumerate(TARGETS):
        ax.plot(
            share,
            [(miss[:, i] <= w).mean() for w in width],
            color=GAS_COLOR.get(t, NORMAL),
            label=NAMES[t],
        )
    for x in (0.68, 0.95):
        ax.axvline(x, color=GRID, lw=1.5, zorder=0)
        ax.annotate(
            f"{x:.0%}",
            (x, 0.02),
            ha="right",
            fontsize=7.5,
            xytext=(-3, 0),
            textcoords="offset points",
        )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Interval the model promises",
        ylabel="Share of test planets inside it",
        title="Are the error bars honest?",
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_ext2_calibration")


def fig_snr():
    m = pd.read_csv(EXT2 / "metrics_by_snr.csv")
    d = load_test()
    m = m[(m.model == str(d["best"])) & (m.metric == "rmse")]
    groups = m[["snr_low", "snr_high", "n"]].drop_duplicates()
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for t in TARGETS[1:]:
        v = m[m.target == t]["value"].to_numpy()
        base = d["y"][:, TARGETS.index(t)].std()
        ax.plot(
            range(len(v)),
            v / base,
            marker="o",
            ms=6,
            mec="white",
            color=GAS_COLOR[t],
            label=NAMES[t],
        )
    _ref_line(ax, y=1.0, text="no better than guessing the mean")
    names = [
        f"{a:g} to {b:g}" if np.isfinite(b) else f"{a:g} or more"
        for a, b in zip(groups.snr_low, groups.snr_high)
    ]
    ax.set_xticks(range(len(names)), [f"{a}\n{n:,} planets" for a, n in zip(names, groups.n)])
    ax.set(
        xlabel="Feature SNR of the noisy spectrum",
        ylabel="Error over the spread of the gas",
        ylim=(0, 1.12),
        title="Bigger features are not easier: one strong gas hides the others",
    )
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    save(fig, "fig_ext2_snr")


def example_planet():
    """A test planet with a clear signal, plenty of water and carbon dioxide, and its noisy depth."""
    from ext2_composition.evaluate import noisy_test

    test, depth = noisy_test()
    t = test.targets
    good = (
        (test.spectra.std(1) / np.median(test.noise, 1) > 8) & (t.log_H2O > -5) & (t.log_CO2 > -6)
    )
    i = int(np.flatnonzero(good)[0])
    return test.subset(np.array([i])), depth[i : i + 1]


def as_input(depth):
    import torch

    z = (depth - depth.mean()) / depth.std()
    return torch.tensor(np.stack([z, np.ones_like(z)], 1), dtype=torch.float32)


def fig_example():
    from ext2_composition.images import spectrum_to_image
    from ext2_composition.predict import CompositionModel

    planet, depth = example_planet()
    p = CompositionModel.load(RUNS / "best").predict(depth, planet.noise, aux=planet.aux)
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1, 1.1])
    )
    a.errorbar(
        planet.wl,
        1e6 * depth[0],
        1e6 * planet.noise[0],
        fmt="o",
        ms=3.5,
        color=SLOTS[0],
        ecolor=AXIS,
        elinewidth=1,
    )
    _wl_axis(a)
    a.set(ylabel="Transit depth (ppm)", title="(a) Spectrum with noise")
    im = spectrum_to_image(as_input(depth), ("gasf",))[0, 0].numpy()
    show_image(fig, b, im, planet.wl, "(b) The same spectrum as an image")
    pos = np.arange(5)[::-1]
    truth = planet.targets[TARGETS[1:]].iloc[0]
    c.errorbar(
        p["mean"].iloc[0, 1:],
        pos,
        xerr=p["sigma"].iloc[0, 1:],
        fmt="o",
        ms=7,
        color=SLOTS[0],
        elinewidth=2,
        label="Prediction and 1 sigma",
    )
    c.plot(truth, pos, "D", ms=7, color=SLOTS[1], label="Truth")
    c.set_yticks(pos, [NAMES[t] for t in TARGETS[1:]])
    c.set(xlabel="log10 of the gas amount", title="(c) Predicted gases", ylim=(-1.3, 4.5))
    c.legend(loc="lower left", ncol=2)
    title(fig, "From spectrum to composition, one test planet")
    save(fig, "fig_ext2_example")


def show_image(fig, ax, im, wl, name, paired=True):
    """Draw an image version. The bins run long to short, so flip them: short wavelength first."""
    wl = wl[::-1]
    im = im[::-1, ::-1] if paired else im[:, ::-1]
    cmap = "RdBu_r" if im.min() < -0.05 else "Blues"
    top = np.abs(im).max()
    h = ax.imshow(
        im,
        cmap=cmap,
        vmin=-top if cmap == "RdBu_r" else 0,
        vmax=top,
        origin="lower" if paired else "upper",
    )
    ticks = [int(np.abs(wl - v).argmin()) for v in (1, 2, 2.5, 3, 3.5, 5, 7)]
    ax.set_xticks(ticks, [f"{wl[j]:.1f}" for j in ticks])
    if paired:
        ax.set_yticks(ticks, [f"{wl[j]:.1f}" for j in ticks])
        ax.set_ylabel("Wavelength (µm)")
    else:
        ax.set_yticks([])
    ax.grid(False)
    ax.set_title(name)
    ax.set_xlabel("Wavelength (µm)")
    fig.colorbar(h, ax=ax, fraction=0.046)


IMAGE_NAMES = dict(
    gasf="Gramian summation",
    gadf="Gramian difference",
    mtf="Markov transition",
    recurrence="Recurrence plot",
    scalogram="Wavelet scalogram",
    lineplot="Line plot",
)


def fig_images():
    from ext2_composition.images import IMAGES, PAIRED, spectrum_to_image

    planet, depth = example_planet()
    x = as_input(depth)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4))
    for ax, k in zip(axes.flat, IMAGES):
        show_image(
            fig,
            ax,
            spectrum_to_image(x, (k,))[0, 0].numpy(),
            planet.wl,
            IMAGE_NAMES[k],
            k in PAIRED,
        )
    title(fig, "One planet in six image versions")
    save(fig, "fig_ext2_images")


def fig_importance():
    t = pd.read_csv(DEEP / "importance.csv")
    wl = np.sort(t.wl.unique())
    names = {
        "mutual_information": "Mutual information (data only)",
        "permutation_cnn": "Shuffling one bin (CNN)",
        "integrated_gradients_cnn": "Integrated gradients (CNN)",
        "grad_cam_vit": "Grad CAM (ViT)",
    }
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    edges = np.arange(len(wl) + 1) - 0.5
    for ax, (m, name) in zip(axes, names.items()):
        g = (
            t[t.method == m]
            .pivot(index="target", columns="wl", values="importance")
            .loc[TARGETS[1:]]
        )
        v = g.to_numpy().clip(min=0)
        v = v / v.max(1, keepdims=True)
        h = ax.pcolormesh(edges, np.arange(6) - 0.5, v, cmap="Blues", vmin=0, vmax=1)
        for i, gas in enumerate(TARGETS[1:]):
            for lo, hi in EXPECTED[gas]:
                j = np.flatnonzero((wl >= lo) & (wl <= hi))
                if len(j):
                    ax.plot(
                        [j[0] - 0.5, j[-1] + 0.5],
                        [i + 0.42] * 2,
                        color=SLOTS[1],
                        lw=3,
                        solid_capstyle="butt",
                    )
        ax.set_yticks(range(5), [NAMES[k] for k in TARGETS[1:]])
        ax.invert_yaxis()
        ax.grid(False)
        ax.set_title(name)
        fig.colorbar(h, ax=ax, pad=0.01, label="Share of the top bin")
    shown = range(0, len(wl), 3)
    axes[-1].set_xticks(shown, [f"{wl[j]:.2f}" for j in shown])
    axes[-1].set_xlabel(
        "Wavelength of the bin (µm). Orange lines mark where each gas should absorb"
    )
    title(fig, "Which wavelengths matter for each gas")
    save(fig, "fig_ext2_importance")


def fig_detectability():
    t = pd.read_csv(DEEP / "detectability.csv")
    lev = pd.read_csv(DEEP / "detection_levels.csv").set_index(["target", "group"])
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, gas in zip(axes.flat, TARGETS[1:]):
        g = t[t.target == gas]
        lims = [g.true_low.min(), g.true_high.max()]
        ax.plot(lims, lims, color=INK2, lw=1.2, ls=(0, (5, 3)), label="Perfect")
        for (name, k), col in zip(g.groupby("group", sort=False), SLOTS):
            x = (k.true_low + k.true_high) / 2
            ax.plot(x, k.mean_prediction, color=col, label=name[0].upper() + name[1:])
            if name == "all planets":
                ax.fill_between(
                    x,
                    k.mean_prediction - k.mean_sigma,
                    k.mean_prediction + k.mean_sigma,
                    color=col,
                    alpha=0.15,
                    lw=0,
                )
        level = lev.loc[(gas, "all planets")]
        _ref_line(ax, x=level["seen_above"], text=f"seen above {level['seen_above']:g}", at=0.0)
        if np.isfinite(level["measured_above"]):
            _ref_line(
                ax,
                x=level["measured_above"],
                at=1.0,
                side="right" if level["measured_above"] < lims[0] + 2.5 else "left",
                text=f"measured above {level['measured_above']:g}",
            )
        ax.set(title=NAMES[gas], xlabel="True log10 amount", ylabel="Mean prediction", xlim=lims)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    title(fig, "Small amounts of gas cannot be seen: the prediction goes flat")
    save(fig, "fig_ext2_detectability")


def fig_bins():
    s = pd.read_csv(DEEP / "signal_per_bin.csv")
    cov = pd.read_csv(DEEP / "real_coverage.csv").set_index("group")
    bins = [f"bin_{j}" for j in range(52)]
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True)
    a.plot(s.wl, s.median_signal_over_noise, marker="o", ms=4, mec="white", color=SLOTS[0])
    _ref_line(a, y=1.0, text="signal equals noise", at=0.35)
    a.set(
        ylabel="Feature size over noise (median)",
        title="(a) How clear is each bin in the simulated data?",
        ylim=(0, None),
    )
    for name, col in (("all", NORMAL), ("coverage 0.5 or more", SLOTS[1])):
        b.plot(
            s.wl,
            100 * cov.loc[name, bins].astype(float),
            color=col,
            marker="o",
            ms=4,
            mec="white",
            label=f"{'All real spectra' if name == 'all' else 'Real spectra with half of the bins'}"
            f" ({int(cov.loc[name, 'n'])})",
        )
    b.set(
        ylabel="Real spectra with this bin (%)",
        title="(b) Which bins do real spectra fill?",
        ylim=(0, 108),
    )
    b.legend(loc="upper right")
    for ax in (a, b):
        _wl_axis(ax)
    a.set_xlabel("")
    title(fig, "What each wavelength bin offers")
    save(fig, "fig_ext2_bins")


def fig_real():
    r = pd.read_csv(EXT2 / "real_predictions.csv")
    r = r.sort_values("coverage", ascending=False).drop_duplicates("planet").sort_values("planet")
    stats = json.loads((RUNS / "best/config.json").read_text())["scaler"]
    pos = np.arange(len(r))[::-1]
    fig, axes = plt.subplots(1, 6, figsize=(14, 7.4), sharey=True)
    for i, (ax, t) in enumerate(zip(axes, TARGETS)):
        mu, sd = stats["y_mean"][i], stats["y_std"][i]
        ax.axvspan(mu - sd, mu + sd, color=GRID, alpha=0.7, lw=0)
        ax.errorbar(
            r[f"{t}_mean"],
            pos,
            xerr=r[f"{t}_sigma"],
            fmt="o",
            ms=5,
            color=GAS_COLOR.get(t, INK2),
            elinewidth=1.4,
        )
        ax.set_title(NAMES[t])
        ax.set_xlabel("K" if i == 0 else "log10 amount")
    axes[0].set_yticks(pos, r.planet)
    axes[0].set_ylim(-0.8, len(r) - 0.2)
    title(
        fig,
        "Real NASA spectra, before domain adaptation. Grey band: spread of the training planets",
    )
    save(fig, "fig_ext2_real")


def box(ax, x, y, w, h, head, body, color, dashed=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc="white",
            ec=color,
            lw=1.8,
            ls=(0, (4, 3)) if dashed else "-",
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.70,
        head,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="semibold",
        color=INK,
    )
    ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center", fontsize=8, color=INK2)


def fig_flow():
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    ax.set(xlim=(0, 12.5), ylim=(0, 5.2))
    ax.axis("off")
    have1 = any(Path(f"results/{d}/metrics.csv").exists() for d in ("ext1", "ariel_simulation"))
    have3 = Path("results/ext3/metrics.csv").exists()
    items = [
        (0.1, 3.4, "Transit detection", "Kepler and TESS scores\nmatched by ID and period", INK2, False),
        (3.3, 3.4, "Archive spectra", "NASA observations on\n52 wavelength bins", INK2, False),
        (0.1, 0.5, "Simulated detectors", "Calibrate frames and\nfit 283 transit depths", SLOTS[3], not have1),
        (3.3, 0.5, "Extracted spectra", "34 of 52 bins\nNo JWST correction", SLOTS[3], not have1),
        (6.5, 3.4, "Domain adaptation", "Correct observed bins\nwithin their uncertainty", SLOTS[2], not have3),
        (9.7, 3.4, "Composition", "One CNN for both sources\nOmit CO and CO₂ for Ariel", SLOTS[0], False),
        (9.7, 0.5, "Anomaly detection", "Original spectrum only", SLOTS[1], False),
    ]
    for x, y, head, body, col, dashed in items:
        box(ax, x, y, 2.6, 1.35, head, body, col, dashed)
    arrow = dict(arrowstyle="-|>", color=INK2, lw=1.4, shrinkA=0, shrinkB=0)
    for a, b in (
        ((2.75, 4.08), (3.25, 4.08)), ((2.75, 1.18), (3.25, 1.18)),
        ((5.95, 4.08), (6.45, 4.08)), ((9.15, 4.08), (9.65, 4.08)),
        ((5.95, 3.50), (7.8, 2.6)), ((5.95, 1.78), (7.8, 2.6)),
        ((7.8, 2.6), (9.65, 3.50)), ((7.8, 2.6), (9.65, 1.78)),
    ):
        ax.annotate("", b, a, arrowprops=arrow)
    ax.text(7.8, 2.28, "Original inputs", fontsize=8, color=INK2, ha="center", va="top")
    ax.set_title("Archive observations and simulated detector frames", fontsize=11)
    save(fig, "fig_pipeline_flow")


def fig_card(name, keep=None):
    """One planet from detection score to gases to oddness. `keep` can replace save()."""
    from pipeline.extensions import slug
    from spectra_loader import load_real

    card = json.loads(Path(f"results/pipeline/cards/{slug(name)}.json").read_text())
    real = load_real("data/shared")
    i = int(np.flatnonzero(real.meta.spec_id == card["spectrum"]["file"])[0])
    k = real.mask[i]
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[0.95, 1.4, 1.2])
    )
    a.axis("off")
    d, o, v = card["detection"], card["oddness"], card["composition"]["values"]
    ok = d["status"] == "ok"
    facts = [
        ("Planet score, original", f"{d['probability']:.0%}" if ok else "no score"),
        (
            "Planet score, detection only",
            f"{d['probability_detection_only']:.0%}" if ok else "no score",
        ),
        (
            "Temperature, predicted (known value)",
            f"{v['planet_temp']['mean']:.0f} ± {v['planet_temp']['sigma']:.0f} K"
            + (f" ({card['known_temperature_K']:.0f} K)" if card["known_temperature_K"] else ""),
        ),
        (
            "Oddness",
            f"{o['score']:.1f}, {'odd' if o['flag'] else 'normal'} (limit {o['threshold']:.1f})",
        ),
    ]
    for j, (head, value) in enumerate(facts):
        a.text(0, 0.96 - 0.26 * j, head, fontsize=9, color=INK2, transform=a.transAxes)
        a.text(
            0,
            0.85 - 0.26 * j,
            value,
            fontsize=15,
            color=INK,
            fontweight="semibold",
            transform=a.transAxes,
        )
    b.errorbar(
        real.wl[k],
        100 * real.depth[i][k],
        100 * real.err[i][k],
        fmt="o",
        ms=4,
        color=SLOTS[0],
        ecolor=AXIS,
    )
    _wl_axis(b)
    b.set(
        ylabel="Transit depth (%)",
        title=f"{_short_inst(card['spectrum']['instrument'])}, {card['spectrum']['coverage']:.0%} of the bins",
    )
    pos = np.arange(5)[::-1]
    c.errorbar(
        [v[t]["mean"] for t in TARGETS[1:]],
        pos,
        xerr=[v[t]["sigma"] for t in TARGETS[1:]],
        fmt="o",
        ms=7,
        color=SLOTS[0],
        elinewidth=2,
    )
    c.set_yticks(pos, [NAMES[t] for t in TARGETS[1:]])
    c.set(
        xlabel="log10 of the gas amount", title="Gases, before domain adaptation", ylim=(-0.6, 4.6)
    )
    title(fig, f"Case study: {name}")
    (keep or save)(fig, f"fig_pipeline_card_{slug(name)}")


def fig_cards():
    from pipeline.run import CASES

    for name in CASES:
        fig_card(name)


def fig_waiting(number):
    """Scores of Extension 1 or 3 if they exist, else a grey panel that says we are waiting."""
    path = Path(f"results/ext{number}/metrics.csv")
    demo = Path("results/ariel_simulation/metrics.csv")
    if number == 1 and (path.exists() or demo.exists()):
        m = pd.read_csv(path if path.exists() else demo).query("metric == 'median_abs_error_ppm'")
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, band in zip(axes, ("FGS1", "AIRS-CH0")):
            rows = m[m.target == band].iloc[::-1]
            bars = ax.barh(rows.model, rows.value, color=SLOTS[0])
            ax.bar_label(bars, fmt="%.1f", padding=3)
            ax.set(xlim=(0, rows.value.max() * 1.24), xlabel="Median absolute error (ppm)", title=band)
            ax.grid(axis="y", visible=False)
        title(fig, "Ariel Data Challenge 2025, held-out transit depth errors"
              if path.exists() else "Local detector simulation, six test planets (separate from Kaggle)")
    elif not path.exists():
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.set_facecolor("#eeeeee")
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        ax.text(
            0.5,
            0.5,
            f"waiting for Extension {number} results",
            ha="center",
            va="center",
            fontsize=13,
            color=INK2,
            transform=ax.transAxes,
        )
    elif number == 3:
        # The candidate pools differ, so compare methods within each group.
        table = pd.read_csv(path).pivot(index="target", columns="model", values="value")
        fig, ax = plt.subplots(figsize=(7, 4.2))
        x = np.arange(2)
        for j, method in enumerate(("Raw", "Encoder", "Combined")):
            values = table.loc[["ABC", "JWST archive"], method]
            bars = ax.bar(x + (j - 1) * .24, values, .215, color=SLOTS[j], label=method)
            ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set_xticks(x, ["ABC simulations\n1,344 queries", "JWST archive\n33 queries"])
        ax.set(ylim=(0, 100), ylabel="Correct first match (%)")
        ax.legend(loc="upper center", ncol=3)
        ax.grid(axis="x", visible=False)
        title(fig, "Matching spectra by shape and learned features")
    else:
        m = pd.read_csv(path)
        names = list(m.metric.unique())
        fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 4), squeeze=False)
        for ax, metric in zip(axes[0], names):
            for j, (model, g) in enumerate(m[m.metric == metric].groupby("model", sort=False)):
                ax.plot(g.value, g.target, "o", ms=8, color=SLOTS[j % len(SLOTS)], label=model)
            ax.set_title(metric)
        axes[0][0].legend()
        title(fig, f"Extension {number} results")
    save(fig, f"fig_ext{number}_results")


def nice(version):
    """Readable name of an input version."""
    text = " + ".join(IMAGE_NAMES.get(k, k) for k in version.split(" + "))
    return text[0].upper() + text[1:]


def fig_screens():
    """Val loss of every input version that was tried. Lower is better."""
    f, g = (pd.read_csv(DEEP / f"screen_{k}.csv") for k in ("features", "images"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, t, base, name in (
        (axes[0], f, "first version", "(a) Extra inputs for the CNN, two seeds"),
        (axes[1], g, "gasf + mtf", "(b) Image versions for the ViT, half of the training data"),
    ):
        order = t.groupby("version")["val_nll_gases"].mean().sort_values(ascending=False).index
        for i, version in enumerate(order):
            v = t.loc[t.version == version, "val_nll_gases"]
            col = SLOTS[1] if version == base else SLOTS[0]
            ax.plot(v, [i] * len(v), "o", ms=8, color=col, mec="white")
        at = t.loc[t.version == base, "val_nll_gases"].mean()
        ax.axvline(at, color=SLOTS[1], lw=1.2, ls=(0, (5, 3)), zorder=0)
        ax.set_yticks(range(len(order)), [nice(v) for v in order])
        ax.set(xlabel="Val loss on the five gases (lower is better)", title=name)
    title(fig, "Which inputs help? Orange marks the version we started with")
    save(fig, "fig_ext2_screens")


FIGURES = {
    "screens": fig_screens,
    "truth": fig_truth,
    "models": fig_models,
    "calibration": fig_calibration,
    "snr": fig_snr,
    "example": fig_example,
    "images": fig_images,
    "importance": fig_importance,
    "detectability": fig_detectability,
    "bins": fig_bins,
    "real": fig_real,
    "flow": fig_flow,
    "cards": fig_cards,
    "ext1": lambda: fig_waiting(1),
    "ext3": lambda: fig_waiting(3),
}


def main():
    ap = argparse.ArgumentParser(description="Rebuild the report figures")
    ap.add_argument("names", nargs="*", help=f"any of: {', '.join(FIGURES)}")
    _style()
    for name in ap.parse_args().names or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main()
