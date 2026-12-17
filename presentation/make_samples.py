"""
Make the sample pictures for the presentation from saved results. Nothing is trained here.

    python -m presentation.make_samples

The examples are picked by fixed rules, not by hand, so they also show where the models are wrong:

  detection   planets at the 10th, 50th and 90th percentile of the detection only score, and for
              each kind of false positive the signal with the middle score of its kind
  ABC         the test planet whose mean error over the five gases is the middle one
  real        the three case study planets with the most complete spectra
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

import make_figures as M
from detection.exoplanet_ensemble import METRICS_DIR, TESS_CSV, engineer_tess, load_tess
from ext2_composition.data import TARGETS, normalise
from ext2_composition.images import spectrum_to_image
from oddball_hunter import AXIS, INK, INK2, SLOTS, _short_inst, _style, _wl_axis
from pipeline.detection_only import SCORES_CSV
from pipeline.extensions import slug

OUT = Path("presentation/samples")
REAL = ["WASP-39 b", "HD 189733 b", "HD 209458 b"]
IMAGES = {
    "gasf": "Gramian summation (used by the ViT)",
    "gadf": "Gramian difference (used by the ViT)",
    "mtf": "Markov transition",
}
FEATURES = {
    "duration_over_period": ("Duration\nover period", "{:.2%}"),
    "Depth (ppm)": ("Depth (ppm)", "{:,.0f}"),
    "Planet Radius (R_Earth)": ("Radius\n(Earth radii)", "{:.1f}"),
    "Planet SNR": ("Signal\nover noise", "{:.0f}"),
}
BINARY = r"retired as (?:a |an |tfop |fp/|eccentric )*eb\b"
ON_TOP = dict(fc="white", ec="none", pad=0.8)  # keeps numbers readable over lines
INSTRUMENT = r"instrument|scattered light|momentum dump|column effect|systematic"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# detection ---------------------------------------------------------------------------------
def labelled_signals():
    """Every labelled TESS signal with its features and its two held out scores."""
    raw, df = pd.read_csv(TESS_CSV, low_memory=False), load_tess(TESS_CSV)
    t = engineer_tess(df)[0][list(FEATURES)]
    t = t.join(raw.loc[df.index, ["TIC ID", "TOI", "TFOPWG Disposition", "Comments"]])
    t["label"] = df["label"]
    first = pd.read_csv(METRICS_DIR / "tess_heldout_scores.csv")
    second = pd.read_csv(SCORES_CSV).query("score_type == 'held out'")  # never in training
    ids = ["TIC ID", "TOI"]
    t = t.merge(first[[*ids, "prob_planet"]], on=ids, validate="1:1")
    return t.merge(second[[*ids, "prob_detection_only"]], on=ids, validate="1:1")


def pick_signals(t):
    """Three planets and three false positives, chosen by rank and not by hand."""
    t = t.dropna(subset=list(FEATURES))
    note = t["Comments"].fillna("").str.lower()
    neb = note.str.contains(r"\bneb\b|nearby eb")
    false = t["label"] == 0
    groups = (
        ("Planet, low score", t["label"] == 1, 0.1),
        ("Planet, middle score", t["label"] == 1, 0.5),
        ("Planet, high score", t["label"] == 1, 0.9),
        ("Eclipsing binary", false & note.str.contains(BINARY) & ~neb, 0.5),
        ("Blend with a\nnearby binary", false & neb, 0.5),
        (
            "Likely instrument\nnoise",
            (t["TFOPWG Disposition"] == "FA") & note.str.contains(INSTRUMENT),
            0.5,
        ),
    )
    rows = []
    for kind, k, q in groups:
        g = t[k].sort_values(["prob_detection_only", "TOI"])
        rows.append(
            g.iloc[round(q * (len(g) - 1))].to_dict() | {"kind": kind, "group_size": len(g)}
        )
    return pd.DataFrame(rows)


def fig_detection():
    t = labelled_signals()
    p = pick_signals(t)
    p.drop(columns="label").to_csv(OUT / "detection_samples.csv", index=False)
    x, colors = np.arange(6), [SLOTS[0]] * 3 + [SLOTS[1]] * 3
    fig, axes = plt.subplots(
        5, 1, figsize=(11, 9.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1, 1, 1.5])
    )
    for ax, (col, (name, form)) in zip(axes, FEATURES.items()):
        ax.scatter(x, p[col], s=70, c=colors, zorder=3)
        for i, v in enumerate(p[col]):
            ax.annotate(
                form.format(v),
                (i, v),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=INK,
                bbox=ON_TOP,
            )
        for label, c in ((1, SLOTS[0]), (0, SLOTS[1])):
            ax.axhline(t.loc[t.label == label, col].median(), color=c, lw=1.2, ls=(0, (5, 3)))
        ax.set_yscale("log")
        lo, hi = p[col].min(), p[col].max()
        ax.set_ylim(lo / 2.5, hi * 2.5)
        ax.set_ylabel(name, rotation=0, ha="right", va="center")
        ax.yaxis.set_major_formatter("{x:g}" if "%" not in form else PercentFormatter(1, 0))
        ax.minorticks_off()
        ax.grid(axis="x", visible=False)
    ax = axes[-1]
    for shift, col, alpha in ((-0.17, "prob_planet", 0.45), (0.17, "prob_detection_only", 1.0)):
        ax.bar(x + shift, p[col], 0.3, color=colors, alpha=alpha)
        for i, v in enumerate(p[col]):
            ax.text(
                i + shift, v + 0.03, f"{v:.2f}", ha="center", color=INK, bbox=ON_TOP, fontsize=8.5
            )
    ax.axhline(0.5, color=INK2, lw=1.2, ls=(0, (5, 3)))
    ax.text(5.48, 0.52, "called a planet above 0.5", ha="right", fontsize=7.5)
    ax.set(ylim=(0, 1.15), xlim=(-0.5, 5.5))
    ax.set_ylabel(
        "Planet score\n(pale: original,\nfull: detection only)", rotation=0, ha="right", va="center"
    )
    ax.grid(axis="x", visible=False)
    ax.set_xticks(x, [f"{k}\nTOI {v:g}" for k, v in zip(p.kind, p.TOI)], color=INK)
    axes[0].set_title(
        "Blue: confirmed planets. Orange: false positives. Dashed lines: the middle value of each group"
    )
    M.title(fig, "Real planets against false positives")
    save(fig, "detection_planets_and_false_positives")
    planets, false = t[t.label == 1], t[t.label == 0]
    print(
        p[
            ["kind", "TOI", "prob_planet", "prob_detection_only", "group_size", "Comments"]
        ].to_string()
    )
    for col in ("prob_planet", "prob_detection_only"):
        print(
            f"{col}: planets missed {(planets[col] < 0.5).mean():.1%}, "
            f"false positives called a planet {(false[col] >= 0.5).mean():.1%}"
        )


# spectra ------------------------------------------------------------------------------------
def model_view(depth, noise, mask):
    """The two channels the image code works on: normalised spectrum and mask."""
    t = [torch.tensor(np.where(mask, a, 0.0), dtype=torch.float32)[None] for a in (depth, noise)]
    m = torch.tensor(mask)[None]
    return torch.stack([normalise(*t, m)[0], m.float()], 1)


def draw_images(fig, axes, depth, noise, mask, wl):
    """The image versions, with missing wavelengths in grey."""
    x = model_view(depth, noise, mask)
    pair = mask[:, None] & mask[None, :]
    for ax, (kind, name) in zip(axes, IMAGES.items()):
        im = spectrum_to_image(x, (kind,))[0, 0].numpy()
        M.show_image(fig, ax, im, wl, name)
        shown = ax.images[0]
        shown.set_data(np.ma.masked_where(~pair[::-1, ::-1], im[::-1, ::-1]))
        shown.cmap.set_bad("#e0e0e0")


def draw_spectrum(ax, wl, depth, err, mask, name):
    ax.errorbar(
        wl[mask], 100 * depth[mask], 100 * err[mask], fmt="o", ms=4, color=SLOTS[0], ecolor=AXIS
    )
    _wl_axis(ax)
    ax.set(ylabel="Transit depth (%)", title=name)


def draw_gases(ax, mean, sigma, truth=None):
    pos = np.arange(5)[::-1]
    ax.errorbar(
        mean, pos, xerr=sigma, fmt="o", ms=7, color=SLOTS[0], elinewidth=2, label="Predicted"
    )
    if truth is not None:
        ax.plot(truth, pos, "D", ms=7, color=SLOTS[1], label="True value")
        ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.34))
    ax.set_yticks(pos, [M.NAMES[t] for t in TARGETS[1:]])
    ax.set(xlabel="log10 of the gas amount", ylim=(-0.6, 4.6))


def layout():
    fig = plt.figure(figsize=(13, 8.2))
    grid = fig.add_gridspec(2, 6)
    top = [fig.add_subplot(grid[0, :4]), fig.add_subplot(grid[0, 4:])]
    return fig, top, [fig.add_subplot(grid[1, 2 * i : 2 * i + 2]) for i in range(3)]


def fig_real(name):
    from spectra_loader import load_real

    card = json.loads(Path(f"results/pipeline/cards/{slug(name)}.json").read_text())
    real = load_real("data/shared")
    i = int(np.flatnonzero(real.meta.spec_id == card["spectrum"]["file"])[0])
    v = card["composition"]["values"]
    fig, (a, b), below = layout()
    inst, cover = _short_inst(card["spectrum"]["instrument"]), card["spectrum"]["coverage"]
    draw_spectrum(
        a,
        real.wl,
        real.depth[i],
        real.err[i],
        real.mask[i],
        f"Real spectrum, {inst}, {cover:.0%} of the bins",
    )
    draw_gases(b, [v[t]["mean"] for t in TARGETS[1:]], [v[t]["sigma"] for t in TARGETS[1:]])
    heat, known = v["planet_temp"], card["known_temperature_K"]
    b.set_title(
        f"Predicted gases, true amounts are not known\nTemperature: {heat['mean']:.0f} ± "
        f"{heat['sigma']:.0f} K predicted, {known:.0f} K known"
    )
    draw_images(fig, below, real.depth[i], real.err[i], real.mask[i], real.wl)
    M.title(fig, f"{name}: spectrum, images and predicted gases")
    save(fig, f"spectrum_{slug(name)}")


def typical_planet(d):
    """Row of the test planet whose mean absolute error over the gases is the middle one."""
    error = np.abs(d["y"] - d[f"mean_{d['best']}"])[:, 1:].mean(1)
    return int(np.argsort(error, kind="stable")[len(error) // 2])


def fig_abc():
    from ext2_composition.evaluate import noisy_test

    d = M.load_test()
    best, i = str(d["best"]), typical_planet(d)
    test, depth = noisy_test()
    assert np.allclose(test.targets[TARGETS].to_numpy()[i], d["y"][i])
    fig, (a, b), below = layout()
    seen = np.ones(len(test.wl), bool)
    draw_spectrum(a, test.wl, depth[i], test.noise[i], seen, "Simulated spectrum with noise")
    mean, sigma, y = d[f"mean_{best}"][i], d[f"sigma_{best}"][i], d["y"][i]
    draw_gases(b, mean[1:], sigma[1:], y[1:])
    b.set_title(
        f"Predicted against true gases\nTemperature: {mean[0]:.0f} ± {sigma[0]:.0f} K predicted, {y[0]:.0f} K true"
    )
    draw_images(fig, below, depth[i], test.noise[i], seen, test.wl)
    M.title(fig, "A simulated planet with a typical error, where we know the true answer")
    save(fig, "spectrum_simulated_planet")
    inside = np.abs(y - mean) <= sigma
    print("ABC row", i, dict(zip(TARGETS, zip(y.round(2), mean.round(2), sigma.round(2), inside))))


def main():
    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_detection()
    for name in REAL:
        fig_real(name)
    fig_abc()
    M.fig_card("WASP-39 b", lambda fig, _: save(fig, "pipeline_card_WASP-39_b"))


if __name__ == "__main__":
    main()
