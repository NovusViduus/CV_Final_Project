"""Make the two poster figures from the saved cards and their exact NASA observations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from ext2_composition.images import spectrum_to_image
from pipeline.extensions import slug
from pipeline.run import CASES
from presentation.make_samples import model_view
from spectra_loader import load_real

OUT = Path("results/poster")
INK, RED, BLUE = "#202328", "#bb1431", "#135992"


def case(name):
    return json.loads(Path(f"results/pipeline/cards/{slug(name)}.json").read_text())


def spectrum():
    """The spectrum and both Gramian fields use the same wavelength mask."""
    row = case("WASP-39 b")
    real = load_real("data/shared")
    i, = np.flatnonzero(real.meta.spec_id == row["spectrum"]["file"])
    d, e, mask, wl = real.depth[i], real.err[i], real.mask[i], real.wl
    fig = plt.figure(figsize=(8.6, 6.0))
    top = fig.add_axes([.11, .705, .86, .27])
    top.errorbar(wl[mask], 100*d[mask], 100*e[mask], fmt="o", ms=4.8, color=BLUE,
                 lw=1.2, capsize=2, ecolor="#6285a8")
    top.set(ylabel="Transit depth (%)", xlabel="Wavelength (µm)")
    top.yaxis.set_major_locator(MaxNLocator(4))
    top.grid(axis="y", color="#dadde0", linewidth=.6)
    top.spines[["top", "right"]].set_visible(False)
    top.set_axisbelow(True)
    x = model_view(d, e, mask)
    fields = spectrum_to_image(x, ("gasf", "gadf"))[0].numpy()
    valid = (mask[:, None] & mask[None, :])[::-1, ::-1]
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#d6d6d6")
    ticks = [0, 13, 26, 39, 51]
    labels = [f"{wl[::-1][j]:.1f}" for j in ticks]
    for j, title in enumerate(("Gramian summation", "Gramian difference")):
        ax = fig.add_axes([.068 + j*.435, .078, .352, .432])
        values = np.ma.masked_where(~valid, fields[j, ::-1, ::-1])
        im = ax.imshow(values, origin="lower", interpolation="nearest", cmap=cmap, vmin=-1, vmax=1)
        ax.set_title(title, fontsize=13, weight="bold", pad=8)
        ax.set_xticks(ticks, labels)
        ax.set_yticks(ticks, labels)
        ax.tick_params(axis="both", labelsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.colorbar(im, cax=fig.add_axes([.868, .078, .018, .432]), ticks=[-1, -.5, 0, .5, 1])
    fig.savefig(OUT / "spectrum.pdf", dpi=300)
    plt.close(fig)


def temperatures():
    """The two estimates per planet share a spectrum. Error bars span one model sigma."""
    cards = [case(name) for name in CASES]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    fig.subplots_adjust(left=.227, bottom=.185, right=.975, top=.82)
    y = np.arange(len(CASES))[::-1]
    for stage, label, offset, color, marker in (
        ("composition", "Before correction", .13, BLUE, "o"),
        ("extension_3", "After correction", -.13, RED, "s"),
    ):
        vals = [c[stage]["values"]["planet_temp"] for c in cards]
        ax.errorbar([v["mean"] for v in vals], y+offset, xerr=[v["sigma"] for v in vals],
                    label=label, fmt=marker, color=color, lw=1.7, capsize=3, ms=7)
    ax.scatter([c["known_temperature_K"] for c in cards], y, color=INK, marker="D",
               label="NASA catalog", s=60, zorder=3)
    ax.set_yticks(y, CASES, fontweight="bold")
    ax.set(ylim=(-.52, 3.52), xlim=(0, 1800), xlabel="Equilibrium temperature (K)")
    ax.set_xticks(range(0, 1801, 300))
    ax.tick_params(axis="y", length=0, pad=10)
    ax.grid(axis="x", color="#d0d2d4", lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["left", "right", "top"]].set_visible(False)
    fig.legend(loc="upper center", ncols=3, fontsize=12, frameon=False, handletextpad=.4)
    fig.savefig(OUT / "temperatures.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "text.color": INK, "pdf.fonttype": 42})
    spectrum()
    temperatures()
