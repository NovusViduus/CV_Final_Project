"""
Adapters for Extensions 1 and 3. They are not in the repo yet, so every function says so clearly
instead of crashing. The agreed shapes are written down in pipeline/INTERFACES.md.
"""

import importlib
from pathlib import Path

import numpy as np

from spectra_loader import bin_spectrum

EXT1_FOLDER = Path("results/ext1/spectra")
EXT3_MODULE = "ext3_domain"


class NotAvailable(RuntimeError):
    """The extension has not been added yet."""


def slug(name):
    return name.replace(" ", "_").replace("/", "_")


def rebin_ext1(wl, width, depth, err, grid_wl, grid_width):
    """Rebin an Ariel challenge spectrum (283 wavelengths) to the 52 ABC bins.

    The width of each point is needed. The single point near 0.7 micron is far from the others,
    so a width guessed from the spacing would smear it over several bins.
    """
    wl, width, depth, err = (np.asarray(a, float).ravel() for a in (wl, width, depth, err))
    if not len(wl) == len(width) == len(depth) == len(err):
        raise ValueError("Extension 1 must give wl, width, depth and err of the same length")
    if not (np.isfinite(width).all() and (width > 0).all()):
        raise ValueError("Extension 1 must give a width above zero for every point")
    order = np.argsort(wl)
    return bin_spectrum(wl[order], width[order], depth[order], err[order], grid_wl, grid_width)


def ext1_spectrum(name, grid_wl, grid_width, folder=EXT1_FOLDER):
    """Spectrum made by Extension 1 for one planet, on the 52 bins: depth, err, mask."""
    path = Path(folder) / f"{slug(name)}.npz"
    if not path.exists():
        raise NotAvailable(
            "Extension 1 (spectrum from raw frames) is not available yet "
            f"for {name}: no file {path}"
        )
    data = np.load(path)
    missing = {"wl", "width", "depth", "err"} - set(data.files)
    if missing:
        raise ValueError(f"{path} has no {', '.join(sorted(missing))}, see pipeline/INTERFACES.md")
    return rebin_ext1(data["wl"], data["width"], data["depth"], data["err"], grid_wl, grid_width)


def ext3_adapt(depth, err, mask, module=EXT3_MODULE):
    """Adapted depth from Extension 3, same shape as the input."""
    try:
        adapt = importlib.import_module(module).adapt
    except (ModuleNotFoundError, AttributeError):
        raise NotAvailable(
            "Extension 3 (simulation to reality) is not available yet: "
            f"no function adapt in {module}"
        ) from None
    out = np.asarray(adapt(depth, err, mask), float)
    if out.shape != np.shape(depth):
        raise ValueError(f"Extension 3 returned shape {out.shape}, expected {np.shape(depth)}")
    return out
