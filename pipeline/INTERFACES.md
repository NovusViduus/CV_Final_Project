# How the extensions plug in

This page lists the shapes we agreed on. The code that checks them is in `pipeline/extensions.py`. It is on the branch `shreya/ext2-composition` until that is merged.

## Watch out: the bins run from long to short wavelength

The 52 shared bins start at 7.28 micron (bin 0) and end at 0.55 micron (bin 51). Always use the `wl` array that comes with the data. Do not assume that bin 0 is the shortest wavelength. Our figures flip the order, so they always show short wavelengths first.

## Units

* Depth and error are fractions, not percent or ppm. A depth of 1 percent is 0.01.
* Wavelength is in micron.
* A mask is True where the bin was observed.

## Extension 1: spectrum from raw frames (Jayasimha)

Save one file per planet as `results/ext1/spectra/<planet>.npz`. Write the planet name with underscores, for example `WASP-39_b.npz`.

| Array | Shape | What it is |
|---|---|---|
| `wl` | (283,) | centre of each wavelength point |
| `width` | (283,) | full width of each point, in micron |
| `depth` | (283,) | transit depth |
| `err` | (283,) | 1 sigma error |

The order of the wavelengths does not matter. The pipeline rebins the spectrum to the 52 bins with `spectra_loader.bin_spectrum` before Extensions 2 and 4 see it. Bins that the Ariel frames do not cover stay empty.

The width is needed. The single point near 0.7 micron stands alone, so a guessed width would spread it over several bins.

**What Extension 2 can and cannot say about these spectra.** They fill about 34 of the 52 bins: 1.95 to 3.9 micron plus one bin near 0.7 micron. The main bands of carbon dioxide (4.31 micron) and carbon monoxide (4.60 micron) are outside that range. We tested this on the validation planets by hiding the same bins.

* Carbon monoxide cannot be measured (R² 0.17). Please do not report it from these spectra.
* Carbon dioxide is only a weak hint. The model can still use the smaller band near 2.7 micron, but the typical error is about 0.86 in log10 (R² 0.65, against 0.94 with all bins). Please do not report it as a measurement.

The final model saw these same bins during training, which helped: methane (R² 0.93), water (0.77) and ammonia (0.75) work well.

Please also save your scores in `results/ext1/metrics.csv` with the columns `model, target, metric, value`. The report figure then appears by itself.

## Extension 3: simulation to reality (Graeme)

Make a module `ext3_domain` at the repo root with this function:

```python
def adapt(depth, err, mask):
    """All inputs are (N, 52). Return the adapted depth, also (N, 52)."""
```

The pipeline calls it on real spectra, then runs Extension 2 again on the result. To check your adapted spectra yourself:

```python
from ext2_composition.predict import CompositionModel

m = CompositionModel.load("ext2_composition/runs/best")
out = m.predict(adapted_depth, err, mask)
out["mean"], out["sigma"]
```

Please save your scores in `results/ext3/metrics.csv` with the same four columns.

## When something is missing

The pipeline does not crash. It writes "not available yet" on the card and goes on.
