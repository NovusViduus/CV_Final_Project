# CS 5330 final project: shared spectra data (+ Extension 4 oddball hunter)

Owner: Wenqi Hao

| File / folder | What it is |
|---|---|
| `data/shared/` | The data, ready to load (contents below) |
| `spectra_loader.py` | Loads the data; can also rebuild it from the raw downloads |
| `requirements.txt` | Python packages |
| `oddball_hunter.py` + `model/` (optional) | Extension 4: the trained oddball hunter, to score any spectrum |
| `figures/` | Extension 4 result figures |

## Quick start

**Download the data first.** The data files are not in this repo (too large for GitHub).
Download `shared_data_v1.zip` from Google Drive: (https://drive.google.com/file/d/10g34rHGeyVKhKCJ4zbzGENvj1QTLTzPC/view?usp=sharing)
Unzip it in the repo root so that the files end up in `data/shared/`.
1. Install the packages (Python 3.10 or newer):
   ```bash
   pip install -r requirements.txt
   ```
2. Put `spectra_loader.py` and the `data/shared` folder next to your code.
3. Load:
   ```python
   from spectra_loader import load_abc, load_real, normalize_spectra, torch_dataset

   abc = load_abc("data/shared")                    # simulated ABC spectra
   train, val, test = abc.subset("train"), abc.subset("val"), abc.subset("test")
   X, sigma = train.spectra, train.noise            # (N, 52) transit depth (Rp/Rs)^2 and 1-sigma noise
   y = train.targets[["planet_temp", "log_H2O", "log_CO2", "log_CO", "log_CH4", "log_NH3"]]
   abc.wl, abc.width                                # 52 bin centres / widths in micron

   z, mean, scale, noise_z = normalize_spectra(X, sigma)   # per-spectrum standardisation
   ds = torch_dataset(train, noise_augment=True)    # PyTorch Dataset -> (noisy spectrum, 6 targets)

   real = load_real("data/shared")                  # real spectra on the SAME 52 bins
   real.depth, real.err, real.mask                  # (M, 52); mask is False where there is no data
   real.meta                                        # pl_name, facility, instrument, coverage, ...
   real.raw(real.meta.spec_id[0])                   # the original, unbinned points
   ```

## What is in `data/shared` (built 2026-12-14)

| | |
|---|---|
| `abc_train.npz` | 91,392 ABC spectra x 52 bins, 0.55-7.28 µm (Zenodo record 6770103, Level 2 package) |
| Planets / star systems | 5,530 / 4,837 |
| Split (by star system) | train 64,481 · val 13,769 · test 13,142 |
| Labels (`targets`) | planet_temp, log_H2O, log_CO2, log_CH4, log_CO, log_NH3 |
| Aux columns (`aux`) | star_distance, star_mass_kg, star_radius_m, star_temperature, planet_mass_kg, planet_orbital_period, planet_distance, planet_radius_m, planet_surface_gravity |
| ABC spectra with feature SNR >= 3 | 50.7% |
| `nasa_transmission_*` | 1,006 real transmission spectra from the NASA Exoplanet Archive (accessed 2026-12-14): 273 JWST, 272 HST, 135 Spitzer, 45 Kepler, rest ground-based |
| Real spectra covering >= 50% of the 52 bins | 54 (median coverage 8%: most published spectra span a narrow wavelength range) |

The `.npz` files are NumPy archives for code, not for opening by hand;
`python spectra_loader.py inspect data/shared/abc_train.npz` lists what is inside.
The two `.csv` files can be opened directly.

## Things to know

- **Noise**: the ABC spectra are noise-free model spectra; `noise` is the 1-sigma Ariel
  uncertainty of each bin. To simulate a real observation add `np.random.normal(0, noise)`,
  or use `torch_dataset(train, noise_augment=True)`, which draws fresh noise every time a
  spectrum is read. `python spectra_loader.py check` prints a noise check that confirms
  this (neighbouring bins differ far less than the noise).
- **Split**: by star system (never by spectrum), 70/15/15, from a hash, so it is identical
  on every machine. Please all use `abc.subset("test")` as the test set.
- **Real spectra** are binned with an inverse-variance weighted mean; a bin is kept when the
  data cover at least half of it. `real.coverage` is the fraction of the 52 bins filled.

## Extension 4: using the trained oddball hunter (optional)

Needs `oddball_hunter.py` and the `model/` folder next to your code.

```python
from oddball_hunter import OddballHunter
hunter = OddballHunter.load("model")
s = hunter.score(depth, noise, mask)   # (N, 52) arrays; mask optional, NaN bins are skipped
s["combined"]                          # oddness score (0 = typical planet)
s["flag"]                              # True above the 1%-false-alarm threshold
s["ae_resid"]                          # per-bin residual in sigma: where the spectrum is odd
```

Each spectrum needs data in at least 5 bins (in practice use `real.coverage >= 0.5`).
To reproduce the Extension 4 results and figures:
`python oddball_hunter.py --data data/shared --out results/oddball --real --add-noise yes`.

## How `data/shared` was made (only needed to rebuild it)

```bash
python spectra_loader.py download-abc --dest data/abc
python spectra_loader.py download-nasa --dest data/nasa
python spectra_loader.py download-nasa --dest data/nasa --wget-script data/nasa/wget_spectra.bat
python spectra_loader.py build --abc data/abc --nasa data/nasa --out data/shared
python spectra_loader.py check --data data/shared
```

- `download-abc` downloads `Level2Data.zip` (3.2 GB, resumable, md5-checked) and unzips it,
  skipping the large posterior file `Tracedata.hdf5`.
- The NASA archive hands out spectrum files through a download script: open
  <https://exoplanetarchive.ipac.caltech.edu/cgi-bin/atmospheres/nph-firefly?atmospheres>,
  filter *Type of Spectrum* = Transmission, tick select-all, click
  **Download All Checked Spectra**, and save the text as `data/nasa/wget_spectra.bat`.

## Data credits

- ABC database: Changeat & Yip 2023, RAS Techniques and Instruments 2, 45; Zenodo record 6770103 (CC BY 4.0).
- NASA Exoplanet Archive, Atmospheric Spectroscopy Table, doi:10.26133/NEA36 (accessed 2026-12-14).
