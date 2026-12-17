# Extension 1: spectrum from raw Ariel frames

Turns the raw detector frames of the [Ariel Data Challenge 2025](https://www.kaggle.com/competitions/ariel-data-challenge-2025) into a transit depth and an error at 283 wavelengths.

**Status: the code is ready, but it has not been run on the real data yet.** It has only been tested on simulated files with the same layout. There are no results to report until the steps below are done.

## Run it on Kaggle

The full data set is about 250 GB, so do not download it. The notebook runs where the data already is.

1. Sign in to Kaggle. Open the competition page and accept the rules if it asks.
2. Go to kaggle.com/code, **New Notebook**, then **File > Import Notebook**, and upload `ext1_kaggle.ipynb`. It is the only file you need.
3. **Add Input > Competitions > Ariel Data Challenge 2025**.
4. Optional: turn on a GPU under **Settings > Accelerator**. Only the CNN uses it.
5. Run the cells down to **Check one planet**. The light curve should show one clear dip, and the blue points should scatter around the orange line (the true spectrum). If not, stop and look into it first.
6. **Save Version > Save & Run All**. You can close the tab. It takes 300 planets and stops starting new ones after 8 hours. Both numbers are at the top of the notebook.
7. Open the finished version and download `ext1_results.zip` from its Output tab.

## Put the results in this repo

Unzip in the root of the repo. The git rules skip `results/`, so add the files with `-f`:

```bash
unzip ext1_results.zip
git add -f results/ext1/spectra results/ext1/figures results/ext1/metrics.csv results/ext1/split.csv results/ext1/model.pt
python make_figures.py ext1 flow
```

Leave out `results/ext1/curves`. It is larger, and only needed to train the models again.

## How it works

| Step | What it does |
|---|---|
| Calibrate | ADC, bad pixels, linearity, dark, read pairs, flat field |
| Track jitter | Lucas-Kanade optical flow against the mean frame, then a Kalman smoother |
| Fit the transit | One transit shape per detector, then one depth per wavelength |
| PCA | Pulls noisy spectra towards the shapes seen in the training planets |
| CNN | Corrects the PCA spectrum and gives an error bar |

Planets are split 70 / 15 / 15. Every choice uses the validation planets, and the test planets are scored once at the end.

## Read this before you report numbers

* **Jitter correction may not help.** It adds a little noise, so the next steps use it only if it is better on the validation planets. The table shows both versions.
* **Check `coverage68`.** It should be near 0.68. A lower value means the error bars are too small.
* **Only test planets are exported**, about 45 of 300, because the models never saw them.
* The planets are simulated and have a number instead of a name, so the files are called `<planet_id>.npz`.
* Do not report carbon monoxide or carbon dioxide from these spectra. `pipeline/INTERFACES.md` explains why.

## Files

| File | What it is |
|---|---|
| `ext1_kaggle.ipynb` | The notebook to upload. It carries its own copy of `ext1.py` |
| `ext1.py` | All the code |
| `make_notebook.py` | Builds the notebook again. Run it after every change to `ext1.py` |
| `../tests/test_ext1.py` | Tests on simulated files: `pytest tests/test_ext1.py` |
