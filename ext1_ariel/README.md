# Extension 1: spectrum from raw Ariel frames

Turns the raw detector frames of the [Ariel Data Challenge 2025](https://www.kaggle.com/competitions/ariel-data-challenge-2025) into a transit depth and an error at 283 wavelengths.

## Run locally

We ran `python -m ext1_ariel.demo` on locally generated frames. See [the results](../results/SUMMARY.md#raw-detector-frames). Keep these generated frames separate from the challenge data.

The local demo uses the team’s shared wavelength grid. Follow the [root setup](../README.md) first. Each of 40 planets has one simulated visit with 187 AIRS read pairs, 12 times as many FGS1 pairs and synthetic noise. The generator uses seeds 5330 through 5369. The planet split uses seed 0, with 28 training planets and six each for validation and testing. The local CNN uses one seed and 40 epochs. All tuning and scaling use training or validation rows. The six test exports go through the same pipeline as the Kaggle exports.

## Run all labeled challenge planets

Use [ext1_full.ipynb](ext1_full.ipynb) in a private Kaggle notebook with the [2025 competition](https://www.kaggle.com/competitions/ariel-data-challenge-2025/data) attached. This is the full version. It checks all 1,100 planet IDs before training. It prints progress and skips training if any curve is missing. The smaller notebook below is a separate 300-planet option.

One orbit in the training set grazes the star. For that geometry, the default starting radius of 0.10 stellar radii blocks no light. We start the fit with an overlapping radius using the orbital separation and inclination. We leave the allowed radius range unchanged. This uses no reference spectrum. The other 1,099 starting values are unchanged.

The original split is 770 training, 165 validation and 165 test planets. The quality filter excludes poor training fits only. Keep every validation and test case. To reproduce the end-to-end run, train on the full labeled set with the five default seeds and read the resulting metrics and split from the output ZIP.

The [full results](../results/SUMMARY.md#ariel-data-challenge-2025) use the labeled competition data. The saved detector scores are in `results/ext1/metrics.csv`. To check them after unzipping the full run, use `python -m ext1_ariel.verify_results results/ext1 PATH_TO_ARIEL`. The second argument points to the folder with `train.csv` and `wavelengths.csv`.

## Run a smaller sample on Kaggle

The full data set is about 250 GB, so do not download it. The notebook runs where the data already is.

1. Sign in to Kaggle. Open the competition page and accept the rules if it asks.
2. Go to kaggle.com/code, **New Notebook**, then **File > Import Notebook**, and upload `ext1_kaggle.ipynb`. Each notebook includes its own copy of the detector code.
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
