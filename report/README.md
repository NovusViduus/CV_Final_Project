# Reading Exoplanet Atmospheres from Transit Spectra

This is a review draft assembled with AI assistance from the team’s code, run logs and project notes. The course asks the authors to write the paper themselves. Use the draft to check the numbers and structure, and write the final text in your own words. Check the author list and citations before submission.

## Build

Upload the contents of this ZIP to Overleaf. Set `main.tex` as the main document and choose pdfLaTeX. The plots are included, so the source builds offline without the Kaggle data. For a local copy with TeX Live and IEEEtran run `latexmk -pdf -halt-on-error main.tex`.

## Where to check the results

Use the [version of the project used for the draft](https://github.com/NovusViduus/CV_Final_Project/tree/88d5b8ea9b535bb8a867ad12f5197112cfb04d1e).

| Section | Input files in the project |
|---|---|
| Ariel | `results/ext1/metrics.csv`, `ext1_ariel/verify_results.py` and the selected test spectra from the Kaggle export |
| Gas estimates | `results/ext2/metrics.csv`, `results/ext2/analysis/ariel_mask_cnn_v2.csv` and `results/ext2/analysis/band_check.csv` |
| Simulation to reality | `results/ext3/README.md`, `sim2real/reference/metrics-5330.json` through `metrics-5332.json` |
| Catalog temperatures | `results/checks/temperatures.csv` and `results/pipeline/cards`. The two selections break ties differently. |
| Anomalies | `results/checks/injections.csv`. Use the validation cutoff for reported recall. |
| Detection | `detection/metrics/kepler_cv_metrics.csv` and `results/pipeline/detection_metrics.csv` |

Figures 1 and 6 come from `presentation/poster_figures.py`. Figure 5 is `sim2real/figures/before_after.pdf`. To reproduce Figures 3 and 4 with the project environment, run `python plot_results.py --project /path/to/project --spectra /path/to/results/ext1/spectra --truth /path/to/train.csv` inside this directory. The last two inputs refer to the full 165-planet export and the 2025 challenge training table, respectively. Figure 3 shows the planet with median rank by median absolute AIRS error and the planet with the highest sum of squared AIRS errors. Both remain in every metric.

Figure 2 uses simulated training planet 3062170297 from the [Ariel Data Challenge 2025](https://www.kaggle.com/competitions/ariel-data-challenge-2025). The left panel is the mean of the first 20 calibrated, cadence-matched FGS1 images. A fourth-root intensity scale makes the faint wings visible. The two gray pixels are masked. The curve shows all 187 background-subtracted aperture fluxes from that visit, divided by the median of the first 20 time bins. The minimum is 97.6% at 3.34 hours. The observed dip is separate from the fitted transit depth and the test error.

The figure is embedded as `figures/transit.pdf`. To regenerate it from the full notebook's saved curve, run `python plot_transit.py /path/to/curves/3062170297.npz` in the report folder. The raw frames and curve archive are not required to build the PDF.

The Ariel test is a fixed split of the 1,100 labeled simulations. No leaderboard or hidden test score is claimed. The paper uses the Kaggle GPU run throughout. The local CPU rerun is a separate backup. Do not combine their predictions or silently change the selected run.
