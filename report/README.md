# CS 5330 report files

Write the paper in `main.tex`. This folder works on its own in Overleaf. Select `main.tex` as the main document and use pdfLaTeX. The plots, editable tables and bibliography are included. `results.tex` builds a separate one-page reference sheet for the team.

For a local build with TeX Live and IEEEtran, run these commands in this folder.

```bash
latexmk -pdf -halt-on-error -outdir=build main.tex
latexmk -pdf -halt-on-error -outdir=build results.tex
```

## What to write

- Keep the abstract within 200 words and the whole paper within eight pages, including figures and references.
- Introduce the transit task and explain how spectra become images. Each person writes the methods and results for their part. Describe the split by star system only once.
- Give the data source, units, masks and comparison groups for each experiment. Use the 1,100 labeled Ariel simulations for the extraction results. Our test set contains 165 planets. The distinct 40-planet local simulation is only a code check. The 34-bin ABC experiment tests wavelength coverage. None of these is a competition leaderboard score.
- Explain what the results support and what remains uncertain. The four planet examples use the smallest median error to break coverage ties. The 27-planet temperature comparison uses the first observation in archive order. The 17 held-out JWST observations are a third group.
- Check every caption, number and name. Use your own prose throughout. Replace the preview command `\nocite` with citations to papers you actually discuss.

## Papers to read

| BibTeX key | Published paper | What to compare with our work |
|---|---|---|
| `abc` | [Changeat and Yip, RAS Techniques and Instruments, 2023](https://doi.org/10.1093/rasti/rzad001) | The ABC generation process, simulated labels and quoted uncertainties. |
| `yip2021` | [Yip et al., The Astronomical Journal, 2021](https://doi.org/10.3847/1538-3881/ac1744) | Their wavelength sensitivity analysis and our bin permutation experiment. |
| `simgan` | [Shrivastava et al., CVPR, 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Shrivastava_Learning_From_Simulated_CVPR_2017_paper.pdf) | How the refiner stays close to its input. Our generator works on one-dimensional spectra. The reverse correction is a separate regression. |
| `simclr` | [Chen et al., ICML, 2020](https://proceedings.mlr.press/v119/chen20j.html) | How to construct positive pairs for contrastive learning. Which changes to a spectrum should preserve its identity? |
| `roman2026` | [Roman et al., The Astrophysical Journal, 2026](https://doi.org/10.3847/1538-4357/ae8f49) | Their carbon dioxide criterion differs from our four artificial perturbations. The tasks have different definitions of an anomaly. |

Cite and discuss at least three peer-reviewed papers. The numerical results in the tables come from the team project. A performance comparison with another study needs compatible data, splits and metrics.

## Table and figure sources

| Item | Source in the project |
|---|---|
| Detector extraction | `results/ext1/metrics.csv` and `ext1_ariel/ext1_full.ipynb` |
| Gas estimates | `results/checks/gas_r2.csv` and `results/ext2/metrics.csv` |
| Simulated coverage | `results/ext2/analysis/ariel_mask_cnn_v2.csv` |
| Matching | `sim2real/reference/metrics-5330.json` through `metrics-5332.json` |
| Correction | `python -m sim2real.calibrate` and `results/checks/temperatures.csv` |
| JWST predictions | `results/ext3/jwst_comparison.csv` |
| Anomalies | `results/checks/injections.csv` |
| Spectrum and temperature plots | `python -m presentation.poster_figures` |
| Detection | `detection/metrics/kepler_cv_metrics.csv` and `results/pipeline/detection_metrics.csv` |

Before submission, use the December check-in paragraph in the project README. Add any demo video URL. Submit the team’s final paper, code and README and select all four authors in Gradescope. Exclude datasets, videos and the old project archive.
