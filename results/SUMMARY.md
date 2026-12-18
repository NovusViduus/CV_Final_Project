# Results in one place

See [the run commands](../README.md) and [the composition training guide](../ext2_composition/README.md).

## Extension 2: five gases from a spectrum

The best model is the 1D CNN. We picked it with the validation planets, by its loss on the five gases. After that we scored the 13,142 test spectra one time. `results/ext2/test_run.json` records when.

R² on the test planets. 1 is perfect, 0 is no better than always guessing the mean.

| Model | Water | Carbon dioxide | Carbon monoxide | Methane | Ammonia |
|---|---|---|---|---|---|
| **1D CNN, final** | **0.88** | **0.94** | **0.64** | **0.94** | **0.82** |
| 1D CNN, first version | 0.88 | 0.94 | 0.62 | 0.93 | 0.81 |
| ViT, final | 0.87 | 0.93 | 0.55 | 0.93 | 0.79 |
| ViT, first version | 0.86 | 0.92 | 0.50 | 0.92 | 0.78 |
| Small MLP | 0.87 | 0.93 | 0.60 | 0.93 | 0.79 |
| Always guess the mean | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Typical error (RMSE) of the final CNN in log10 units, where 1 means a factor of ten:

| | Water | Carbon dioxide | Carbon monoxide | Methane | Ammonia |
|---|---|---|---|---|---|
| RMSE | 0.60 | 0.35 | 0.52 | 0.44 | 0.61 |
| Truth inside the 68 percent bar | 70% | 71% | 68% | 71% | 70% |
| Truth inside the 95 percent bar | 97% | 97% | 97% | 97% | 97% |

The nominal 68% intervals covered 68% to 71% of simulated gas values.

### Temperature

The temperature in the ABC data is the equilibrium temperature, which follows from the star and the orbit, so the star and planet facts give most of it away. That is why we report it twice and do not count it as a main result.

| Input of the final CNN | RMSE | R² | Truth inside the 68 percent bar |
|---|---|---|---|
| Spectrum plus star and planet facts | 76 K | 0.986 | 55% |
| Spectrum only | 149 K | 0.945 | 70% |

With the facts, the error bar of the temperature is too small.

### What each change did

Validation planets only. The loss is for the five gases, and lower is better. "Extension 1 bins" means that the model sees only the 34 bins that the Ariel frames fill.

| Model | Loss | Mean R² | Mean R², Extension 1 bins |
|---|---|---|---|
| Small MLP | −0.657 | 0.826 | 0.549 |
| CNN, first version | −0.763 | 0.837 | 0.599 |
| + spectrum over noise | −0.838 | 0.841 | 0.598 |
| + Extension 1 bins in training | −0.831 | 0.841 | 0.649 |
| **+ longer training (final)** | **−0.870** | **0.844** | **0.654** |
| Final, without star and planet facts | −0.796 | 0.837 | 0.646 |
| Final, only the shape of the spectrum | −0.732 | 0.832 | 0.628 |
| ViT, first version | −0.560 | 0.797 | 0.388 |
| + best image version | −0.630 | 0.817 | 0.496 |
| + spectrum over noise + Extension 1 bins (final) | −0.659 | 0.815 | 0.618 |

If we also count the temperature in the loss, the CNN in the third row wins (−1.172 against −1.145). We went with the gases because they are our main result. The final CNN is better on each of the five.

## Stage 1: is it a planet?

The Kepler ensemble reaches an AUC of 0.9770 and an F1 of 0.8599 in 5 fold cross validation. See `detection/README.md`.

The TESS table has columns that people fill in after they study a planet. So the cards show two scores.

| TESS version | Features | AUC | F1 |
|---|---|---|---|
| Original | 65 | 0.9938 | 0.9584 |
| Without follow up counts and flags | 53 | 0.9550 | 0.8866 |
| **Detection only, used on the cards** | **47** | **0.9455** | **0.8722** |
| Also without 18 more columns | 29 | 0.9266 | 0.8590 |

The original score is higher because it can see how much work people already put into a target, and known planets get more work. The detection only score is made without follow up columns.

### A known limit of the detection only score

These 18 columns stay in the 47 features, although later data may have improved them. 83 percent of the labelled rows were updated more than 30 days after the first alert.

| Columns | Why they may carry later knowledge |
|---|---|
| Errors on duration, depth (two columns), radius and TESS magnitude | they can shrink when more data arrives |
| Errors on star distance, temperature, gravity, radius and mass | they can shrink when the star is studied again |
| Planet SNR and its log | they grow with more TESS data |
| Depth over SNR and depth times SNR | they are made from Planet SNR |
| Depth, duration and radius over their errors | they grow when the errors shrink |
| Planet number | it rises when more planets are found around the star |

## Case studies

The four cards below show the original predictions. The archive provides a temperature check. It has no reference abundances for the five gases.

| Planet | Planet score | Detection only | Predicted temperature | Known temperature | Oddness (flag above 5.92) |
|---|---|---|---|---|---|
| WASP-39 b | 0.977 | 0.843 | 705 ± 126 K | 1166 K | 8.26, odd |
| K2-18 b | 0.932 | 0.908 | 1522 ± 138 K | 284 K | 5.20, normal |
| HD 189733 b | 0.949 | 0.939 | 596 ± 259 K | 1209 K | 4.20, normal |
| HD 209458 b | 0.973 | 0.864 | 556 ± 280 K | 1459 K | 3.95, normal |

The same four estimates after correction were 716 K, 1,504 K, 614 K and 563 K, respectively. The anomaly detector always sees the original spectrum.

## What changed after correction?

We used the same spectrum and planet information on both passes. [The temperature check](checks/temperatures.csv) includes 27 planets with catalog temperatures and at least half the bins observed. It includes training hosts. The median absolute error went from 386.6 K to 391.5 K. Thirteen estimates got closer and fourteen got worse. Only 2 of 27 catalog values fell within one predicted standard deviation on either pass.

The temperature check keeps the first record when two spectra cover the same number of bins, following the original analysis. Cards break ties using the smaller median uncertainty. This explains why the two tables can give different values for the same planet.

[The held-out JWST comparison](ext3/jwst_comparison.csv) uses 17 spectra of seven planets. Fifteen are from TRAPPIST-1. The median absolute change in predicted temperature was 7.66 K. This comparison measures how much the predictions moved. It cannot establish gas accuracy.

On 13,757 validation simulations the correction reduced mean absolute reconstruction error from 97.65 to 85.39 parts per million. In the default [matching experiment](../sim2real/README.md), the learned encoder improved first-choice matches on simulated spectra from 44.9% to 62.6%. Raw shapes did better on the JWST archive, matching 25 of 33 queries compared with 20 of 33 for the encoder. All correct matches came from the same publication as the query.

## Unusual spectra

We added one of four changes to 3,848 of 7,695 test spectra with feature signal-to-noise of at least 3. [The saved detector](checks/injections.csv) had ROC AUC 0.968. At the validation threshold of 5.92 it caught 34.2% of the changes and flagged 0.83% of unchanged spectra. A flag on an archive spectrum tells us which observation to inspect.

## Ariel Data Challenge 2025

We processed all 1,100 labeled simulations. The fixed split held out 165 planets for validation and 165 for testing. Of the 770 assigned to training, 760 passed the preset fit filter. The ten excluded training fits include the grazing transit. No validation or test planet was removed.

The first pass saved 1,099 spectra. We recovered the remaining one by starting the transit fit with a planet radius large enough for the orbit to cross the edge of the star. We verified that the other 1,099 initial values were unchanged. The reference spectrum was never used to choose that radius.

Validation selected the plain transit fit as input to three principal components. We trained five CNNs. The selected method was **PCA and CNN**. The table shows results from the private Kaggle GPU run on our held-out split of the labeled data. There was no leaderboard submission.

| Method | FGS1 median absolute error (ppm) | AIRS median absolute error (ppm) | AIRS RMSE (ppm) | AIRS coverage within one predicted standard deviation |
|---|---:|---:|---:|---:|
| Plain fit | 389.0 | 508.6 | 2723.4 | 87.6% |
| Jitter correction | 478.4 | 632.4 | 3255.5 | 87.0% |
| PCA | 340.3 | 382.7 | 2497.4 | 84.8% |
| PCA and CNN | 293.4 | 271.6 | 2633.5 | 65.6% |

The CNN reduced median absolute AIRS error by 46.6% relative to the plain fit. Its RMSE was higher than PCA alone. One planet accounted for 88.3% of the CNN’s total squared infrared error. We kept it in the test set. See `ext1_ariel/verify_results.py` for the calculation.

All 165 test spectra passed through the composition and anomaly models. This checks the connection between stages. The Ariel labels are transit depths and cannot verify predicted gas abundances.

## Local detector simulation

We ran the full extraction code on 40 locally generated planets with the same file structure as the Ariel challenge. We used 28 for training, six for validation and six for testing. The [scores](ariel_simulation/metrics.csv) measure recovery of the known synthetic depths. They do not measure accuracy on the Kaggle dataset.

| Fit | Median absolute error, AIRS (ppm) | Median absolute error, FGS1 (ppm) |
|---|---:|---:|
| Plain transit fit | 1500.7 | 497.3 |
| Fit with jitter correction | 1651.6 | 465.0 |
| PCA on the plain fit | 86.1 | 177.7 |
| PCA with CNN correction | 87.8 | 176.5 |

Validation selected the plain fit as the input for three principal components and the CNN as the final estimator. PCA alone had slightly lower AIRS error on the test set. The nominal 68% interval of the CNN covered only 45.7% of the test AIRS depths. The simulation uses the same transit function as the fit, so this is a controlled check of the implementation. No gas abundance labels were simulated.

The six exported spectra all filled 34 bins. The composition and anomaly models ran on each. The main bands of CO and CO2 fall outside this wavelength range, so the cards omit those estimates. The JWST correction is only for archive spectra.
