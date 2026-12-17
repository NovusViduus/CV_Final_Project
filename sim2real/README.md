# Extension 3 · From simulated spectra to JWST

**Graeme Huntley** with Shreya Sundaram, Jayasimha Shivanna and Wenqi Hao · CS 5330

The team studies exoplanets from transit detection through spectrum extraction, atmospheric composition and anomaly detection. This extension asks whether a generator can make simulated transmission spectra resemble real JWST measurements while keeping enough information to recognize the source spectrum.

## Run from the repository root

Use Python 3.11 or newer. On macOS or Linux, run the following once.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r sim2real/requirements.txt
```

```bash
bash sim2real/run.sh --test
bash sim2real/run.sh --checkpoint sim2real/reference/transfer.pt --out results/replay
bash sim2real/run.sh
```

The commands run the tests, reproduce the plots with saved weights, then train from scratch. The script prefers `spectra_loader.py` and `data/shared/` at the root. Until Wenqi's branch lands, a full clone of [the team repo](https://github.com/NovusViduus/CV_Final_Project) can use the pinned [shared data snapshot](https://github.com/NovusViduus/CV_Final_Project/tree/5c0b022b0107717442d14536200597af325c75db). The script extracts only the loader and data to an ignored folder from local Git history. If the commit is missing, fetch it with `git fetch origin wenqi`.

For a code-only ZIP, put the contents of [Wenqi's shared data download](https://drive.google.com/file/d/10g34rHGeyVKhKCJ4zbzGENvj1QTLTzPC/view?usp=sharing) in `data/shared/` next to the included root loader. The required files are `abc_train.npz`, `nasa_transmission_binned.npz` and `nasa_transmission_meta.csv`. With the loader at the root, `python -m sim2real` also works on Windows. The tests require the loader but use synthetic arrays.

## What to show

![ABC before and after transfer, with an unpaired JWST reference](figures/before_after.png)

The top traces show the same ABC simulation before and after refinement. The lower trace is an unrelated measurement of TRAPPIST-1 e. Only its wavelength coverage is shared. All curves are standardized separately. The first simulated draw under the widest test mask was selected without using model scores. Exact record IDs are in [the run log](reference/metrics-5330.json).

![Roughness and matching on the held-out data](figures/diagnostics.png)

The plots use the default seed, 5330. Vector copies are available for [the paper](figures/before_after.pdf) and [the results slide](figures/diagnostics.pdf). The table includes two further training seeds with identical evaluation draws.

| Held-out diagnostic | [5330](reference/metrics-5330.json) | [5331](reference/metrics-5331.json) | [5332](reference/metrics-5332.json) |
|---|---:|---:|---:|
| Distance to JWST roughness, clean ABC | 0.314 | 0.314 | 0.314 |
| Distance, ABC plus Ariel noise | 0.113 | 0.113 | 0.113 |
| Distance, GAN | 0.072 | 0.118 | 0.222 |
| Cosine similarity of GAN output to clean input | 0.816 | 0.775 | 0.885 |
| ABC top-1, raw shape | 44.9% | 42.5% | 45.3% |
| ABC top-1, encoder | 62.6% | 65.6% | 63.3% |
| ABC top-1, combined | 62.2% | 63.5% | 63.2% |
| JWST archive, raw shape | 25/33 | 25/33 | 25/33 |
| JWST archive, encoder | 20/33 | 21/33 | 24/33 |
| JWST archive, combined | 22/33 | 22/33 | 24/33 |

- **Roughness** is the root mean square change between adjacent measured bins of a standardized spectrum. Gaps are skipped. The 1-Wasserstein distance compares this statistic's distribution against 42 JWST spectra, with lower values closer. The uneven wavelength grid makes this a bin-level statistic. The GAN beat ordinary noise in one of three runs. Agreement on roughness alone cannot establish physical realism.
- **ABC retrieval** matches a noise-augmented simulation to its GAN counterpart among 32 simulations with identical coverage. There are 1,344 queries in 42 groups. Chance is 3.125%. Each training seed produces a different gallery. Raw and learned cosine scores use the same gallery within a run. Combined averages both scores.
- **JWST retrieval** ranks other archive records by cosine similarity, restandardizing each pair on at least eight common bins. Each query needs both a same-planet candidate and a distractor. There are 17–39 candidates per query, averaging 13.4% chance of a correct random choice. Only 33 queries from nine planets around five stars qualify. All correct matches came from the same publication as the query, potentially including alternate reductions. Only three queries have an eligible positive from another paper. This measures archive matching. Independent observations and chemical accuracy remain unverified.
- **Label preservation** uses a separate ridge regression on frozen embeddings of noisy ABC training rows. [Mean absolute errors](reference/abc_mae.csv) cover all 13,126 valid ABC test simulations under randomly drawn test masks. Errors use kelvin or the corresponding log abundance units. The noisy and GAN columns use the same rows, masks and regression. The training mean gives a constant baseline. Real JWST rows have no composition labels here.

## Reproducibility

1. `data.py` uses Wenqi's ABC split by star. Of 91,392 rows, 76 fail the physical depth check. We require finite fractions between 0 and 1, nonconstant spectra and positive uncertainties. Of 276 archive rows with JWST in the facility name, 217 have at least eight measured bins with finite depths and positive finite errors. This cutoff retains coverage of every wavelength somewhere in training. The shared hash split uses the normalized host name without its planet suffix.

   | Split | ABC rows | JWST rows | JWST hosts |
   |---|---:|---:|---:|
   | Train | 64,433 | 147 | 37 |
   | Validation | 13,757 | 28 | 6 |
   | Test | 13,126 | 42 | 10 |

2. `train.py` samples 32 distinct real hosts and 32 unpaired ABC spectra at each of 1,000 steps. The generator adds a convolutional residual from the clean shape, mask and Gaussian noise. Both discriminator inputs share the same coverage. The loss combines non-saturating adversarial loss and 0.25 times mean absolute change on observed bins. The design adapts the [SimGAN refiner](https://openaccess.thecvf.com/content_cvpr_2017/papers/Shrivastava_Learning_From_Simulated_CVPR_2017_paper.pdf) to one dimension.
3. The encoder minimizes two symmetric cross-view contrastive losses at temperature 0.1, inspired by [SimCLR](https://proceedings.mlr.press/v119/chen20j.html). Each synthetic pair uses a GAN view and an independent draw of the quoted Ariel noise. The whole candidate batch shares a mask. Real pairs use two independent Gaussian perturbations at half the quoted bin uncertainty. No real chemical labels enter training. Missing bins can still influence real embeddings through their coverage pattern.
4. Adam uses learning rates 0.0005 for the generator and 0.001 for both other networks, with betas (0.5, 0.999). Evaluation uses seeds 5331, 5332 and 5333 respectively for validation, test and the label probe. Repeat with `bash sim2real/run.sh --seed 5331 --out results/run-5331` and substitute 5332 for the third run. Keep the evaluation seed fixed. The reference used Python 3.14.7, PyTorch 2.11.0 on CPU, NumPy 2.4.4, SciPy 1.17.1, pandas 3.0.2, scikit-learn 1.8.0 and Matplotlib 3.11.2. Training can vary by platform.

## Team integration

Training writes `results/sim2real/` with weights, loss history, split membership, scores, matches, plots, example values and an input file for the composition model. Keep the shared 52-bin order, which runs from long to short wavelength. Missing physical depths and errors are NaN.

```python
import numpy as np
from sim2real import SimToReal

model = SimToReal.load("sim2real/reference/transfer.pt")
with np.load("results/sim2real/jwst_test.npz") as real:
    np.testing.assert_allclose(real["wl"], model.wl)
    features = model.embed(real["depth"], real["mask"])  # 42 x 32
    np.testing.assert_allclose(features, real["embedding"], atol=1e-5)
```

For simulations, `model.refine(abc_depth, mask, seed=5330)` returns standardized shapes with NaN gaps. Keep these separate from physical depths. Training uses the generator only in the simulation-to-JWST direction.

### Shreya's pipeline

The root module `ext3_domain.adapt(depth, err, mask)` implements [the team interface](../pipeline/INTERFACES.md). It takes three arrays of shape (N, 52) and returns adapted depth fractions. The pipeline calls the same composition model twice, with the original errors, coverage and planet metadata. The input arrays are never modified.

The forward GAN was trained to change simulated shapes. For real inputs, a separate ridge regression estimates a correction toward ABC. To fit it, `sim2real/calibrate.py` uses paired clean and GAN-styled ABC training spectra with training JWST masks. Each wavelength has a separate fit (penalty 10) on observed rows using the styled shape, coverage mask, frozen contrastive embedding and a constant. The adjustment is recentered and scaled to preserve each spectrum's mean and limit every change to one quoted bin error. Gaps stay gaps. Flat rows and rows with fewer than eight usable bins pass through unchanged.

On the 13,757 ABC validation rows with validation masks, mean absolute reconstruction error across measured bins went from 97.65 to 85.39 ppm. This checks reconstruction of simulated inputs only. To reproduce the fit with the shared loader and data at the repository root, run `python -m sim2real.calibrate`. This writes a comparison copy to `results/ext3/inverse.npz`. Inference uses the fitted copy in `sim2real/reference/`.

The team pipeline, composition weights and figure script come from [Shreya's work in progress](https://github.com/NovusViduus/CV_Final_Project/pull/2). With both extensions present in the same checkout, run the following from the root.

```bash
python -m sim2real.team
python -m pipeline.run
python make_figures.py ext3
```

- `results/ext3/metrics.csv` contains top-1 percentages from the default retrieval experiment in the team's four-column format. The two tasks have different candidate sets. See the diagnostics above.
- `results/ext3/jwst_comparison.csv` stores before/after means and model uncertainties for the 17 held-out JWST spectra meeting the pipeline's 26-bin cutoff. These are seven planets around three stars, including 15 records from TRAPPIST-1. The preliminary CNN at commit `5e6730f` produced finite outputs in both passes. These are examples of prediction changes. This archive provides no verified gas abundances for judging accuracy.
- The four illustrative case studies include training hosts. Inspect the `composition` and `extension_3` fields in each JSON card for the two sets of estimates. The text cards display the original estimates and an adaptation status.
- The separate `--predictor` option on the original training CLI accepts a custom function returning a DataFrame of means. Use the team commands above to capture both means and uncertainties.

**Data credits.** [ABC Level 2](https://zenodo.org/records/6770103) by Changeat and Yip, CC BY 4.0, and the [NASA Exoplanet Archive Atmospheric Spectroscopy Table](https://doi.org/10.26133/NEA36), prepared by Wenqi Hao on 14 December 2026. See the team's loader for rebuild instructions.
