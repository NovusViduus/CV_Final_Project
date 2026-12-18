# Extension 3 · Testing simulated spectra against JWST observations

**Graeme Huntley · CS 5330 · December 17, 2026**

I wanted to see if a model could recognize the same planet after I changed what its spectrum looked like. It worked on the simulations. On the telescope data I got more matches by comparing the spectra directly.

The temperature check was the most useful part for me. The model put K2-18 b at 1,522 K. After I corrected the spectrum it came down to 1,504 K. The catalog value is 284 K. The correction moved the estimate in the right direction by 18 K and still missed by 1,220 K.

## Can I pick out the same spectrum twice?

I made two versions of each Atmospheric Big Challenge (ABC) spectrum. One got a draw of the quoted Ariel noise. The other went through a generator trained on the shapes of James Webb Space Telescope (JWST) spectra. For each noisy spectrum I had to find its counterpart in a group of 32. All 32 had the same missing wavelengths, so the gaps alone couldn’t give away the answer.

I tried the same idea on the archive by looking for another record of the same planet. For each pair I kept only the bins both records covered, with a minimum of eight. The raw score compares the standardized spectra by cosine similarity. The encoder compares 32 learned features instead. The combined score averages the two.

| First choice correct | [Seed 5330](../../sim2real/reference/metrics-5330.json) | [Seed 5331](../../sim2real/reference/metrics-5331.json) | [Seed 5332](../../sim2real/reference/metrics-5332.json) |
|---|---:|---:|---:|
| ABC, raw spectrum | 44.9% | 42.5% | 45.3% |
| ABC, encoder | 62.6% | 65.6% | 63.3% |
| ABC, combined | 62.2% | 63.5% | 63.2% |
| JWST, raw spectrum | 25/33 | 25/33 | 25/33 |
| JWST, encoder | 20/33 | 21/33 | 24/33 |
| JWST, combined | 22/33 | 22/33 | 24/33 |

There were 1,344 ABC queries per run. The 33 JWST queries came from nine planets around five stars, with 17 to 39 candidates per query. All the correct archive matches came from the same paper as the query. Only three queries even had a possible match from a different paper. I can’t tell how well this would work across independent observations.

## What did the generator change?

![Two versions of ABC simulation 30208 and a separate JWST spectrum of TRAPPIST-1 e](../../sim2real/figures/before_after.png)

The two lines at the top come from the same simulation. The JWST observation underneath supplies the coverage mask. It’s a different planet. I standardized each curve separately.

I measured roughness as the root mean square difference between neighboring observed bins, skipping gaps. I then compared the distribution of that number to the distribution for 42 held-out JWST spectra. Lower Wasserstein distance means a closer match on this one statistic.

| Distance to JWST roughness | 5330 | 5331 | 5332 |
|---|---:|---:|---:|
| Clean simulation | 0.314 | 0.314 | 0.314 |
| Simulation with Ariel noise | 0.113 | 0.113 | 0.113 |
| Simulation after the GAN | 0.072 | 0.118 | 0.222 |

The GAN beat ordinary noise once in three runs. I also checked whether I could still read the labels from the learned features. On 13,126 test simulations, a fixed ridge regression gave a mean absolute temperature error of 343.5 K with noise and 349.1 K after the GAN. The [five gas errors](../../sim2real/reference/abc_mae.csv) barely changed or got worse. This check used a separate regression from the composition CNN.

## Did correcting the spectrum help the composition model?

For the reverse direction, I fit a ridge regression at each wavelength on simulated pairs. It estimated how much of the generator’s change to undo. I kept each spectrum’s mean fixed, left the gaps alone and capped the change in each bin at its quoted one-sigma uncertainty. I ran the same composition CNN twice with the same planet information.

| Check | Before | After |
|---|---:|---:|
| Mean absolute depth error on 13,757 validation simulations | 97.65 ppm | 85.39 ppm |
| Median absolute temperature error on 27 archive planets | 386.6 K | 391.5 K |
| Catalog temperature within one predicted standard deviation | 2/27 | 2/27 |

The [27-planet comparison](../checks/temperatures.csv) includes training hosts. Thirteen estimates got closer and fourteen got worse. The separate [held-out JWST comparison](jwst_comparison.csv) had 17 spectra with at least 26 bins, covering seven planets around three stars. Fifteen spectra came from TRAPPIST-1. The median absolute change in predicted temperature was 7.66 K. We have no reference gas abundances for those observations.

For the [four example cards](../pipeline/cards/), ties in coverage go to the spectrum with the smaller median uncertainty. The 27-planet comparison keeps the first record on a tie, following the original analysis. This explains why some estimates differ for the same planet.

## Reproducing the checks

Run from the repository root after [setup](../../README.md). The first command replays the saved weights. The second refits the reverse correction on training data.

```bash
python -m sim2real --checkpoint sim2real/reference/transfer.pt --out results/replay
python -m sim2real.calibrate
python -m sim2real.team
python -m pipeline.check_results
python -m pipeline.run --planet "K2-18 b"
```

[Method and training settings](../../sim2real/README.md) · [Default retrieval scores](metrics.csv) · [Team results, including the full Ariel detector run](../SUMMARY.md)
