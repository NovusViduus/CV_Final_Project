# Model card: composition CNN

| | |
|---|---|
| What it does | Predicts five gases and the temperature from a transit spectrum, each with an error bar |
| File | `ext2_composition/runs/best` (2 MB) |
| Type | 1D CNN with about 512,000 weights |
| Input | 52 wavelength bins with depth, noise and a mask. Star and planet facts are optional |
| Output | Mean and 1 sigma for each target. Gases are log10 of the amount |
| Training data | 64,481 simulated spectra from the ABC database, split by star system |
| Training time | about 15 minutes on a laptop |
| Seed | 0 |

## How it was trained

Every time the model sees a spectrum it gets fresh noise, some blocks of bins are hidden, and some star and planet facts are removed. One in five spectra shows only the bins that Extension 1 can fill. This teaches the model to work with holes. The best model was picked with the validation planets, by its loss on the five gases.

## How good it is

On 13,142 simulated test spectra:

| | Water | Carbon dioxide | Carbon monoxide | Methane | Ammonia |
|---|---|---|---|---|---|
| R² | 0.88 | 0.94 | 0.64 | 0.94 | 0.82 |
| Typical error (log10) | 0.60 | 0.35 | 0.52 | 0.44 | 0.61 |

With the holes of real telescopes and no star or planet facts, R² falls to 0.84, 0.79, 0.35, 0.87 and 0.75.

## Known limits

* **Real spectra do not work yet.** The model only saw simulated planets. On 27 real planets the middle temperature error is 387 K, and only 2 are inside their 68 percent bar. Please treat the gases of real planets as examples and not as measurements.
* **Carbon monoxide is hard.** Its main band shares a region with carbon dioxide and few bins cover it.
* **Small amounts cannot be seen.** Water and ammonia below about −7 and carbon monoxide below about −5 look the same as none at all.
* **One strong gas hides the others.** With a lot of methane, the water error almost doubles.
* **The temperature error bar is too small** when the star and planet facts are given. Only 55 percent of the test planets are inside the 68 percent bar. The temperature is also mostly given away by those facts.
* **Range.** The training planets have 101 to 5476 K, and only 5 percent are cooler than 393 K. Gas amounts outside the simulated range cannot be predicted: log10 from −9 to −3 for water and methane, −9 to −4 for carbon dioxide and ammonia, and −6 to −3 for carbon monoxide.
* **At least 5 bins are needed,** and we only use spectra that fill half of the 52 bins.

## Do not use it for

Claims about the air of a real planet, or anything about life on a planet.
