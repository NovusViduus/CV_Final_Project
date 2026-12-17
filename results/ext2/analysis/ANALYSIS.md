# What we learned about the data and the models

All choices here were made with the training and validation planets. The test planets were not used to choose anything.

## 1. The data

* The amounts of the five gases are random and do not depend on each other. No two targets have a correlation above 0.01.
* The star and planet facts say nothing about the gases (R² is 0). They do give away a lot of the temperature (R² 0.62), and nearly all of it if you add the distance to the star (0.99). That is why the distance is not an input.
* The bins below 1.95 micron are the clearest, with a signal 8 to 22 times the noise. Above that it is about 1 to 5 times. The last bin at 7.28 micron has more noise than signal.
* Real spectra are full of holes. The middle one fills only 8 percent of the bins, and 54 of 1006 fill at least half.

See `figures/fig_ext2_bins.png`.

## 2. Which wavelengths matter

We shuffled one bin at a time between planets and looked at how much worse the CNN got.

| Gas | Most important bin | Does the gas absorb there? |
|---|---|---|
| Water | 1.41 micron | yes |
| Carbon dioxide | 4.31 micron | yes, this one bin matters far more than any other |
| Carbon monoxide | 4.60 micron | yes |
| Methane | 0.70 micron, then 3.37 and 3.30 | the second and third are its main band |
| Ammonia | 1.55 micron | yes |

So the CNN looks at the right places. The short wavelength bin for methane is probably used as a reference level for the rest of the spectrum.

The ViT is less clear. Its Grad CAM map is above average on the bands of water, carbon dioxide and carbon monoxide, but not on those of methane and ammonia. It also points to the region around 5 micron for almost every gas.

See `figures/fig_ext2_importance.png`.

## 3. Extra inputs

We tried eight sets of extra inputs with the CNN and two random seeds. Only one helped clearly: the spectrum divided by its noise (loss on the gases −0.715 against −0.670). It tells the model which bins to trust. Band depths, ratios, slopes and differences did not help, so the CNN already finds those by itself. Using everything at once was worse than using the one good input.

## 4. Spectra as images

We tried ten image versions with the same ViT, on half of the training data. The best one is the Gramian summation field together with the Gramian difference field (loss −0.313). Our first choice, the summation field with the Markov transition field, was much worse (−0.147). The Markov field throws away too much detail.

Even the best image does not beat the plain spectrum. On the test planets the CNN is better than the ViT for all five gases, and even a small MLP with a tenth of the size is about as good as the ViT. A spectrum is already an ordered list of numbers. Turning it into an image adds no new information and makes the problem bigger.

See `figures/fig_ext2_screens.png` and `figures/fig_ext2_images.png`.

## 5. How little gas can we see?

"Seen" is where the prediction starts to rise. "Measured" is where both the error and the error bar stay below 0.5, a factor of three. The numbers are log10 amounts.

| Gas | Seen above | Measured above |
|---|---|---|
| Carbon dioxide | −8 | −8 |
| Methane | −7.5 | −7 |
| Water | −7 | −5 |
| Ammonia | −7 | −5.5 |
| Carbon monoxide | −5 | never, over all planets together |

Below these levels the model gives a low guess with a wide error bar, which is the right thing to do.

A bigger signal does not make every gas easier. Big features mostly come from one strong gas, and that gas hides the others. With little methane the water error is 0.45. With a lot of methane it is 0.88.

See `figures/fig_ext2_detectability.png` and `figures/fig_ext2_snr.png`.

## 6. Spectra from Extension 1

The Ariel frames fill 34 of the 52 bins. They miss the main bands of carbon dioxide and carbon monoxide. We hid the same bins on the validation planets.

| R² | Water | Carbon dioxide | Carbon monoxide | Methane | Ammonia |
|---|---|---|---|---|---|
| First CNN | 0.72 | 0.61 | 0.10 | 0.91 | 0.66 |
| Final CNN, which saw these bins in training | 0.77 | 0.65 | 0.17 | 0.93 | 0.75 |

Methane, water and ammonia work. Carbon dioxide is a weak hint. Carbon monoxide cannot be measured.

## 7. Real spectra

On 27 real planets the middle temperature error is 387 K, and only 2 are inside their 68 percent bar. The worst is HAT-P-14 b, where the model says 7870 K and the known value is 1624 K. On simulated planets with the same kind of holes the model does far better, so the holes alone do not explain it. Real spectra probably differ from the simulated ones in other ways too, for example through clouds or offsets between instruments. We have not tested which of these matters most.

## Things that went wrong on the way

* The first try of the final CNN stopped at epoch 62 of 80, because the validation loss had not improved for ten epochs. That was too early (loss −1.142 over all targets, worse than the shorter runs). We trained it again with the full schedule.
* Two runs in the screens hit the time limit, at least one of them because the laptop was asleep. We ran both again, and the time limit now ignores sleep.
