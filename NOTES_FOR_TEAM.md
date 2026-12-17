# Notes for the team

Small things I found while using the shared files. I did not change anyone's files.

## For Wenqi: a small note, not a bug

`feature_snr()` subtracts the noise from the spread of the spectrum. That is right for a spectrum with noise in it. The ABC spectra have no noise, so on them the result is too low. This touches two places: the README line "ABC spectra with feature SNR >= 3: 50.7%" and `ABCData.summary()`.

Your oddball results are fine. Your command uses `--add-noise yes`, and that path measures the signal in the right way.

## For everyone

* The 52 bins run from long to short wavelength. See `pipeline/INTERFACES.md`.
* `planet_temp` in the ABC data is the equilibrium temperature. It follows exactly from the star temperature, the star radius and the planet distance, so a model that gets all three has the answer already.
* The root `.gitignore` skips all zip files. Use `git add -f` if you really want to add one.
* The root README still says that the data is not in the repo and must be downloaded first. It is in the repo now, in `data/shared`, so that step can be skipped. I left the text as it is because it is Wenqi's file.
* The final results are in `results/SUMMARY.md`. The test set was scored one time. Please do not use it to choose anything.
