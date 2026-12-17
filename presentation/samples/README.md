# Sample pictures for the presentation

Make them again with `python -m presentation.make_samples`. The examples are picked by fixed rules and not by hand, so some of them show mistakes.

| Picture | Caption | Where the numbers come from |
|---|---|---|
| `detection_planets_and_false_positives.png` | Three confirmed planets and three false positives side by side. The detection only score misses one real planet (TOI 5993.01, score 0.44). | TESS table in `detection/data/`, scores in `detection/metrics/tess_heldout_scores.csv` and `results/pipeline/tess_detection_only_scores.csv`. The values are in `detection_samples.csv` |
| `spectrum_WASP-39_b.png` | A real spectrum, its images and the predicted gases. The temperature is wrong: 705 K predicted, 1166 K known. | NASA spectrum in `data/shared/`, card in `results/pipeline/cards/` |
| `spectrum_HD_189733_b.png` | The same for a planet with half of the bins. Grey means no data. The temperature is wrong: 596 K predicted, 1209 K known. | same |
| `spectrum_HD_209458_b.png` | The same for a third planet. The temperature is wrong: 556 K predicted, 1459 K known. | same |
| `spectrum_simulated_planet.png` | A simulated planet where we know the answer. The model gets carbon dioxide and methane right. Water and ammonia are guessed too high, because so little of them cannot be seen. | test planet in `data/shared/`, prediction in `results/ext2/test_predictions.npz` |
| `pipeline_card_WASP-39_b.png` | One planet through the whole pipeline: planet score, spectrum, gases and oddness. The oddness score flags it as odd. | `results/pipeline/cards/WASP-39_b.json` |

## Good to know

* **Scores.** Every planet score here is held out, which means that the model never saw that signal in training.
* **How the six signals were picked.** The planets sit at the 10th, 50th and 90th percentile of the detection only score. Each false positive has the middle score of its kind. The kind comes from the comments in the TESS table. Only 8 signals are clearly marked as instrument noise, so that group is small.
* **How often the scores are wrong.** With a limit of 0.5, the detection only score misses 11.9 percent of the planets and calls 13.6 percent of the false positives a planet. For the original score it is 3.6 and 4.6 percent, but that one can see follow up work.
* **Single features do not decide.** The dashed lines show that planets and false positives overlap a lot. The model needs all the features together.
* **The gases of real planets are examples.** Nobody knows the true amounts. The model was trained on simulated spectra and does not work well on real ones yet.
* **The images.** The ViT uses the two Gramian images. The best model is the CNN, which reads the plain spectrum. The predicted gases in these pictures come from the CNN.
* **The simulated planet** is the one with the middle error over all 13,142 test spectra, so it is a typical case.
