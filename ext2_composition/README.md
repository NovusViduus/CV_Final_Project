# Extension 2: what is the air of a planet made of?

This part reads a transit spectrum and predicts how much water, carbon dioxide, carbon monoxide, methane and ammonia there is, plus the temperature. Every prediction comes with an error bar. The five gases are the main result.

## Use the trained model

```python
from spectra_loader import load_real
from ext2_composition.predict import CompositionModel

real = load_real("data/shared")
good = real.coverage >= 0.5
model = CompositionModel.load("ext2_composition/runs/best")
out = model.predict(real.depth[good], real.err[good], real.mask[good])
out["mean"], out["sigma"]
```

* `depth` and `err` have the shape (N, 52) and are fractions, not percent or ppm.
* `mask` is True where a bin was observed. You can leave it out and put NaN in the empty bins.
* `aux` is optional: a table with star and planet facts in SI units. `pipeline.run.planet_aux` makes it from the NASA table.
* Gases are log10 of the amount, so one unit means ten times more gas.
* The bins run from long to short wavelength. Use the `wl` array that comes with the data.

## Run every step

Run these from the repo root, in this order.

| Step | Command |
|---|---|
| Install | `pip install -r requirements.txt` |
| Look at the data | `python -m ext2_composition.analysis.know_data` |
| Try extra inputs | `python -m ext2_composition.analysis.screen features` |
| Try image versions | `python -m ext2_composition.analysis.screen images` |
| Train every model | `sh ext2_composition/train_all.sh` |
| Compare them on val | `python -m ext2_composition.analysis.ablation` |
| Pick the best on val | `python -m ext2_composition.evaluate --choose-only` |
| Which wavelengths matter | `python -m ext2_composition.analysis.importance --cnn cnn_v2 --vit vit_v2` |
| Smallest amounts we can see | `python -m ext2_composition.analysis.detectability` |
| Test with the bins of Extension 1 | `python -m ext2_composition.analysis.ariel_mask --run best` |
| Score the test set, one time | `python -m ext2_composition.evaluate` |
| Make the planet cards | `python -m pipeline.run` |
| Make every figure | `python make_figures.py` |
| Run the tests | `pytest` |

The test set was already scored, so the test step stops and says so. Add `--again` if you want to repeat the same numbers.

## The files

| File | What it does |
|---|---|
| `data.py` | adds noise, hides bins, normalises, builds the inputs |
| `features.py` | hand made inputs such as the spectrum over its noise |
| `images.py` | six ways to turn a spectrum into an image |
| `models.py` | the MLP, the CNN and the ViT |
| `train.py` | trains one model |
| `evaluate.py` | picks the best model on val and scores the test set |
| `predict.py` | the class your code should use |
| `analysis/` | the deeper look at the data and the models |

The results are in `results/SUMMARY.md`. What the model can and cannot do is in `MODEL_CARD.md`.
