# Stage 1: is it a planet?

This is our earlier exoplanet detection project. It is the first stage of the team pipeline. It looks at catalog numbers for a transit signal (period, depth, duration, star size and so on) and gives the probability that the signal is a real planet.

## How it works

1. Build 37 features from the Kepler DR24 TCE table: 22 raw columns plus 15 we made, such as depth over signal to noise.
2. Fill gaps with the median and scale every feature.
3. Run five models: Random Forest, Extra Trees, Histogram Gradient Boosting, a deep MLP and an RBF SVM.
4. A logistic regression combines the five answers into one probability.

## Results

5 fold cross validation on 15,737 labelled Kepler signals (3,600 planets). These come straight from the code, run with Python 3.11 and scikit-learn 1.8.0.

| Model | AUC ROC | F1 |
|---|---|---|
| **Stacking ensemble** | **0.9770** | **0.8599** |
| Histogram Gradient Boosting | 0.9766 | 0.8474 |
| Extra Trees | 0.9745 | 0.8465 |
| Random Forest | 0.9739 | 0.8564 |
| RBF SVM | 0.9716 | 0.8463 |
| Deep MLP | 0.9708 | 0.8459 |
| Logistic regression | 0.9511 | 0.7803 |

The same code also runs on the TESS TOI table. All scores are in `metrics/` and the plots are in `figures/`.

**Careful with TESS:** its table has columns filled in by people who followed up each target, such as the number of observations. These can give away the answer, so the TESS scores look better than they would on a brand new signal.

## Install

Use Python 3.11 or newer. Run everything from the repo root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r detection/requirements.txt
```

## Run

```bash
python -m detection.example               # score one planet and one false positive
python -m detection.app                   # web app at http://localhost:5001
python -m detection.exoplanet_ensemble    # rerun every score and plot, about 6 minutes
```

The trained model is too big to share, so the first run trains it and saves it in `detection/saved_model/`. This takes about a minute.

## Score a new signal from Python

```python
from detection.model import DetectionModel

model = DetectionModel.load("kepler")
signal = {
    "tce_period": 289.862, "tce_duration": 7.416, "tce_depth": 492.6,
    "tce_model_snr": 39.8, "tce_prad": 2.38, "tce_eqt": 262,
    "tce_steff": 5518, "tce_slogg": 4.44, "tce_sradius": 0.979,
}
print(model.score(signal))    # probability of being a planet
```

Use the column names from the Kepler table. Missing columns are filled with the median, so give as many as you can. `score` also takes a whole DataFrame. Use `load("tess")` for rows from the TESS table.

**For signals already in our tables**, the model has seen them in training, so its score is too confident. Use `metrics/kepler_heldout_scores.csv` or `metrics/tess_heldout_scores.csv` instead. Those scores come from a model that never saw that row.

## Files

| File | What it does |
|---|---|
| `exoplanet_ensemble.py` | features, models, cross validation and plots |
| `model.py` | train, save, load and score |
| `example.py` | short demo |
| `app.py`, `static/` | web app |
| `data/` | the two catalog tables |

## Data credit

This project uses the Kepler DR24 TCE table from the NASA Exoplanet Archive, which is run by Caltech under contract with NASA. The TESS TOI table is from ExoFOP TESS, also run by Caltech.
