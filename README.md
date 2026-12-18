# Reading Exoplanet Atmospheres from Transit Spectra

**CS 5330 · Northeastern University**

Graeme Huntley, Shreya Sundaram, Jayasimha Shivanna and Wenqi Hao

Our earlier project used Kepler and TESS data to ask whether a dip in starlight came from a planet. This time we wanted to see what we could learn about the planet’s atmosphere. We extracted spectra from simulated detector frames. We compared a model that reads a transit spectrum in wavelength order with one that reads it as an image. We also tested whether a correction learned on simulations helps with real telescope observations and whether we can flag unusual spectra.

## Report, poster and results

| Material | View | Download or edit |
|---|---|---|
| IEEE paper, team review draft | [Five-page PDF](deliverables/CS5330-Report-Review.pdf) | [Overleaf ZIP](deliverables/CS5330-IEEE-Source.zip) · [LaTeX source](report/) |
| Showcase poster | [36 × 24 inch PDF](deliverables/CS5330-Poster.pdf) | [Poster source ZIP](deliverables/CS5330-Poster-Source.zip) · [Editable files](presentation/poster/) |
| Results | [One-page PDF](deliverables/CS5330-Results.pdf) | [Team results](results/SUMMARY.md) · [Graeme’s JWST and ABC experiments](results/ext3/README.md) |
| Project code | [Run instructions](#run-the-four-examples) | [Code and README ZIP](deliverables/CS5330-Code.zip) |

The paper is an AI-assisted review draft. See the [report notes](report/README.md) for the sources behind each result. The code ZIP excludes datasets and videos.

## Run the four examples

Use Python 3.11 or newer. We ran the combined project on a Mac using Python 3.14.7 and CPU inference. Run these commands from the project folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py
python -m pipeline.run
```

A GitHub clone already has the inputs. In the code ZIP, `fetch_data.py` downloads just the four files for the demo from the [team’s saved version](https://github.com/NovusViduus/CV_Final_Project/tree/cbb6cdce7d06620d1688f778e0a1f3b2fe662576). It checks each file against `inputs.sha256`. On Windows use `.venv\Scripts\activate` to activate the environment.

To run one planet, use `python -m pipeline.run --planet "WASP-39 b"`. Open the text or JSON files in [results/pipeline/cards](results/pipeline/cards). The cards use saved catalog scores and trained models. You don’t need to train anything to see the results.

For WASP-39 b the model estimates 705 K before correction and 716 K after it. The catalog gives 1,166 K. We can check temperature against the catalog, but the archive doesn’t give us the true gas abundances. Treat those predictions as examples.

## Run the detector experiment

Run `python -m ext1_ariel.demo` to make 40 simulated planets locally. This takes a few minutes on a CPU. The program generates the detector frames one planet at a time, fits transit depths at 283 wavelengths and saves six test spectra. Each one fills 34 of the 52 bins that the composition model and the anomaly detector read. The files go in `results/ariel_simulation/`.

In a GitHub clone you can skip the simulation and run `python -m ext1_ariel.demo --cards-only` to see the six saved examples. The Gradescope ZIP leaves out the spectra, so run the full demo there first. The synthetic frames have known depths but no gas labels. The estimates on those cards only check that the models can read the spectra.

Jayasimha’s [Kaggle notebook and instructions](ext1_ariel/README.md) use the separate [Ariel Data Challenge 2025](https://www.kaggle.com/competitions/ariel-data-challenge-2025) data. Use `ext1_ariel/ext1_full.ipynb` to process the full labeled set, including the grazing transit. We recovered 1,100 spectra and evaluated all 165 test planets. The [detector results](results/ext1/metrics.csv) come from our split of the labeled simulations. The 40-planet demo has its own separate results. If you have an exported file such as `results/ext1/spectra/123456.npz`, run `python -m pipeline.run --planet 123456` with its actual ID.

## Reproduce the results

Run `python fetch_data.py --all` first if you started with the ZIP. It adds the catalogs, simulation data and saved predictions used in the checks.

| What to run | What it does |
|---|---|
| `python -m detection.example` | Scores a known planet and a false positive. Trains the Kepler model on the first run. |
| `python -m pipeline.check_results` | Checks the five gas scores against the saved test predictions, compares temperatures on 27 planets and repeats the anomaly experiment. |
| `python -m sim2real.team` | Runs the same CNN before and after correction on 17 held-out JWST observations. |
| `python -m sim2real --checkpoint sim2real/reference/transfer.pt --out results/replay` | Repeats the spectrum matching experiment with saved weights. |
| `python -m sim2real.calibrate` | Refits the correction and measures the error on simulations reserved for validation. |
| `python make_figures.py` | Rebuilds the project figures from saved results. |
| `python -m presentation.poster_figures` | Makes the two poster plots in `results/poster`. |
| `python -m pytest -q` | Runs the combined tests, including the slower checks with real inputs. |

See [the results](results/SUMMARY.md), [detection](detection/README.md), [atmospheric composition](ext2_composition/README.md), [simulation and transfer](sim2real/README.md) and [the data and anomaly detector](DATA.md) for details. The composition model was chosen on validation data. Its one test run is recorded in `results/ext2/test_run.json`.

## Data and demo

- [Prepared spectra on GitHub](https://github.com/NovusViduus/CV_Final_Project/tree/cbb6cdce7d06620d1688f778e0a1f3b2fe662576/data/shared) and [Google Drive copy](https://drive.google.com/file/d/10g34rHGeyVKhKCJ4zbzGENvj1QTLTzPC/view?usp=sharing)
- [Kepler and TESS catalogs](https://github.com/NovusViduus/CV_Final_Project/tree/cbb6cdce7d06620d1688f778e0a1f3b2fe662576/detection/data)
- [ABC Level 2](https://zenodo.org/records/6770103), Changeat and Yip, CC BY 4.0, and the [NASA Exoplanet Archive Atmospheric Spectroscopy Table](https://doi.org/10.26133/NEA36)
- [Demo examples](https://github.com/NovusViduus/CV_Final_Project/tree/main/presentation/samples) and [project code](https://github.com/NovusViduus/CV_Final_Project)
