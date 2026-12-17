"""Build ext1_kaggle.ipynb, which carries its own copy of ext1.py so Kaggle needs one upload.

    python ext1_ariel/make_notebook.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

CELLS = [
    ("markdown", """# Extension 1: spectrum from raw Ariel frames

**Before you run**
1. Right side panel: **Add Input > Competitions > Ariel Data Challenge 2025**. Nothing is downloaded to your computer.
2. Run the cells one by one down to **Check one planet** and look at the figure.
3. If it looks right: **Save Version > Save & Run All (Commit)**. It runs in the background, so you can close the tab.
4. When it is done, open the finished version and download `ext1_results.zip` from its Output tab."""),
    ("code", "%%writefile ext1.py\n" + (HERE / "ext1.py").read_text()),
    ("code", """import shutil, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import ext1

N_PLANETS = 300      # planets to process
TIME_LIMIT_H = 8     # stop starting new planets after this, so the models still get trained
WORKERS = 4

ROOT = ext1.find_data()
tables = ext1.load_tables(ROOT)
CURVES, OUT = Path("curves"), Path("results/ext1")
(OUT / "figures").mkdir(parents=True, exist_ok=True)
planets = np.random.default_rng(0).permutation(np.sort(tables["truth"].index))[:N_PLANETS]
print(ROOT, len(tables["truth"]), "planets in total,", len(planets), "chosen")"""),
    ("markdown", """## Check one planet
The orange line is the true spectrum. The blue points should scatter around it, and the light curve should show one clear dip. If not, stop here."""),
    ("code", """start = time.time()
first = ext1.process_planet(planets[0], tables, CURVES)
d = np.load(first)
true = tables["truth"].loc[planets[0]].to_numpy()
print(f"{time.time() - start:.0f} seconds")
print(f"mean AIRS depth: measured {d['depth_jitter'][1:].mean():.5f}, true {true[1:].mean():.5f}")
ext1.figure_planet(first, tables, planets[0], OUT / "figures/one_planet.png")
plt.show()"""),
    ("markdown", "## Run many planets\nA planet that fails is printed and skipped. Finished planets are kept if you run this again."),
    ("code", """problems = ext1.process_many(planets, tables, CURVES, WORKERS, TIME_LIMIT_H)
print(len(planets) - len(problems), "planets ready,", len(problems), "not")
for planet, problem in list(problems.items())[:10]:
    print(planet, problem)"""),
    ("markdown", "## PCA and CNN\nAll choices use the validation planets. The table shows the test planets, which no model has seen."),
    ("code", """run = ext1.learn(CURVES, tables, OUT)
ext1.figure_results(run, tables, OUT / "figures/results.png")
plt.show()
run["metrics"].pivot(index=["target", "metric"], columns="model", values="value")[ext1.MODELS].round(3)"""),
    ("markdown", "## Pack the results\nUnzip this in the root of the team repo."),
    ("code", """shutil.copytree(CURVES, OUT / "curves", dirs_exist_ok=True)
print(shutil.make_archive("ext1_results", "zip", ".", "results/ext1"))
print(len(list((OUT / "spectra").glob("*.npz"))), "test spectra exported")"""),
]


def build():
    cells = []
    for i, (kind, text) in enumerate(CELLS):
        cell = dict(cell_type=kind, id=f"cell{i}", metadata={}, source=text.splitlines(True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    kernel = dict(name="python3", display_name="Python 3", language="python")
    return json.dumps(dict(cells=cells, metadata=dict(kernelspec=kernel),
                           nbformat=4, nbformat_minor=5), indent=1) + "\n"


if __name__ == "__main__":
    (HERE / "ext1_kaggle.ipynb").write_text(build())
