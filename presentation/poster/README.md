# Showcase poster

Open `make_poster.py` to edit the text and table. Run `python make_poster.py` in this directory with ReportLab, pypdf and Lato Regular, Bold and Italic installed. The script looks for local TTF files first and also recognizes the MacTeX copies. The output is a single 36 × 24 inch PDF. The original red header and gold Northeastern footer are preserved in `letterhead.pdf`.

The data charts are included. To update the bar chart, replace `ariel_metrics.csv` with the project’s `results/ext1/metrics.csv`, then run `python plot_depth.py` with Matplotlib. The other two figures come from `python -m presentation.poster_figures` in the project. The right column uses transfer training seed 5330 for the matching example. The temperature plot uses the four saved cases. The adjacent 27-planet comparison follows the stable archive ordering in the original analysis.

Rebuild the poster after making changes. Check the text against the current results and inspect the bottom of each column before printing.
