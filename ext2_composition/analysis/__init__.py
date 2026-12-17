"""Deep look at the spectra: what carries information, and which inputs help."""

from pathlib import Path

OUT = Path("results/ext2/analysis")

# Where each gas absorbs, in micron. A rough guide used to check the models.
EXPECTED = {
    "log_H2O": ((1.35, 1.47), (1.80, 1.96), (2.55, 2.85), (5.60, 7.00)),
    "log_CO2": ((1.97, 2.08), (2.67, 2.80), (4.15, 4.50)),
    "log_CO": ((2.29, 2.42), (4.45, 4.95)),
    "log_CH4": ((1.62, 1.80), (2.20, 2.45), (3.15, 3.55), (7.10, 7.60)),
    "log_NH3": ((1.47, 1.57), (1.95, 2.06), (2.22, 2.32), (2.88, 3.10), (5.80, 6.60)),
}
