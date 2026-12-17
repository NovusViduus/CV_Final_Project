"""Shared fake data. Nothing here needs the full dataset."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ext2_composition.data import AUX, Scaler
from ext2_composition.models import build_model
from ext2_composition.predict import CompositionModel
from spectra_loader import ABCData, assign_split

ROOT = Path(__file__).resolve().parents[1]
BEST = ROOT / "ext2_composition" / "runs" / "best"

# the real grid, long to short wavelength, rounded
WL = np.array(
    [
        7.28,
        6.81,
        6.38,
        5.98,
        5.60,
        5.24,
        4.91,
        4.60,
        4.31,
        4.03,
        3.72,
        3.65,
        3.58,
        3.51,
        3.44,
        3.37,
        3.30,
        3.24,
        3.18,
        3.11,
        3.05,
        2.99,
        2.93,
        2.87,
        2.82,
        2.76,
        2.71,
        2.65,
        2.60,
        2.55,
        2.50,
        2.45,
        2.40,
        2.36,
        2.31,
        2.26,
        2.22,
        2.18,
        2.13,
        2.09,
        2.05,
        2.01,
        1.97,
        1.88,
        1.71,
        1.55,
        1.41,
        1.27,
        1.16,
        0.95,
        0.70,
        0.55,
    ]
)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs the real data or a long run")


@pytest.fixture(scope="session")
def wl():
    return WL


@pytest.fixture(scope="session")
def fake_abc():
    """400 made up planets around 80 stars. The water band follows log_H2O."""
    rng = np.random.default_rng(0)
    n, b = 400, len(WL)
    water = rng.uniform(-9, -3, n)
    shape = np.exp(-0.5 * ((WL - 2.7) / 0.15) ** 2)
    base = 10 ** rng.uniform(-3, -2, n)
    spectra = base[:, None] * (
        1 + 0.005 * (water + 9)[:, None] * shape + 0.002 * np.sin(WL + rng.uniform(0, 6, (n, 1)))
    )
    system = rng.integers(0, 80, n)
    targets = pd.DataFrame(
        {
            "planet_temp": rng.uniform(300, 2000, n),
            "log_H2O": water,
            "log_CO2": rng.uniform(-9, -4, n),
            "log_CH4": rng.uniform(-9, -3, n),
            "log_CO": rng.uniform(-6, -3, n),
            "log_NH3": rng.uniform(-9, -4, n),
        }
    )
    aux = pd.DataFrame(10 ** rng.normal(0, 0.2, (n, len(AUX))), columns=AUX)
    aux *= [7e8, 2e30, 5500, 5e7, 1e27, 10]
    return ABCData(
        wl=WL,
        width=np.full(b, 0.05),
        spectra=spectra,
        noise=np.full((n, b), 2e-5),
        planet_id=np.arange(n).astype(str),
        system_id=system,
        object_id=system,
        split=assign_split(system.astype(str)),
        targets=targets,
        aux=aux,
        source="fake",
    )


@pytest.fixture(scope="session")
def scaler(fake_abc):
    return Scaler.fit(fake_abc)


def tiny_model(scaler, **config):
    torch.manual_seed(0)
    config = {
        "model": "cnn",
        "side": "full",
        "features": [],
        "images": ["gasf", "mtf"],
        "wl": list(WL),
        "scaler": scaler.stats,
        **config,
    }
    return CompositionModel(build_model(config), config)


@pytest.fixture
def tiny(scaler):
    return tiny_model(scaler)


@pytest.fixture(scope="session")
def best_model():
    if not (BEST / "model.pt").exists():
        pytest.skip("no trained model in ext2_composition/runs/best")
    return CompositionModel.load(BEST)


@pytest.fixture(scope="session")
def best_config():
    return json.loads((BEST / "config.json").read_text())
