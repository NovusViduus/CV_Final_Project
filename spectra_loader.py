#!/usr/bin/env python3
"""
spectra_loader.py - shared data setup for the CS 5330 exoplanet-atmosphere project.
Extensions 2, 3 and 4 all read their spectra through this one file.

Datasets
--------
ABC database (Changeat & Yip 2023, Zenodo record 6770103)
    Simulated Ariel Tier-2 transmission spectra: 91,392 spectra of about 5,500
    distinct planets (many atmospheres per planet), 52 wavelength bins (centres
    0.55-7.28 um), plus the forward-model parameters that generated them
    (planet_temp, log_H2O, log_CO2, log_CO, log_CH4, log_NH3). We use the
    "Level 2" package; after unzipping, find_abc_files() locates (at any depth):
        SpectralData.hdf5                              one HDF5 group per spectrum
        AuxillaryTable.csv                             star / planet parameters
        Ground Truth Package/FM_Parameter_Table.csv    labels
    The Level 2 spectra are noise-free model spectra (check with noise_check: neighbouring
    bins differ far less than the quoted noise); instrument_noise is the 1-sigma Ariel
    uncertainty for that planet. Add a noise draw yourself to simulate an observation
    (torch_dataset(noise_augment=True) does it). Values are transit depth (Rp/Rs)^2.

NASA Exoplanet Archive, Atmospheric Spectroscopy table (TAP table "spectra")
    Published real spectra (JWST, HST, ...). Metadata come from TAP; the spectrum
    files (.tbl, IPAC format) come from the archive's wget script.

Quick start for teammates
-------------------------
    from spectra_loader import load_abc, load_real, normalize_spectra

    abc = load_abc("data/shared")                     # reads data/shared/abc_train.npz
    train, val, test = abc.subset("train"), abc.subset("val"), abc.subset("test")
    X, sigma = train.spectra, train.noise             # (N, 52) arrays
    y = train.targets[["planet_temp", "log_H2O"]]     # pandas DataFrame

    real = load_real("data/shared")                   # real spectra on the same 52 bins
    real.depth, real.err, real.mask                   # (M, 52); mask is False where no data

The train/val/test split is made per star system (never per spectrum) and is
deterministic, so everybody gets the same test planets on every machine.

Command line
------------
    python spectra_loader.py download-abc  --dest data/abc
    python spectra_loader.py download-nasa --dest data/nasa [--wget-script FILE]
    python spectra_loader.py build  --abc data/abc --nasa data/nasa --out data/shared
    python spectra_loader.py check  --data data/shared
    python spectra_loader.py inspect PATH
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
import urllib.parse
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "ABCData", "RealSpectra", "load_abc", "load_real", "normalize_spectra",
    "feature_snr", "noise_check", "ariel_channels", "bin_spectrum", "read_tbl", "torch_dataset",
    "TARGETS",
]

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
ABC_RECORD_URL = "https://zenodo.org/records/6770103"
ABC_DOWNLOADS = {
    2: dict(name="Level2Data.zip", md5="72c11cb47f80f1d9b300435fc1b7533d", size="3.2 GB"),
    1: dict(name="Level1Data.zip", md5="8846f98bac71ab60a2223b8c1865b96c", size="3.8 GB"),
}
NASA_HOST = "https://exoplanetarchive.ipac.caltech.edu"
NASA_TAP_SYNC = NASA_HOST + "/TAP/sync"
NASA_TABLE_PAGE = NASA_HOST + "/cgi-bin/atmospheres/nph-firefly?atmospheres"

# Forward-model labels used by Extension 2 (planet_radius is kept too when present).
TARGETS = ["planet_temp", "log_H2O", "log_CO2", "log_CO", "log_CH4", "log_NH3"]
STAR_COLS = ["star_distance", "star_mass_kg", "star_radius_m", "star_temperature"]
PLANET_COLS = STAR_COLS + ["planet_mass_kg", "planet_orbital_period", "planet_distance"]
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
SPLIT_SALT = "cs5330-exoplanet"

# Ariel Tier-2 channels by wavelength (um): photometers | NIRSpec | AIRS-CH0 | AIRS-CH1
ARIEL_CHANNELS = [(0.0, 1.1, "Photometers"), (1.1, 1.95, "NIRSpec"),
                  (1.95, 3.9, "AIRS-CH0"), (3.9, 99.0, "AIRS-CH1")]

ABC_DATASETS = ("instrument_wlgrid", "instrument_spectrum", "instrument_noise", "instrument_width")


def _log(msg: str) -> None:
    print(msg, flush=True)


def _progress(iterable, total=None, desc=""):
    try:
        from tqdm import tqdm
        return tqdm(iterable, total=total, desc=desc, unit="it", leave=False,
                    disable=not sys.stderr.isatty())
    except ImportError:
        return iterable


# ----------------------------------------------------------------------------
# Small shared helpers (preprocessing used by several extensions)
# ----------------------------------------------------------------------------
def ariel_channels(wl: np.ndarray) -> np.ndarray:
    """Ariel instrument channel name for each wavelength bin."""
    wl = np.asarray(wl, float)
    out = np.empty(len(wl), dtype=object)
    for lo, hi, name in ARIEL_CHANNELS:
        out[(wl >= lo) & (wl < hi)] = name
    return out.astype(str)


def normalize_spectra(spectra, noise=None, mask=None, eps: float = 1e-15):
    """Per-spectrum standardisation: z = (s - mean(s)) / std(s).

    This removes the trivial overall depth (planet size / star size) and keeps the
    *shape*, which is where the atmosphere shows up. With a mask, mean/std use the
    observed bins only and missing bins are set to 0.

    Returns z, mean, scale, noise_z (noise in the same normalised units, or None).
    """
    s = np.asarray(spectra, float)
    if mask is None:
        mask = np.isfinite(s)
    s_obs = np.where(mask, s, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(s_obs, axis=1)
        scale = np.nanstd(s_obs, axis=1) + eps
    z = np.where(mask, (s - mean[:, None]) / scale[:, None], 0.0)
    noise_z = None if noise is None else np.asarray(noise, float) / scale[:, None]
    return z, mean, scale, noise_z


def noise_check(spectra, noise, wl) -> float:
    """Do the spectra contain a noise draw? Median over AIRS-CH0 bins of
    |difference between neighbouring bins| / sqrt(sigma_1^2 + sigma_2^2).
    About 0.67 or more if each bin carries its own N(0, sigma) noise (the median of |N(0,1)|);
    much smaller for smooth, noise-free model spectra."""
    wl = np.asarray(wl, float)
    sel = np.flatnonzero((wl > 2.0) & (wl < 3.8))
    if len(sel) < 3:
        return float("nan")
    s = np.asarray(spectra, float)[:, sel]
    n = np.asarray(noise, float)[:, sel]
    d = np.abs(np.diff(s, axis=1)) / np.sqrt(n[:, 1:] ** 2 + n[:, :-1] ** 2)
    return float(np.nanmedian(d))


def feature_snr(spectra, noise, mask=None) -> np.ndarray:
    """How far the spectral features stand above the noise.

    sqrt(var(spectrum) - mean(sigma^2)) / median(sigma). About 0 for a flat spectrum
    that is pure noise, large for a spectrum with clear molecular bands.
    """
    s = np.asarray(spectra, float)
    n = np.asarray(noise, float)
    if mask is not None:
        s = np.where(mask, s, np.nan)
        n = np.where(mask, n, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        excess = np.nanvar(s, axis=1) - np.nanmean(n ** 2, axis=1)
        return np.sqrt(np.clip(excess, 0, None)) / np.nanmedian(n, axis=1)


# ----------------------------------------------------------------------------
# ABC (simulated) data
# ----------------------------------------------------------------------------
@dataclass
class ABCData:
    """ABC spectra + labels, aligned row by row."""
    wl: np.ndarray            # (B,) bin centres [um]
    width: np.ndarray         # (B,) bin widths [um]
    spectra: np.ndarray       # (N, B) transit depth (fraction); ABC: noise-free model spectra
    noise: np.ndarray         # (N, B) 1-sigma uncertainty, same units
    planet_id: np.ndarray     # (N,) str, as in AuxillaryTable.planet_ID
    system_id: np.ndarray     # (N,) int, same star -> same id
    object_id: np.ndarray     # (N,) int, same planet -> same id
    split: np.ndarray         # (N,) "train" / "val" / "test" (grouped by system)
    targets: pd.DataFrame     # forward-model parameters (labels)
    aux: pd.DataFrame         # auxiliary star/planet parameters
    source: str = ""

    def __len__(self) -> int:
        return len(self.spectra)

    @property
    def n_bins(self) -> int:
        return len(self.wl)

    def subset(self, which) -> "ABCData":
        """which: "train" / "val" / "test", a boolean mask, or an index array."""
        if isinstance(which, str):
            if which not in ("train", "val", "test"):
                raise ValueError("which must be 'train', 'val' or 'test'")
            idx = np.flatnonzero(self.split == which)
        else:
            which = np.asarray(which)
            idx = np.flatnonzero(which) if which.dtype == bool else which.astype(int)
        return ABCData(
            wl=self.wl, width=self.width, spectra=self.spectra[idx], noise=self.noise[idx],
            planet_id=self.planet_id[idx], system_id=self.system_id[idx],
            object_id=self.object_id[idx], split=self.split[idx],
            targets=self.targets.iloc[idx].reset_index(drop=True),
            aux=self.aux.iloc[idx].reset_index(drop=True), source=self.source)

    def feature_snr(self) -> np.ndarray:
        return feature_snr(self.spectra, self.noise)

    def channels(self) -> np.ndarray:
        return ariel_channels(self.wl)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, wl=self.wl, width=self.width,
            spectra=self.spectra.astype(np.float32), noise=self.noise.astype(np.float32),
            planet_id=np.asarray(self.planet_id, dtype=str),
            system_id=self.system_id.astype(np.int64), object_id=self.object_id.astype(np.int64),
            split=np.asarray(self.split, dtype=str),
            target_names=np.asarray(list(self.targets.columns), dtype=str),
            targets=self.targets.to_numpy(float),
            aux_names=np.asarray(list(self.aux.columns), dtype=str),
            aux=self.aux.to_numpy(float), source=np.asarray(self.source, dtype=str))
        return path

    def summary(self) -> str:
        counts = {k: int((self.split == k).sum()) for k in ("train", "val", "test")}
        snr = self.feature_snr()
        lines = [
            f"ABC spectra: {len(self)} x {self.n_bins} bins, "
            f"{self.wl.min():.3f}-{self.wl.max():.3f} um   ({self.source})",
            f"  unique star systems: {len(np.unique(self.system_id))}, "
            f"unique planets: {len(np.unique(self.object_id))}",
            f"  split (by system): {counts}",
            f"  median transit depth: {np.median(self.spectra):.4g}, "
            f"median noise: {np.median(self.noise):.3g}",
            f"  feature SNR >= 3: {np.mean(snr >= 3):.1%},  >= 10: {np.mean(snr >= 10):.1%}",
            f"  targets: {list(self.targets.columns)}",
            f"  aux: {list(self.aux.columns)}",
        ]
        return "\n".join(lines)


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _trailing_int(s: str) -> Optional[int]:
    m = re.search(r"(\d+)$", str(s).strip())
    return int(m.group(1)) if m else None


def _match_ids(wanted: Sequence[str], available: Sequence[str]) -> np.ndarray:
    """Index into `available` for each id in `wanted`: exact string first, then the
    trailing integer ("train17" ~ "17" ~ "Planet_train17"). Raises if ambiguous."""
    avail = [str(a).strip() for a in available]
    pos = {a: i for i, a in enumerate(avail)}
    exact = [pos.get(str(w).strip()) for w in wanted]
    if all(e is not None for e in exact):
        return np.array(exact, dtype=int)
    by_num: dict = {}
    for i, a in enumerate(avail):
        n = _trailing_int(a)
        if n is not None:
            by_num.setdefault(n, []).append(i)
    out = []
    for w in wanted:
        n = _trailing_int(w)
        hits = by_num.get(n, []) if n is not None else []
        if len(hits) != 1:
            raise KeyError(f"Cannot match id {w!r} (examples available: {avail[:3]})")
        out.append(hits[0])
    return np.array(out, dtype=int)


def _group_keys(table: pd.DataFrame, cols: Sequence[str]) -> Optional[np.ndarray]:
    use = [c for c in cols if c in table.columns]
    if not use:
        return None
    vals = table[use].to_numpy(float)
    return np.array(["|".join(f"{v:.6g}" for v in row) for row in vals])


def assign_split(group_keys: np.ndarray, fractions=SPLIT_FRACTIONS,
                 salt: str = SPLIT_SALT) -> np.ndarray:
    """Deterministic train/val/test assignment from a hash of each group key, so the
    split is identical on every machine and never separates spectra of one system."""
    uniq, inv = np.unique(np.asarray(group_keys, dtype=str), return_inverse=True)
    u = np.array([int(hashlib.md5(f"{salt}|{k}".encode()).hexdigest()[:12], 16) / 16 ** 12
                  for k in uniq])
    lab = np.where(u < fractions[0], "train",
                   np.where(u < fractions[0] + fractions[1], "val", "test"))
    return lab[inv]


def find_abc_files(root, which: str = "train") -> dict:
    """Locate the Level 2 files under `root` (any folder layout).

    which="train" -> TrainingData,  which="challenge_test" -> the challenge TestData.
    """
    root = Path(root)
    cands = sorted(p for p in root.rglob("*")
                   if p.is_file() and p.name.lower() == "spectraldata.hdf5")
    if not cands:
        raise FileNotFoundError(
            f"No SpectralData.hdf5 under {root}. Unzip Level2Data.zip there first "
            f"(python spectra_loader.py download-abc --dest {root}).")
    key = "train" if which == "train" else "test"
    pick = [c for c in cands if key in str(c.parent.relative_to(root)).lower()]
    if not pick and len(cands) == 1 and which == "train":
        pick = cands
    if len(pick) != 1:
        raise FileNotFoundError(f"Expected one SpectralData.hdf5 for '{which}', found: {cands}")
    spec = pick[0]
    folder = spec.parent

    def find(names):
        for q in sorted(folder.rglob("*")):
            if q.is_file() and q.name.lower() in names:
                return q
        return None

    return dict(spectral=spec,
                aux=find({"auxillarytable.csv", "auxiliarytable.csv"}),
                fm=find({"fm_parameter_table.csv"}),
                trace=find({"tracedata.hdf5"}),
                quartiles=find({"quartilestable.csv"}))


def _numeric_columns(df: pd.DataFrame, drop=("planet_ID",)) -> pd.DataFrame:
    keep = [c for c in df.columns
            if c not in drop and not str(c).startswith("Unnamed")
            and pd.api.types.is_numeric_dtype(df[c])]
    return df[keep].reset_index(drop=True)


def read_abc_level2(spectral, aux=None, fm=None, source: str = "", **_) -> ABCData:
    """Read SpectralData.hdf5 (+ AuxillaryTable.csv, FM_Parameter_Table.csv)."""
    import h5py

    aux_df = pd.read_csv(aux) if aux else None
    fm_df = pd.read_csv(fm) if fm else None
    with h5py.File(spectral, "r") as f:
        if f.attrs.get("mock", 0):
            source = "MOCK " + str(source or spectral)
        keys = list(f.keys())
        if not keys:
            raise ValueError(f"{spectral} contains no groups")
        first = f[keys[0]]
        missing = [d for d in ABC_DATASETS if d not in first]
        if missing:
            raise KeyError(
                f"Group {keys[0]!r} has datasets {list(first.keys())}, expected {list(ABC_DATASETS)}. "
                f"Run `python spectra_loader.py inspect {spectral}` to see the layout.")

        # The groups are stored in scrambled order: align them with the aux table.
        if aux_df is not None and "planet_ID" in aux_df.columns:
            ids = aux_df["planet_ID"].astype(str).str.strip().to_numpy()
            direct = [f"Planet_{i}" for i in ids]
            keyset = set(keys)
            if all(k in keyset for k in direct):
                order = direct
            else:
                order = [keys[j] for j in _match_ids(ids, keys)]
        else:
            order = sorted(keys, key=_natural_key)
            ids = np.array([k[len("Planet_"):] if k.startswith("Planet_") else k for k in order])
            aux_df = pd.DataFrame({"planet_ID": ids})
            warnings.warn("No AuxillaryTable.csv: no star parameters, split will be per spectrum")

        wl = np.asarray(first["instrument_wlgrid"][:], float)
        width = np.asarray(first["instrument_width"][:], float)
        n, b = len(order), len(wl)
        spectra = np.empty((n, b))
        noise = np.empty((n, b))
        step = max(1, n // 300)
        for i, k in enumerate(_progress(order, total=n, desc="reading SpectralData.hdf5")):
            g = f[k]
            spectra[i] = g["instrument_spectrum"][:]
            noise[i] = g["instrument_noise"][:]
            if i % step == 0 and not np.allclose(g["instrument_wlgrid"][:], wl, rtol=1e-6):
                warnings.warn(f"{k}: wavelength grid differs from the first spectrum")

    # Labels: join on planet_ID when both tables have it, otherwise same row order.
    if fm_df is not None:
        if "planet_ID" in fm_df.columns:
            j = _match_ids(ids, fm_df["planet_ID"].astype(str).to_numpy())
            targets = _numeric_columns(fm_df.iloc[j])
        elif len(fm_df) == n:
            warnings.warn("FM_Parameter_Table has no planet_ID: assuming the aux-table row order")
            targets = _numeric_columns(fm_df)
        else:
            warnings.warn("FM_Parameter_Table does not line up with the spectra; labels left empty")
            targets = pd.DataFrame(index=range(n))
    else:
        targets = pd.DataFrame(index=range(n))
    aux_num = _numeric_columns(aux_df)

    sys_keys = _group_keys(aux_df, STAR_COLS)
    obj_keys = _group_keys(aux_df, PLANET_COLS)
    if sys_keys is None:
        warnings.warn("No star columns found: split is per spectrum (possible leakage)")
        sys_keys = obj_keys = np.asarray(ids, dtype=str)
    system_id = pd.factorize(sys_keys)[0]
    object_id = pd.factorize(obj_keys)[0]
    split = assign_split(sys_keys)

    _check_width_convention(wl, width)
    return ABCData(wl=wl, width=width, spectra=spectra, noise=noise,
                   planet_id=np.asarray(ids, dtype=str), system_id=system_id,
                   object_id=object_id, split=split, targets=targets, aux=aux_num,
                   source=str(source or spectral))


def _check_width_convention(wl, width) -> None:
    """instrument_width should be the full bin width; warn if it looks like a half width."""
    sel = (wl > 2.0) & (wl < 3.8)          # AIRS-CH0: contiguous bins
    if sel.sum() < 5:
        return
    ratio = np.median(width[sel] / np.abs(np.gradient(wl))[sel])
    if not 0.7 < ratio < 1.4:
        warnings.warn(f"instrument_width / bin spacing = {ratio:.2f} (expected ~1): "
                      f"check whether widths are full or half widths before binning real data")


def _load_abc_npz(path) -> ABCData:
    z = np.load(path, allow_pickle=False)
    return ABCData(
        wl=z["wl"], width=z["width"], spectra=z["spectra"].astype(float),
        noise=z["noise"].astype(float), planet_id=z["planet_id"], system_id=z["system_id"],
        object_id=z["object_id"], split=z["split"],
        targets=pd.DataFrame(z["targets"], columns=[str(c) for c in z["target_names"]]),
        aux=pd.DataFrame(z["aux"], columns=[str(c) for c in z["aux_names"]]),
        source=str(z["source"]))


def load_abc(path="data/shared", which: str = "train") -> ABCData:
    """Load ABC spectra.

    path: the cache written by `build` (abc_train.npz), a folder containing it, or
          the unzipped Level 2 folder (slower: reads the HDF5 file).
    which: "train" (TrainingData, which we split into train/val/test) or
           "challenge_test" (the challenge's own TestData, if you need it).
    """
    p = Path(path)
    if p.suffix == ".npz":
        return _load_abc_npz(p)
    if p.is_dir() and (p / f"abc_{which}.npz").exists():
        return _load_abc_npz(p / f"abc_{which}.npz")
    if p.is_dir():
        files = find_abc_files(p, which)
        return read_abc_level2(**files, source=str(files["spectral"]))
    raise FileNotFoundError(f"{path} is neither an .npz cache nor a folder")


def load_trace(trace_path, planet_id: str):
    """Posterior samples (tracedata, weights) for one planet from TraceData.hdf5, or
    None when that planet has no retrieval (stored as a single NaN)."""
    import h5py
    with h5py.File(trace_path, "r") as f:
        key = f"Planet_{planet_id}"
        if key not in f:
            return None
        tr, w = f[key]["tracedata"][()], f[key]["weights"][()]
    if np.size(tr) <= 1 and np.isnan(tr).all():
        return None
    return tr, w


def torch_dataset(data: ABCData, target_cols: Optional[Sequence[str]] = None,
                  normalize: bool = True, noise_augment: bool = False, seed: int = 0):
    """PyTorch Dataset yielding (spectrum, targets) float32 tensors.

    normalize: per-spectrum standardisation (see normalize_spectra).
    noise_augment: add a fresh N(0, sigma) draw every time a sample is read. The ABC Level 2
    spectra are noise-free, so this turns each one into a realistic Ariel observation.
    """
    import torch
    from torch.utils.data import Dataset

    cols = list(target_cols) if target_cols is not None else \
        [c for c in TARGETS if c in data.targets.columns]
    y = np.array(data.targets[cols].to_numpy(np.float32), copy=True) if cols \
        else np.zeros((len(data), 0), np.float32)
    rng = np.random.default_rng(seed)

    class _ABCTorch(Dataset):
        def __len__(self):
            return len(data)

        def __getitem__(self, i):
            s = data.spectra[i]
            if noise_augment:
                s = s + rng.normal(0.0, data.noise[i])
            if normalize:
                s = (s - s.mean()) / (s.std() + 1e-15)
            return torch.tensor(s, dtype=torch.float32), torch.tensor(y[i])

    return _ABCTorch()


# ----------------------------------------------------------------------------
# Downloads
# ----------------------------------------------------------------------------
def _md5(path, chunk=1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download_file(url: str, out, expected_md5: Optional[str] = None, session=None,
                  retries: int = 3, chunk: int = 1 << 20, progress: bool = True) -> Path:
    """Streaming download with resume (keeps a .part file) and optional md5 check."""
    import requests

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return out
    part = out.with_name(out.name + ".part")
    sess = session or requests.Session()
    for attempt in range(1, retries + 1):
        pos = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with sess.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:            # .part already complete
                    break
                r.raise_for_status()
                if pos and r.status_code == 200:    # server ignored Range: restart
                    pos = 0
                total = int(r.headers.get("Content-Length", 0)) + pos
                bar = None
                if progress:
                    try:
                        from tqdm import tqdm
                        bar = tqdm(total=total or None, initial=pos, unit="B", unit_scale=True,
                                   desc=out.name, leave=False, disable=not sys.stderr.isatty())
                    except ImportError:
                        pass
                with open(part, "ab" if pos else "wb") as fh:
                    for blk in r.iter_content(chunk):
                        fh.write(blk)
                        if bar is not None:
                            bar.update(len(blk))
                if bar is not None:
                    bar.close()
            break
        except Exception as e:  # network hiccup: resume from the .part file
            if attempt == retries:
                raise
            _log(f"  download interrupted ({e}); retrying {attempt}/{retries - 1} ...")
            time.sleep(3 * attempt)
    part.rename(out)
    if expected_md5:
        got = _md5(out)
        if got != expected_md5:
            raise IOError(f"md5 mismatch for {out} ({got} != {expected_md5}); delete it and retry")
    return out


def extract_zip(zip_path, dest, skip_patterns=("tracedata.hdf5",), _depth=0) -> list:
    """Extract a zip (and any zips inside it). Skips huge posterior files by default."""
    dest = Path(dest)
    extracted, skipped = [], []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or "__MACOSX" in name or Path(name).name.startswith("._"):
                continue
            if any(p in Path(name).name.lower() for p in skip_patterns):
                skipped.append(name)
                continue
            target = dest / name
            if target.exists() and target.stat().st_size == info.file_size:
                extracted.append(target)
                continue
            zf.extract(info, dest)
            extracted.append(target)
    for s in skipped:
        _log(f"  skipped {s} (posterior samples; use --extract-all if you need them)")
    if _depth < 2:
        for t in list(extracted):
            if t.suffix.lower() == ".zip":
                _log(f"  extracting nested {t.name}")
                extracted += extract_zip(t, t.parent, skip_patterns, _depth + 1)
    return extracted


def download_abc(dest="data/abc", level: int = 2, zip_path=None, extract_all=False) -> Path:
    info = ABC_DOWNLOADS[level]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if zip_path is None:
        zip_path = dest / info["name"]
        if not zip_path.exists():
            _log(f"Downloading {info['name']} ({info['size']}) from {ABC_RECORD_URL} ...")
            _log("  (resumable: if it stops, run the same command again)")
        download_file(f"{ABC_RECORD_URL}/files/{info['name']}?download=1", zip_path,
                      expected_md5=info["md5"])
    _log(f"Extracting {zip_path} ...")
    files = extract_zip(zip_path, dest, skip_patterns=() if extract_all else ("tracedata.hdf5",))
    _log(f"  {len(files)} files under {dest}")
    for k, v in find_abc_files(dest, "train").items():
        _log(f"  {k:10s} {v}")
    return dest


# -- NASA Exoplanet Archive ---------------------------------------------------
def fetch_nasa_metadata(dest="data/nasa", timeout: int = 180) -> pd.DataFrame:
    """All rows of the Atmospheric Spectroscopy table (TAP table `spectra`)."""
    import requests

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    r = requests.get(NASA_TAP_SYNC, params={"query": "select * from spectra", "format": "csv"},
                     timeout=timeout)
    r.raise_for_status()
    if r.content.lstrip()[:1] == b"<":
        raise IOError("TAP returned XML instead of CSV:\n" + r.text[:500])
    out = dest / "nasa_spectra_metadata.csv"
    out.write_bytes(r.content)
    meta = pd.read_csv(out)
    _log(f"  metadata: {len(meta)} spectra -> {out}")
    if "spec_type" in meta:
        _log("  " + meta["spec_type"].value_counts().to_string().replace("\n", "\n  "))
    return meta


_WGET_URL = re.compile(r"https?://[^\s'\"]+")
_WGET_OUT = re.compile(r"-O\s+(['\"]?)(.+?)\1(?:\s|$)")


def parse_wget_script(text: str) -> list:
    """[(url, filename)] from the archive's 'Download All Checked Spectra' script."""
    jobs = []
    for line in text.splitlines():
        line = line.strip()
        if not line.lower().startswith("wget"):
            continue
        urls = _WGET_URL.findall(line)
        if not urls:
            continue
        m = _WGET_OUT.search(line)
        name = m.group(2) if m else Path(urllib.parse.urlparse(urls[0]).path).name
        jobs.append((urls[0], Path(name).name))
    return jobs


def _spec_url(spec_path) -> Optional[str]:
    s = str(spec_path).strip()
    if s.startswith("http"):
        return s
    if s.startswith("/"):
        return NASA_HOST + s
    return None


def download_nasa(dest="data/nasa", wget_script=None, facility: Optional[str] = None,
                  spec_type: str = "transmission") -> Path:
    import requests

    dest = Path(dest)
    tbl_dir = dest / "tbl"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    _log("Fetching Atmospheric Spectroscopy metadata (TAP) ...")
    meta = fetch_nasa_metadata(dest)

    if wget_script:
        jobs = parse_wget_script(Path(wget_script).read_text(errors="replace"))
        _log(f"  {len(jobs)} files listed in {wget_script}")
    else:
        sel = meta
        if spec_type and "spec_type" in sel:
            sel = sel[sel["spec_type"].astype(str).str.lower().str.contains(spec_type.lower())]
        if facility and "facility" in sel:
            sel = sel[sel["facility"].astype(str).str.contains(facility, case=False)]
        jobs = [(u, Path(urllib.parse.urlparse(u).path).name)
                for u in (_spec_url(p) for p in sel.get("spec_path", [])) if u]
        if not jobs:
            _log("\nThe metadata do not contain direct file URLs.")
            _wget_help(dest)
            return dest
    sess = requests.Session()
    ok, bad = 0, []
    for url, name in _progress(jobs, total=len(jobs), desc="spectra"):
        try:
            download_file(url, tbl_dir / name, session=sess, progress=False)
            ok += 1
        except Exception as e:
            bad.append((name, str(e)[:120]))
    _log(f"  downloaded {ok}/{len(jobs)} spectrum files into {tbl_dir}")
    for name, err in bad[:10]:
        _log(f"  failed: {name}: {err}")
    if ok == 0 and not wget_script:
        _wget_help(dest)
    return dest


def _wget_help(dest: Path) -> None:
    _log("Get the archive's download script instead:\n"
         f"  1. open {NASA_TABLE_PAGE}\n"
         "  2. filter 'Type of Spectrum' = Transmission (optionally Facility = JWST)\n"
         "  3. tick the select-all box, click 'Download All Checked Spectra'\n"
         f"  4. save the text that opens as {dest / 'wget_spectra.bat'}\n"
         f"  5. python spectra_loader.py download-nasa --dest {dest} "
         f"--wget-script {dest / 'wget_spectra.bat'}")


# ----------------------------------------------------------------------------
# Real spectra: parsing, binning onto the ABC grid
# ----------------------------------------------------------------------------
def _read_ipac_fallback(path):
    """Minimal IPAC table reader (used only if astropy is missing or fails)."""
    kw, head, rows = {}, [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("\\"):
            m = re.match(r"\\\s*([A-Za-z0-9_]+)\s*=\s*(.*)", line)
            if m:
                kw[m.group(1).lower()] = m.group(2).strip().strip("'\"")
        elif line.startswith("|"):
            head.append(line)
        elif line.strip():
            rows.append(line)
    if not head:
        raise ValueError(f"{path}: no IPAC header line")
    pipes = [i for i, ch in enumerate(head[0]) if ch == "|"]
    names = [head[0][a + 1:b].strip().lower() for a, b in zip(pipes[:-1], pipes[1:])]
    cols = {}
    for n, a, b in zip(names, pipes[:-1], pipes[1:]):
        vals = [r[a:b + 1].strip() for r in rows]
        try:
            cols[n] = np.array([np.nan if v.lower() in ("", "null", "nan") else float(v)
                                for v in vals])
        except ValueError:
            cols[n] = np.array(vals, dtype=str)
    return cols, kw


def _ipac_columns(path):
    try:
        from astropy.table import Table
        t = Table.read(path, format="ipac")
        cols = {}
        for c in t.colnames:
            col = t[c]
            if col.dtype.kind in "fiu":
                arr = col.filled(np.nan) if hasattr(col, "filled") else col
                cols[c.lower()] = np.asarray(arr, float)
            else:
                cols[c.lower()] = np.asarray(col, dtype=str)
        kw = {}
        for k, v in t.meta.get("keywords", {}).items():
            kw[k.lower()] = v.get("value") if isinstance(v, dict) else v
        return cols, kw
    except Exception:
        return _read_ipac_fallback(path)


def _clean(v, default: str = "") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return default
    return str(v).strip()


def _first(cols: dict, names: Sequence[str]):
    for n in names:
        if n in cols:
            return cols[n]
    return None


def read_tbl(path) -> Optional[dict]:
    """One archive spectrum file -> dict(wl, width, depth, err, keywords).
    depth/err are transit depth as a fraction (archive files store percent).
    Returns None for files without transmission data (eclipse, direct imaging)."""
    cols, kw = _ipac_columns(path)
    wl = _first(cols, ["centralwavelng", "central_wavelength", "wavelength", "wave", "wl"])
    if wl is None:
        return None
    width = _first(cols, ["bandwidth", "band_width", "width"])
    width = np.full(len(wl), np.nan) if width is None else np.asarray(width, float)

    if "pl_trandep" in cols:
        depth = cols["pl_trandep"] / 100.0
        e1 = cols.get("pl_trandeperr1")
        e2 = cols.get("pl_trandeperr2")
    elif "pl_ratror" in cols:               # radius ratio -> depth = ratio^2
        rr = cols["pl_ratror"]
        depth = rr ** 2
        e1 = 2 * rr * np.abs(cols["pl_ratrorerr1"]) * 100 if "pl_ratrorerr1" in cols else None
        e2 = 2 * rr * np.abs(cols["pl_ratrorerr2"]) * 100 if "pl_ratrorerr2" in cols else None
    else:
        return None
    errs = [np.abs(np.asarray(e, float)) / 100.0 for e in (e1, e2) if e is not None]
    if not errs:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        err = np.nanmean(np.vstack(errs), axis=0)
    good = np.isfinite(wl) & np.isfinite(depth) & np.isfinite(err) & (err > 0)
    order = np.argsort(np.asarray(wl, float)[good])
    return dict(wl=np.asarray(wl, float)[good][order], width=width[good][order],
                depth=np.asarray(depth, float)[good][order], err=err[good][order], keywords=kw)


def bin_spectrum(wl, width, depth, err, grid_wl, grid_width, min_fraction: float = 0.5):
    """Bin a real spectrum onto the ABC/Ariel grid.

    Inverse-variance weighted mean of the points inside each grid bin; a point whose
    band straddles a bin edge counts with the fraction of its band inside the bin.
    A grid bin is filled only if the data cover >= min_fraction of its width.
    Points without a bandwidth get the spacing to their neighbours.
    Returns (depth_binned, err_binned, mask) with NaN / False where empty.
    """
    wl, depth, err = (np.asarray(a, float) for a in (wl, depth, err))
    w = np.asarray(width, float).copy()
    nb = len(grid_wl)
    out_d, out_e = np.full(nb, np.nan), np.full(nb, np.nan)
    if len(wl) == 0:
        return out_d, out_e, np.zeros(nb, bool)
    bad = ~np.isfinite(w) | (w <= 0)
    if bad.any():
        spacing = np.abs(np.gradient(wl)) if len(wl) > 1 else np.array([np.min(grid_width)])
        w[bad] = spacing[bad]
    lo_p, hi_p = wl - w / 2, wl + w / 2
    lo_g = np.asarray(grid_wl) - np.asarray(grid_width) / 2
    hi_g = np.asarray(grid_wl) + np.asarray(grid_width) / 2
    for j in range(nb):
        ov = np.clip(np.minimum(hi_p, hi_g[j]) - np.maximum(lo_p, lo_g[j]), 0, None)
        sel = ov > 0
        if not sel.any() or min(ov[sel].sum(), grid_width[j]) / grid_width[j] < min_fraction:
            continue
        frac = ov[sel] / w[sel]
        wt = frac / err[sel] ** 2
        out_d[j] = np.sum(wt * depth[sel]) / np.sum(wt)
        out_e[j] = np.sqrt(np.sum(frac ** 2 / err[sel] ** 2)) / np.sum(wt)
    return out_d, out_e, np.isfinite(out_d)


@dataclass
class RealSpectra:
    """Real spectra binned onto the ABC grid (one row per published spectrum)."""
    meta: pd.DataFrame        # spec_id, pl_name, facility, instrument, ..., coverage
    wl: np.ndarray            # (B,) grid centres
    width: np.ndarray         # (B,)
    depth: np.ndarray         # (M, B) transit depth fraction, NaN where no data
    err: np.ndarray           # (M, B)
    mask: np.ndarray          # (M, B) bool
    points: pd.DataFrame      # raw points, long format: spec_id, wl, width, depth, err

    def __len__(self) -> int:
        return len(self.meta)

    @property
    def coverage(self) -> np.ndarray:
        return self.mask.mean(axis=1)

    def raw(self, spec_id: str) -> pd.DataFrame:
        return self.points[self.points["spec_id"] == spec_id]

    def subset(self, rows) -> "RealSpectra":
        rows = np.asarray(rows)
        idx = np.flatnonzero(rows) if rows.dtype == bool else rows.astype(int)
        ids = set(self.meta["spec_id"].iloc[idx])
        return RealSpectra(meta=self.meta.iloc[idx].reset_index(drop=True), wl=self.wl,
                           width=self.width, depth=self.depth[idx], err=self.err[idx],
                           mask=self.mask[idx],
                           points=self.points[self.points["spec_id"].isin(ids)])


def build_real(nasa_dir, grid_wl, grid_width, out_dir, spec_type="transmission",
               min_fraction: float = 0.5) -> Optional[RealSpectra]:
    """Parse every .tbl under nasa_dir, attach metadata, bin onto the ABC grid, save."""
    nasa_dir, out_dir = Path(nasa_dir), Path(out_dir)
    files = sorted(nasa_dir.rglob("*.tbl"))
    if not files:
        _log(f"  no .tbl files under {nasa_dir} - skipping real spectra")
        return None
    meta_all = None
    mpath = nasa_dir / "nasa_spectra_metadata.csv"
    if mpath.exists():
        meta_all = pd.read_csv(mpath)
        if "spec_path" in meta_all:
            meta_all["spec_id"] = meta_all["spec_path"].astype(str).map(
                lambda s: Path(urllib.parse.urlparse(s).path).name.lower())

    rows, pts, D, E, M = [], [], [], [], []
    skipped = 0
    for fp in _progress(files, total=len(files), desc="binning real spectra"):
        try:
            rec = read_tbl(fp)
        except Exception as e:
            _log(f"  could not read {fp.name}: {e}")
            rec = None
        info = {}
        if meta_all is not None and "spec_id" in meta_all:
            hit = meta_all[meta_all["spec_id"] == fp.name.lower()]
            if len(hit):
                info = hit.iloc[0].to_dict()
        kw = rec["keywords"] if rec else {}
        stype = _clean(info.get("spec_type"), _clean(kw.get("spec_type"), "transmission")).lower()
        if rec is None or (spec_type and spec_type not in stype) or len(rec["wl"]) == 0:
            skipped += 1
            continue
        d, e, m = bin_spectrum(rec["wl"], rec["width"], rec["depth"], rec["err"],
                               grid_wl, grid_width, min_fraction)
        sid = fp.name
        rows.append(dict(
            spec_id=sid,
            pl_name=_clean(info.get("pl_name"), _clean(kw.get("pl_name"), fp.stem)),
            facility=_clean(info.get("facility"), _clean(kw.get("facility"))),
            instrument=_clean(info.get("instrument"), _clean(kw.get("instrument"))),
            bibcode=_clean(info.get("bibcode"), _clean(kw.get("bibcode"))),
            n_points=len(rec["wl"]), wl_min=float(rec["wl"].min()),
            wl_max=float(rec["wl"].max()), coverage=float(m.mean())))
        pts.append(pd.DataFrame(dict(spec_id=sid, wl=rec["wl"], width=rec["width"],
                                     depth=rec["depth"], err=rec["err"])))
        D.append(d)
        E.append(e)
        M.append(m)
    if not rows:
        _log("  no transmission spectra found")
        return None
    real = RealSpectra(meta=pd.DataFrame(rows), wl=np.asarray(grid_wl, float),
                       width=np.asarray(grid_width, float), depth=np.vstack(D),
                       err=np.vstack(E), mask=np.vstack(M), points=pd.concat(pts, ignore_index=True))
    out_dir.mkdir(parents=True, exist_ok=True)
    real.meta.to_csv(out_dir / "nasa_transmission_meta.csv", index=False)
    real.points.to_csv(out_dir / "nasa_transmission_points.csv", index=False)
    np.savez_compressed(out_dir / "nasa_transmission_binned.npz", wl=real.wl, width=real.width,
                        depth=real.depth, err=real.err, mask=real.mask,
                        spec_id=np.asarray(real.meta["spec_id"], dtype=str))
    _log(f"  real spectra: {len(real)} transmission spectra binned "
         f"({skipped} other files skipped); median coverage {np.median(real.coverage):.0%}")
    return real


def load_real(folder="data/shared") -> RealSpectra:
    folder = Path(folder)
    z = np.load(folder / "nasa_transmission_binned.npz", allow_pickle=False)
    meta = pd.read_csv(folder / "nasa_transmission_meta.csv")
    pfile = folder / "nasa_transmission_points.csv"
    points = pd.read_csv(pfile) if pfile.exists() else pd.DataFrame()
    if list(meta["spec_id"].astype(str)) != list(z["spec_id"]):
        raise ValueError("nasa_transmission_meta.csv and the .npz are out of sync; rebuild")
    return RealSpectra(meta=meta, wl=z["wl"], width=z["width"], depth=z["depth"],
                       err=z["err"], mask=z["mask"].astype(bool), points=points)


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def _inspect(path) -> None:
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".hdf5", ".h5"):
        import h5py
        with h5py.File(p, "r") as f:
            keys = list(f.keys())
            print(f"{p}: {len(keys)} top-level keys")
            for k in keys[:5]:
                obj = f[k]
                if hasattr(obj, "keys"):
                    print(f"  {k}/")
                    for d in obj.keys():
                        ds = obj[d]
                        print(f"     {d}: shape={getattr(ds, 'shape', '?')} dtype={getattr(ds, 'dtype', '?')}")
                else:
                    print(f"  {k}: shape={obj.shape} dtype={obj.dtype}")
            if len(keys) > 5:
                print(f"  ... ({keys[-1]})")
    elif suf == ".csv":
        df = pd.read_csv(p, nrows=5)
        print(f"{p}: columns = {list(df.columns)}")
        print(df.to_string())
    elif suf == ".tbl":
        cols, kw = _ipac_columns(p)
        print(f"{p}\n keywords: {kw}\n columns: {list(cols)}")
        rec = read_tbl(p)
        if rec:
            print(f" {len(rec['wl'])} points, {rec['wl'].min():.3f}-{rec['wl'].max():.3f} um, "
                  f"median depth {np.median(rec['depth']):.4g}, median err {np.median(rec['err']):.3g}")
    elif suf == ".zip":
        with zipfile.ZipFile(p) as zf:
            for i in zf.infolist():
                print(f"  {i.file_size / 1e6:10.1f} MB  {i.filename}")
    elif suf == ".npz":
        z = np.load(p, allow_pickle=False)
        for k in z.files:
            print(f"  {k}: {z[k].shape} {z[k].dtype}")
    else:
        print("unknown file type")


def _cmd_build(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _log(f"Reading ABC Level 2 training data from {args.abc} ...")
    files = find_abc_files(args.abc, "train")
    abc = read_abc_level2(**files, source=str(files["spectral"].relative_to(args.abc)))
    abc.save(out / "abc_train.npz")
    _log(abc.summary())
    _log(f"  -> {out / 'abc_train.npz'}")
    try:
        tfiles = find_abc_files(args.abc, "challenge_test")
        tst = read_abc_level2(**tfiles, source=str(tfiles["spectral"].relative_to(args.abc)))
        tst.save(out / "abc_challenge_test.npz")
        _log(f"  challenge TestData: {len(tst)} spectra -> {out / 'abc_challenge_test.npz'}")
    except FileNotFoundError:
        pass
    if args.nasa:
        _log(f"Binning real spectra from {args.nasa} onto the ABC grid ...")
        build_real(args.nasa, abc.wl, abc.width, out, min_fraction=args.min_fraction)


def _cmd_check(args) -> None:
    d = Path(args.data)
    abc = load_abc(d)
    print(abc.summary())
    assert np.isfinite(abc.spectra).all() and np.isfinite(abc.noise).all(), "NaN in ABC arrays"
    assert (abc.noise > 0).all(), "non-positive noise values"
    for sp in ("train", "val", "test"):
        others = set(abc.system_id[abc.split != sp])
        assert not (set(abc.system_id[abc.split == sp]) & others), "a system is in two splits"
    print("  OK: no NaNs, positive noise, no star system shared between splits")
    r = noise_check(abc.spectra, abc.noise, abc.wl)
    print(f"  noise check: neighbouring-bin differences / expected noise = {r:.2f} -> "
          + ("spectra contain noise" if r >= 0.4 else
             "spectra are noise-free models (add noise to simulate observations)"))
    if not abc.targets.empty:
        print(abc.targets.describe().loc[["min", "50%", "max"]].to_string())
    if (d / "nasa_transmission_binned.npz").exists():
        real = load_real(d)
        print(f"\nReal spectra: {len(real)}  (coverage of the 52 bins: median "
              f"{np.median(real.coverage):.0%}, >=50%: {(real.coverage >= 0.5).sum()})")
        print(real.meta["facility"].value_counts().head(8).to_string())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Shared spectra loader (ABC + NASA)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("download-abc", help="download + unzip the ABC Level 2 package")
    a.add_argument("--dest", default="data/abc")
    a.add_argument("--zip", default=None, help="use an already downloaded Level2Data.zip")
    a.add_argument("--extract-all", action="store_true", help="also extract TraceData.hdf5")

    n = sub.add_parser("download-nasa", help="metadata (TAP) + spectrum files")
    n.add_argument("--dest", default="data/nasa")
    n.add_argument("--wget-script", default=None, help="script saved from the archive page")
    n.add_argument("--facility", default=None, help="e.g. JWST")

    b = sub.add_parser("build", help="write the small shared cache files")
    b.add_argument("--abc", default="data/abc")
    b.add_argument("--nasa", default="data/nasa")
    b.add_argument("--out", default="data/shared")
    b.add_argument("--min-fraction", type=float, default=0.5,
                   help="min fraction of a bin covered by real data")

    c = sub.add_parser("check", help="sanity checks on the shared cache")
    c.add_argument("--data", default="data/shared")

    i = sub.add_parser("inspect", help="print the structure of a data file")
    i.add_argument("path")

    args = ap.parse_args(argv)
    if args.cmd == "download-abc":
        download_abc(args.dest, zip_path=args.zip, extract_all=args.extract_all)
    elif args.cmd == "download-nasa":
        download_nasa(args.dest, wget_script=args.wget_script, facility=args.facility)
    elif args.cmd == "build":
        if args.nasa and not Path(args.nasa).exists():
            args.nasa = None
        _cmd_build(args)
    elif args.cmd == "check":
        _cmd_check(args)
    elif args.cmd == "inspect":
        _inspect(args.path)


if __name__ == "__main__":
    main(sys.argv[1:])
