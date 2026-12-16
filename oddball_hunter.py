#!/usr/bin/env python3
"""
oddball_hunter.py - Extension 4 ("Oddball hunter"): flag transmission spectra that
do not look like anything the model has seen, so astronomers know what to follow up.

How it works
  1. "Normal" = ABC training spectra whose features clearly stand above the noise
     (feature SNR >= 3). Each spectrum is standardised (zero mean, unit variance),
     so only its shape matters.
  2. Two models learn what normal looks like (train split only):
       PCA, 8 components                      linear baseline
       Autoencoder 52-128-64-32-8-...-52      nonlinear, gives an 8-D embedding
  3. Oddball scores for any spectrum (higher = odder):
       recon       reconstruction error per bin, divided by what is expected for a
                   normal planet (its noise + the model's usual error in that bin)
       latent kNN  mean distance to the 10 nearest training planets in the embedding
       combined    mean of the two, each as a robust z-score against validation planets
     A spectrum is flagged above the 99th percentile of the validation planets,
     i.e. 1% false alarms by construction.
  4. Test: fake oddballs injected into held-out test planets
       absorber  an unknown molecule: SO2-like bands at 4.05 and 7.35 um
       haze      a steep scattering slope at short wavelengths
       cloud     a grey cloud deck that flattens the bottom of the spectrum
       offset    a jump between two Ariel instrument channels (a data problem)
  5. Optional (--real): score real NASA spectra on the same 52 bins and rank them.

Usage
  python oddball_hunter.py --data data/shared --out results/oddball --real
  python oddball_hunter.py --out results/oddball --figures-only

From other code (demo, Extension 3):
  from oddball_hunter import OddballHunter
  hunter = OddballHunter.load("results/oddball/model")
  s = hunter.score(depth, noise, mask)     # dict; s["combined"], s["flag"], s["ae_spectrum"], ...
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from spectra_loader import ariel_channels, load_abc, load_real, noise_check

EPS = 1e-15
ANOMALY_TYPES = ("absorber", "haze", "cloud", "offset")
ANOMALY_LABELS = {
    "absorber": "Unknown absorber (SO2-like)",
    "haze": "Haze slope",
    "cloud": "Grey cloud deck",
    "offset": "Channel offset",
}
METHODS = ("combined", "ae_knn", "ae_recon", "ae_mse", "pca_recon", "pca_knn")
METHOD_LABELS = {
    "combined": "Combined (AE recon + latent kNN)",
    "ae_knn": "AE latent kNN distance",
    "ae_recon": "AE reconstruction (noise-weighted)",
    "ae_mse": "AE reconstruction MSE (unweighted)",
    "pca_recon": "PCA reconstruction (noise-weighted)",
    "pca_knn": "PCA-space kNN distance",
}
COMBINE_KEYS = ("ae_recon", "ae_knn")


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# Autoencoder
# ----------------------------------------------------------------------------
def build_autoencoder(n_in: int, latent: int, hidden=(128, 64, 32)):
    import torch.nn as nn

    class AutoEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            enc, d = [], n_in
            for h in hidden:
                enc += [nn.Linear(d, h), nn.LeakyReLU(0.1)]
                d = h
            enc.append(nn.Linear(d, latent))
            dec, d = [], latent
            for h in reversed(hidden):
                dec += [nn.Linear(d, h), nn.LeakyReLU(0.1)]
                d = h
            dec.append(nn.Linear(d, n_in))
            self.encoder = nn.Sequential(*enc)
            self.decoder = nn.Sequential(*dec)

        def forward(self, x):
            code = self.encoder(x)
            return self.decoder(code), code

    return AutoEncoder()


def pick_device(name: str) -> str:
    import torch
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ----------------------------------------------------------------------------
# The hunter
# ----------------------------------------------------------------------------
class OddballHunter:
    def __init__(self, latent: int = 8, hidden=(128, 64, 32), k: int = 10, seed: int = 0,
                 device: str = "cpu"):
        self.latent, self.hidden, self.k, self.seed = latent, tuple(hidden), k, seed
        self.device = device
        self.ae = None
        self.n_in = None
        self.pca_mean = self.pca_comp = self.pca_var = None
        self.banks, self.lat_stats, self._nn = {}, {}, {}
        self.tau2: dict = {}      # usual model error per bin (normalised units), per model
        self.alpha: dict = {}     # share of the noise variance left in the residual, per model
        self.calib: dict = {}
        self.history: list = []

    # -- models applied to normalised spectra: return (reconstruction, latent) --
    def _ae_apply(self, z):
        import torch
        self.ae.eval()
        recs, codes = [], []
        with torch.no_grad():
            for i in range(0, len(z), 8192):
                xb = torch.as_tensor(z[i:i + 8192], dtype=torch.float32, device=self.device)
                r, c = self.ae(xb)
                recs.append(r.cpu().numpy())
                codes.append(c.cpu().numpy())
        return np.vstack(recs).astype(float), np.vstack(codes).astype(float)

    def _pca_apply(self, z):
        p = (z - self.pca_mean) @ self.pca_comp.T
        return p @ self.pca_comp + self.pca_mean, p

    # -- training ---------------------------------------------------------------
    def fit(self, train_spec, train_noise, val_spec, val_noise, epochs=300, batch=256,
            lr=1e-3, patience=20, denoise=0.0, noise_augment=False, val_clean=None):
        """Learn what normal spectra look like.

        noise_augment=False: train_spec are observed spectra (they already contain noise).
        noise_augment=True:  train_spec are noise-free model spectra. Every batch gets a fresh
            N(0, noise) draw and the autoencoder learns to return the clean shape (a denoising
            autoencoder), so its residual on a normal observation is just the noise.
        val_spec are observed (noisy) validation spectra; val_clean their noise-free version,
        if known (used only for the early-stopping loss).
        """
        import torch
        from sklearn.decomposition import PCA

        t0 = time.time()
        rng = np.random.default_rng(self.seed)
        train_obs = train_spec + rng.normal(0.0, train_noise) if noise_augment else train_spec
        z_tr, nz_tr = _standardise(train_obs, train_noise)      # one observed version of train
        z_va, nz_va = _standardise(val_spec, val_noise)
        if val_clean is not None:
            m = val_spec.mean(1, keepdims=True)
            sd = val_spec.std(1, keepdims=True) + EPS
            t_va = (np.asarray(val_clean, float) - m) / sd
        else:
            t_va = z_va
        self.n_in = z_tr.shape[1]

        pca = PCA(n_components=self.latent, random_state=self.seed).fit(z_tr)
        self.pca_mean, self.pca_comp = pca.mean_, pca.components_
        self.pca_var = pca.explained_variance_ratio_
        log(f"  PCA: {self.latent} components explain {self.pca_var.sum():.1%} of the variance")

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        model = build_autoencoder(self.n_in, self.latent, self.hidden).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5,
                                                           patience=max(2, patience // 3))
        xva = torch.as_tensor(z_va, dtype=torch.float32, device=self.device)
        tva = torch.as_tensor(t_va, dtype=torch.float32, device=self.device)
        if noise_augment:
            s_clean = torch.as_tensor(train_spec, dtype=torch.float32)
            s_sig = torch.as_tensor(train_noise, dtype=torch.float32)
        else:
            xtr = torch.as_tensor(z_tr, dtype=torch.float32)
            ntr = torch.as_tensor(nz_tr, dtype=torch.float32)
        n_train = len(z_tr)
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = np.inf, None, 0
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_train, generator=gen)
            total = 0.0
            for i in range(0, n_train, batch):
                idx = perm[i:i + batch]
                if noise_augment:          # fresh observation of each clean spectrum
                    sc = s_clean[idx]
                    sn = sc + s_sig[idx] * torch.randn(sc.shape, generator=gen)
                    m = sn.mean(1, keepdim=True)
                    sd = sn.std(1, keepdim=True, correction=0) + EPS
                    inp = ((sn - m) / sd).to(self.device)
                    tgt = ((sc - m) / sd).to(self.device)
                else:
                    tgt = xtr[idx].to(self.device)
                    inp = tgt
                    if denoise > 0:        # optional extra input noise
                        inp = tgt + denoise * ntr[idx].to(self.device) * torch.randn_like(tgt)
                rec, _ = model(inp)
                loss = ((rec - tgt) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            model.eval()
            with torch.no_grad():
                val = ((model(xva)[0] - tva) ** 2).mean().item()
            sched.step(val)
            self.history.append(dict(epoch=ep, train_mse=total / n_train, val_mse=val))
            if val < best - 1e-7:
                best, bad = val, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if ep == 1 or ep % 10 == 0:
                log(f"  epoch {ep:4d}   train MSE {total / n_train:.5f}   val MSE {val:.5f}")
            if bad >= patience:
                log(f"  early stop at epoch {ep} (best val MSE {best:.5f})")
                break
        if best_state is None:
            raise RuntimeError("validation loss was never finite: check the input spectra for NaNs")
        model.load_state_dict(best_state)
        self.ae = model

        # nearest-neighbour banks = embeddings of (one observed version of) the training planets
        for name, apply in (("ae", self._ae_apply), ("pca", self._pca_apply)):
            _, lat = apply(z_tr)
            mu, sd = lat.mean(0), lat.std(0) + 1e-9
            self.lat_stats[name] = (mu, sd)
            self.banks[name] = (lat - mu) / sd
        self._build_nn()

        # What residual does a normal planet leave? Model it per bin as
        #   E[residual^2] = alpha * noise^2 + tau^2
        # alpha: share of the noise the model cannot absorb (from the noisiest third of the
        # validation planets); tau^2: the model's own error in that bin. Residuals are later
        # divided by sqrt(alpha * noise^2 + tau^2), so a normal planet scores ~1 at any SNR.
        noise_level = nz_va.mean(1)
        noisiest = noise_level >= np.quantile(noise_level, 2 / 3)
        quietest = noise_level <= np.quantile(noise_level, 1 / 3)   # model error shows best here
        for name, apply in (("ae", self._ae_apply), ("pca", self._pca_apply)):
            res2 = (z_va - apply(z_va)[0]) ** 2
            v = nz_va ** 2
            alpha = float(np.clip(res2[noisiest].sum() / max(v[noisiest].sum(), EPS), 0.3, 1.2))
            r2q = res2[quietest]
            cut = np.percentile(r2q, 99, axis=0)
            excess = np.where(r2q <= cut, r2q - alpha * v[quietest], np.nan)
            self.alpha[name] = alpha
            self.tau2[name] = np.clip(np.nanmean(excess, axis=0), 1e-6, None)

        # calibrate on validation planets (normal by construction)
        raw = self._raw_scores(val_spec, val_noise)
        for key in ("ae_recon", "ae_knn", "ae_mse", "pca_recon", "pca_knn"):
            v = np.log(raw[key] + EPS)
            med = float(np.median(v))
            mad = float(1.4826 * np.median(np.abs(v - med)) + 1e-9)
            self.calib[key] = (med, mad)
        raw["combined"] = self._combine(raw)
        for m in METHODS:
            self.calib[f"thr_{m}"] = float(np.quantile(raw[m], 0.99))
        self.calib["threshold"] = self.calib["thr_combined"]
        self.calib["fit_seconds"] = round(time.time() - t0, 1)
        self.calib["best_val_mse"] = float(best)
        self.calib["noise_augment"] = bool(noise_augment)
        return self

    def _build_nn(self):
        from sklearn.neighbors import NearestNeighbors
        self._nn = {n: NearestNeighbors(n_neighbors=self.k).fit(b) for n, b in self.banks.items()}

    def _combine(self, raw):
        zs = [(np.log(raw[k] + EPS) - self.calib[k][0]) / self.calib[k][1] for k in COMBINE_KEYS]
        return np.mean(zs, axis=0)

    # -- scoring ----------------------------------------------------------------
    def _raw_scores(self, spectra, noise, mask=None, n_iter: int = 15):
        s = np.asarray(spectra, float)
        n = np.asarray(noise, float)
        if mask is None:
            mask = np.ones(s.shape, bool)
        mask = np.asarray(mask, bool) & np.isfinite(s) & np.isfinite(n) & (n > 0)
        if (mask.sum(1) < 5).any():
            raise ValueError("every spectrum needs at least 5 observed bins")
        s_obs = np.where(mask, s, np.nan)
        n_safe = np.where(mask, n, 1.0)
        start = np.where(mask, s_obs, np.nanmean(s_obs, axis=1, keepdims=True))
        iters = n_iter if (~mask).any() else 1
        out = {"mask": mask}
        for name, apply in (("ae", self._ae_apply), ("pca", self._pca_apply)):
            filled = start.copy()
            for it in range(iters):   # missing bins: fill with the model's own guess, repeat
                mean, scale = filled.mean(1), filled.std(1) + EPS
                z = (filled - mean[:, None]) / scale[:, None]
                rz, lat = apply(z)
                recon = rz * scale[:, None] + mean[:, None]
                if it < iters - 1:
                    filled = np.where(mask, s_obs, recon)
            expected = self.alpha.get(name, 1.0) * (n_safe / scale[:, None]) ** 2 \
                + self.tau2[name][None, :]
            resid = np.where(mask, (z - rz) / np.sqrt(expected), np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[f"{name}_recon"] = np.nanmean(resid ** 2, axis=1)
                out[f"{name}_mse"] = np.nanmean(np.where(mask, (z - rz) ** 2, np.nan), axis=1)
            mu, sd = self.lat_stats[name]
            lat_s = (lat - mu) / sd
            dist, _ = self._nn[name].kneighbors(lat_s)
            out[f"{name}_knn"] = dist.mean(1)
            out[f"{name}_spectrum"] = recon         # reconstruction in transit-depth units
            out[f"{name}_resid"] = resid
            out[f"{name}_latent"] = lat_s
        return out

    def score(self, spectra, noise, mask=None) -> dict:
        """Scores for (N, 52) spectra in transit-depth units. mask=False marks missing bins."""
        raw = self._raw_scores(spectra, noise, mask)
        raw["combined"] = self._combine(raw)
        raw["flag"] = raw["combined"] > self.calib["threshold"]
        return raw

    # -- persistence -------------------------------------------------------------
    def save(self, folder) -> Path:
        import torch
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.ae.state_dict(), folder / "autoencoder.pt")
        np.savez_compressed(folder / "state.npz", pca_mean=self.pca_mean, pca_comp=self.pca_comp,
                            pca_var=self.pca_var,
                            **{f"tau2_{n}": v for n, v in self.tau2.items()},
                            **{f"alpha_{n}": np.array(v) for n, v in self.alpha.items()},
                            **{f"bank_{n}": b for n, b in self.banks.items()},
                            **{f"mu_{n}": v[0] for n, v in self.lat_stats.items()},
                            **{f"sd_{n}": v[1] for n, v in self.lat_stats.items()})
        cfg = dict(latent=self.latent, hidden=list(self.hidden), k=self.k, seed=self.seed,
                   n_in=self.n_in, calib=self.calib)
        (folder / "config.json").write_text(json.dumps(cfg, indent=2))
        pd.DataFrame(self.history).to_csv(folder / "training_history.csv", index=False)
        return folder

    @classmethod
    def load(cls, folder, device: str = "cpu") -> "OddballHunter":
        import torch
        folder = Path(folder)
        cfg = json.loads((folder / "config.json").read_text())
        h = cls(latent=cfg["latent"], hidden=cfg["hidden"], k=cfg["k"], seed=cfg["seed"],
                device=device)
        h.n_in = cfg["n_in"]
        h.calib = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg["calib"].items()}
        h.ae = build_autoencoder(h.n_in, h.latent, h.hidden)
        h.ae.load_state_dict(torch.load(folder / "autoencoder.pt", map_location=device))
        h.ae.to(device)
        st = np.load(folder / "state.npz")
        h.pca_mean, h.pca_comp, h.pca_var = st["pca_mean"], st["pca_comp"], st["pca_var"]
        for n in ("ae", "pca"):
            h.banks[n] = st[f"bank_{n}"]
            h.lat_stats[n] = (st[f"mu_{n}"], st[f"sd_{n}"])
            h.tau2[n] = st[f"tau2_{n}"]
            h.alpha[n] = float(st[f"alpha_{n}"]) if f"alpha_{n}" in st.files else 1.0
        h._build_nn()
        return h


def _standardise(spectra, noise):
    s = np.asarray(spectra, float)
    mean = s.mean(1, keepdims=True)
    scale = s.std(1, keepdims=True) + EPS
    return (s - mean) / scale, np.asarray(noise, float) / scale


# ----------------------------------------------------------------------------
# Fake oddballs
# ----------------------------------------------------------------------------
def _band(wl, width, centre, sigma):
    """Gaussian band (peak 1) averaged over each instrument bin."""
    from scipy.special import erf
    lo, hi = wl - width / 2, wl + width / 2

    def cdf(x):
        return 0.5 * (1 + erf((x - centre) / (sigma * np.sqrt(2))))

    return (cdf(hi) - cdf(lo)) * sigma * np.sqrt(2 * np.pi) / width


def inject(spec, noise, wl, width, kind, rng, renoise: bool = True):
    """Return (new_spectrum, info). Sizes are relative to the planet's own feature
    height A (5th-95th percentile range), so a weak planet gets a weak oddity.
    renoise: give the flattened cloud bins their own noise draw (only needed when the
    input already contains noise; with noise-free input the caller adds noise later)."""
    spec = np.asarray(spec, float)
    a = np.percentile(spec, 95) - np.percentile(spec, 5)
    info = dict(kind=kind, channel="")
    if kind == "absorber":
        prof = _band(wl, width, 4.05, 0.06) + _band(wl, width, 7.35, 0.17)
        prof /= prof.max()
        rel = rng.uniform(0.15, 1.5)
        delta = rel * a * prof
        new = spec + delta
    elif kind == "haze":
        prof = (wl / wl.min()) ** (-rng.uniform(4, 8))
        prof /= prof.max()
        rel = rng.uniform(0.15, 1.5)
        delta = rel * a * prof
        new = spec + delta
    elif kind == "cloud":
        rel = rng.uniform(0.2, 0.8)                      # fraction of the features hidden
        level = np.percentile(spec, 5) + rel * a
        below = spec < level
        delta = np.where(below, level - spec, 0.0)
        flat = level + rng.normal(0, noise) if renoise else np.full_like(spec, level)
        new = np.where(below, flat, spec)
    elif kind == "offset":
        ch = ariel_channels(wl)
        names = [c for c in dict.fromkeys(ch) if (ch == c).sum() >= 3]
        info["channel"] = str(rng.choice(names))
        rel = rng.uniform(0.1, 0.8)
        delta = np.where(ch == info["channel"], rng.choice([-1, 1]) * rel * a, 0.0)
        new = spec + delta
    else:
        raise ValueError(kind)
    info["rel_size"] = float(rel)
    info["snr"] = float(np.sqrt(np.sum((delta / noise) ** 2)))   # how many sigma the oddity is
    return new, info


def build_test_set(spectra, noise, wl, width, frac: float = 0.5, seed: int = 1,
                   add_noise: bool = False):
    """Half of the test planets stay normal; the other half get one oddity each.
    add_noise: the input spectra are noise-free, so after injecting, every spectrum
    (normal or not) gets one N(0, noise) draw, like a real observation."""
    rng = np.random.default_rng(seed)
    n = len(spectra)
    perm = rng.permutation(n)
    n_odd = int(round(frac * n))
    kinds = np.array([ANOMALY_TYPES[i % len(ANOMALY_TYPES)] for i in range(n_odd)])
    rng.shuffle(kinds)
    x = np.array(spectra, float, copy=True)
    kind = np.full(n, "normal", dtype=object)
    snr = np.zeros(n)
    rel = np.full(n, np.nan)
    chan = np.full(n, "", dtype=object)
    for i, k in zip(perm[:n_odd], kinds):
        x[i], info = inject(spectra[i], noise[i], wl, width, k, rng, renoise=not add_noise)
        kind[i], snr[i], rel[i], chan[i] = k, info["snr"], info["rel_size"], info["channel"]
    if add_noise:
        x = x + rng.normal(0.0, noise)
    return x, (kind != "normal").astype(int), kind.astype(str), snr, rel, chan.astype(str)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def _recall_at_fpr(labels, s, fpr_max=0.01) -> float:
    """Share of oddballs caught when exactly 1% of the normal test planets are flagged."""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, s)
    return float(tpr[fpr <= fpr_max].max())


def evaluate(scores: dict, labels, kinds, calib) -> pd.DataFrame:
    """recall_1pct_*: threshold from the validation planets (what you would use in practice);
    matched_recall_*: threshold set so that exactly 1% of normal test planets are flagged
    (the fair way to compare methods)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rows = []
    for m in METHODS:
        s = scores[m]
        thr = calib[f"thr_{m}"]
        row = dict(method=m, label=METHOD_LABELS[m],
                   auc_all=roc_auc_score(labels, s), ap_all=average_precision_score(labels, s),
                   matched_recall_all=_recall_at_fpr(labels, s),
                   recall_1pct_all=float(np.mean(s[labels == 1] > thr)),
                   false_alarm_rate_test=float(np.mean(s[labels == 0] > thr)))
        for k in ANOMALY_TYPES:
            sel = (kinds == "normal") | (kinds == k)
            if (kinds == k).any():
                row[f"auc_{k}"] = roc_auc_score(labels[sel], s[sel])
                row[f"matched_recall_{k}"] = _recall_at_fpr(labels[sel], s[sel])
                row[f"recall_1pct_{k}"] = float(np.mean(s[kinds == k] > thr))
        rows.append(row)
    return pd.DataFrame(rows)


def recall_vs_snr(flag, kinds, snr, n_bins: int = 8, min_count: int = 10) -> pd.DataFrame:
    """Share of oddballs flagged in quantile bins of their injected signal-to-noise."""
    rows = []
    for k in ANOMALY_TYPES:
        sel = kinds == k
        if sel.sum() < min_count:
            continue
        nb = int(max(1, min(n_bins, sel.sum() // min_count)))
        edges = np.unique(np.quantile(snr[sel], np.linspace(0, 1, nb + 1)))
        b = np.clip(np.digitize(snr[sel], edges[1:-1]), 0, max(0, len(edges) - 2))
        for j in range(max(1, len(edges) - 1)):
            inb = b == j
            if inb.any():
                rows.append(dict(kind=k, snr_lo=float(edges[j]), snr_hi=float(edges[min(j + 1, len(edges) - 1)]),
                                 snr_median=float(np.median(snr[sel][inb])), n=int(inb.sum()),
                                 recall=float(np.mean(flag[sel][inb]))))
    return pd.DataFrame(rows)


def metrics_markdown(df: pd.DataFrame) -> str:
    kinds = [k for k in ANOMALY_TYPES if f"auc_{k}" in df]

    def table(title, cols, heads, pct):
        lines = [title, "", "| " + " | ".join(["Method"] + heads) + " |",
                 "|" + "---|" * (len(heads) + 1)]
        for _, r in df.iterrows():
            vals = [f"{100 * r[c]:.1f}%" if pct else f"{r[c]:.3f}" for c in cols]
            lines.append("| " + " | ".join([r["label"]] + vals) + " |")
        return "\n".join(lines)

    t1 = table("Table 1. AUC (1.0 = every oddball scores above every normal planet)",
               ["auc_all"] + [f"auc_{k}" for k in kinds], ["All"] + kinds, pct=False)
    t2 = table("Table 2. Share of oddballs caught when 1% of normal test planets are flagged",
               ["matched_recall_all"] + [f"matched_recall_{k}" for k in kinds],
               ["All"] + kinds, pct=True)
    t3 = table("Table 3. In practice: threshold fixed on validation planets (99th percentile)",
               ["recall_1pct_all", "false_alarm_rate_test"],
               ["Oddballs caught", "Normal test planets flagged"], pct=True)
    return "\n\n".join([t1, t2, t3])


# ----------------------------------------------------------------------------
# Real spectra
# ----------------------------------------------------------------------------
def score_real(hunter: OddballHunter, real, min_coverage: float = 0.5):
    keep = real.coverage >= min_coverage
    if not keep.any():
        return None, None
    sub = real.subset(keep)
    depth = np.where(sub.mask, sub.depth, 0.0)
    err = np.where(sub.mask, sub.err, 1.0)
    sc = hunter.score(depth, err, sub.mask)
    resid = np.abs(np.nan_to_num(sc["ae_resid"], nan=0.0))
    j = resid.argmax(1)
    table = sub.meta.copy()
    table["combined"] = sc["combined"]
    table["flag"] = sc["flag"]
    table["ae_recon"] = sc["ae_recon"]
    table["ae_knn"] = sc["ae_knn"]
    table["oddest_wl_um"] = sub.wl[j]
    table["oddest_resid_sigma"] = sc["ae_resid"][np.arange(len(j)), j]
    order = np.argsort(-table["combined"].to_numpy())
    arrays = dict(depth=sub.depth[order], err=sub.err[order], mask=sub.mask[order],
                  recon=sc["ae_spectrum"][order], resid=sc["ae_resid"][order], wl=sub.wl)
    return table.iloc[order].reset_index(drop=True), arrays


def per_planet(table: pd.DataFrame) -> pd.DataFrame:
    """One row per planet: its highest-scoring spectrum, plus how many spectra it has."""
    t = table.copy()
    t["n_spectra"] = t.groupby("pl_name")["spec_id"].transform("count")
    best = t.sort_values("combined", ascending=False).drop_duplicates("pl_name")
    return best.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Figures (static, light background; palette slots validated in order)
# ----------------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NORMAL = "#a3a3a3"
TYPE_COLOR = dict(zip(ANOMALY_TYPES, SLOTS[:4]))
TYPE_MARKER = dict(zip(ANOMALY_TYPES, ["o", "s", "^", "D"]))
ROC_METHODS = ("combined", "ae_knn", "ae_recon", "pca_recon")


def _style():
    import matplotlib as mpl
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": INK2,
        "text.color": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round", "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _ref_line(ax, x=None, y=None, text="", at=1.0, side="right"):
    """Reference line: dashed, secondary ink, labelled with its name and number."""
    kw = dict(color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=1)
    if x is not None:
        ax.axvline(x, **kw)
        if text:
            dx = 3 if side == "right" else -3
            ax.annotate(text, (x, at), xycoords=("data", "axes fraction"),
                        xytext=(dx, -2 if at > .5 else 2), textcoords="offset points",
                        va="top" if at > .5 else "bottom", ha="left" if side == "right" else "right",
                        fontsize=7.5, color=INK2)
    else:
        ax.axhline(y, **kw)
        if text:
            ax.annotate(text, (at, y), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                        textcoords="offset points", va="bottom", ha="right", fontsize=7.5, color=INK2)


def _log_ticks(ax, axis="x", candidates=(1, 3, 10, 30, 100, 300, 1000, 3000, 10000), fmt=None):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    a = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    ticks = [t for t in candidates if lo <= t <= hi]
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(fmt or (lambda v, _: f"{v:g}")))
    a.set_minor_locator(NullLocator())


def _short_inst(s) -> str:
    """'Near Infrared Spectrograph (NIRSpec) - PRISM' -> 'NIRSpec PRISM'."""
    s = str(s)
    if s in ("", "nan", "None"):
        return ""
    m = re.search(r"\(([^)]+)\)", s)
    base = m.group(1) if m else s
    suffix = s.split(" - ", 1)[1].strip() if " - " in s else ""
    return f"{base} {suffix}".strip()


def _wl_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.5, 8.2)
    _log_ticks(ax, "x", (0.6, 1, 2, 3, 5, 7))
    ax.set_xlabel("Wavelength (µm)")


def figure_main(ev: dict, metrics: pd.DataFrame, curve: pd.DataFrame, calib: dict,
                path: Path, mock: bool = False):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    _style()
    labels, kinds = ev["labels"], ev["kinds"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    (a, b), (c, d) = axes

    # (a) ROC on a log false-alarm axis: the low-FPR end is what a follow-up budget uses
    n_norm = max(1, int((labels == 0).sum()))
    low_fpr_tpr = 0.0
    for m, col in zip(ROC_METHODS, SLOTS):
        fpr, tpr, _ = roc_curve(labels, ev[m])
        low_fpr_tpr = max(low_fpr_tpr, float(np.interp(0.005, fpr, tpr)))
        auc = float(metrics.loc[metrics.method == m, "auc_all"].iloc[0])
        a.plot(np.clip(fpr, 0.5 / n_norm, 1), tpr, color=col,
               label=f"{METHOD_LABELS[m].split(' (')[0]}  (AUC {auc:.3f})")
    a.set_xscale("log")
    a.set_xlim(max(1e-3, 0.5 / n_norm), 1)
    a.set_ylim(0, 1.01)
    _log_ticks(a, "x", (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1),
               fmt=lambda v, _: f"{100 * v:g}%")
    _ref_line(a, x=0.01, text="1% false alarms", at=1.0 if low_fpr_tpr < 0.6 else 0.0,
              side="left")
    a.set_xlabel("False-alarm rate (normal planets flagged)")
    a.set_ylabel("Share of oddballs caught")
    a.set_title("(a) Which score finds the oddballs?")
    a.legend(loc="lower right")

    # (b) detection vs. strength of the oddity (quantile bins per kind)
    for k in ANOMALY_TYPES:
        cur = curve[curve.kind == k]
        if len(cur):
            b.plot(cur.snr_median, cur.recall, color=TYPE_COLOR[k], marker=TYPE_MARKER[k],
                   ms=5.5, mec="white", mew=1.0, label=ANOMALY_LABELS[k])
    b.set_xscale("log")
    b.set_ylim(0, 1.03)
    if len(curve):
        lo, hi = curve.snr_median.min(), curve.snr_median.max()
        b.set_xlim(lo / 1.5, hi * 1.5)
    _log_ticks(b, "x", (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 5000))
    b.set_xlabel("Size of the injected oddity (total signal-to-noise, σ)")
    b.set_ylabel("Share caught at the 1% false-alarm threshold")
    b.set_title("(b) How strong must an oddity be to be caught?")
    b.legend(loc="best")

    # (c) combined score per category, threshold as reference line
    cats = ["normal"] + list(ANOMALY_TYPES)
    data = [ev["combined"][kinds == k] for k in cats]
    pos = np.arange(len(cats))[::-1]
    box_kw = dict(positions=pos, widths=0.5, whis=(5, 95), showfliers=False, patch_artist=True,
                  medianprops=dict(color=INK, lw=1.4))
    try:
        bp = c.boxplot(data, orientation="horizontal", **box_kw)
    except TypeError:                      # matplotlib < 3.10
        bp = c.boxplot(data, vert=False, **box_kw)
    for patch, k in zip(bp["boxes"], cats):
        col = NORMAL if k == "normal" else TYPE_COLOR[k]
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
    for key in ("whiskers", "caps"):
        for line in bp[key]:
            line.set_color(AXIS)
    c.set_yticks(pos)
    c.set_yticklabels(["Normal planets"] + [ANOMALY_LABELS[k] for k in ANOMALY_TYPES])
    lo = min(np.percentile(x, 5) for x in data if len(x))
    hi = max(np.percentile(x, 95) for x in data if len(x))
    c.set_xlim(lo - 0.5, hi + 0.28 * (hi - lo) + 1)
    thr = calib["threshold"]
    _ref_line(c, x=thr, text=f"flag threshold {thr:.1f}")
    for p, k, x in zip(pos, cats, data):
        if len(x):
            c.annotate(f"{100 * np.mean(x > thr):.0f}% flagged", (1.0, p),
                       xycoords=("axes fraction", "data"), xytext=(-2, 0),
                       textcoords="offset points", ha="right", va="center", fontsize=7.5, color=INK2)
    c.set_xlabel("Combined oddball score (box 25–75%, whiskers 5–95%)")
    c.set_title("(c) Score by kind of oddity")
    c.grid(axis="y", visible=False)

    # (d) where in wavelength each kind shows up: RMS of the weighted residual per bin
    r = ev["ae_resid"]
    wl = ev["wl"]
    for k, col in [("normal", NORMAL)] + [(k, TYPE_COLOR[k]) for k in ANOMALY_TYPES]:
        sel = kinds == k
        if sel.any():
            rms = np.sqrt(np.nanmean(r[sel] ** 2, axis=0))
            d.plot(wl, rms, color=col, lw=1.6 if k != "normal" else 2.2,
                   label="Normal planets" if k == "normal" else ANOMALY_LABELS[k])
    d.set_yscale("log")
    _wl_axis(d)
    ylo, yhi = d.get_ylim()
    d.set_ylim(ylo, yhi * 12)            # headroom for the legend
    _log_ticks(d, "y", (0.3, 1, 3, 10, 30, 100, 300, 1000, 3000))
    d.set_ylabel("Typical residual (RMS, σ)")
    d.set_title("(d) Where in the spectrum each oddity shows up")
    d.legend(loc="upper left", ncol=3, fontsize=7.5, columnspacing=1.2)

    title = "Oddball hunter on held-out ABC planets with injected oddities"
    if mock:
        title += "   [MOCK DATA - pipeline test only]"
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _spectrum_panel(ax_top, ax_res, wl, obs, err, recon, resid, clean=None, mask=None):
    m = np.ones(len(wl), bool) if mask is None else np.asarray(mask, bool)
    ppm = 1e6
    base = np.nanmean(np.where(m, obs, np.nan))
    if clean is not None:
        ax_top.plot(wl, (clean - base) * ppm, color=SLOTS[1], lw=1.2, label="Before injection")
    if m.all():
        ax_top.plot(wl, (recon - base) * ppm, color=SLOTS[0], lw=1.6, label="AE reconstruction")
    else:   # outside the observed range the curve is only the model's guess: draw it lighter
        ax_top.plot(wl, (recon - base) * ppm, color=SLOTS[0], lw=1.6, alpha=0.3)
        span = (wl >= wl[m].min()) & (wl <= wl[m].max())
        ax_top.plot(wl[span], (recon[span] - base) * ppm, color=SLOTS[0], lw=1.6,
                    label="AE reconstruction")
    ax_top.errorbar(wl[m], (obs[m] - base) * ppm, yerr=err[m] * ppm, fmt="o", ms=3.2, color=INK,
                    ecolor=AXIS, elinewidth=0.8, capsize=0, label="Observed", zorder=3)
    r = np.nan_to_num(np.asarray(resid, float))
    big = m & (np.abs(r) > 3)
    ax_res.vlines(wl[m & ~big], 0, r[m & ~big], color=AXIS, lw=1.4)
    ax_res.vlines(wl[big], 0, r[big], color=INK, lw=1.4)
    ax_res.plot(wl[big], r[big], "o", ms=3.2, color=INK, zorder=3)
    for y in (-3, 3):
        ax_res.axhline(y, color=INK2, lw=1.0, ls=(0, (5, 3)))
    ax_top.set_ylabel("Depth − mean (ppm)")
    ax_res.set_ylabel("Residual (σ)")
    _wl_axis(ax_res)
    ax_top.tick_params(labelbottom=False)


def figure_examples(ev: dict, wl, path: Path, mock: bool = False):
    import matplotlib.pyplot as plt
    _style()
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4), sharex="col",
                             gridspec_kw=dict(height_ratios=[3, 1.3]))
    for col, k in enumerate(ANOMALY_TYPES):
        idx = np.flatnonzero(ev["kinds"] == k)
        if not len(idx):
            axes[0, col].set_visible(False)
            axes[1, col].set_visible(False)
            continue
        snr = ev["snr"][idx]
        pick = np.argmin(np.abs(snr - np.median(snr)))     # a typical case, not the best one
        i = idx[pick]
        _spectrum_panel(axes[0, col], axes[1, col], wl, ev["x"][i], ev["noise"][i],
                        ev["ae_recon_spec"][i], ev["ae_resid"][i], clean=ev["clean"][i])
        flag = "flagged" if ev["combined"][i] > ev["threshold"] else "missed"
        axes[0, col].set_title(f"{ANOMALY_LABELS[k]}\n{snr[pick]:.0f}σ injected · "
                               f"score {ev['combined'][i]:.1f} ({flag})", fontsize=9)
        if col:
            axes[0, col].set_ylabel("")
            axes[1, col].set_ylabel("")
    axes[0, 0].legend(loc="upper left", fontsize=7.5)
    title = "Typical injected oddballs (median strength per kind): the residual shows where it is odd"
    if mock:
        title += "   [MOCK DATA]"
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def figure_real(table: pd.DataFrame, arrays: dict, threshold: float, path: Path,
                top: int = 15, mock: bool = False):
    import matplotlib.pyplot as plt
    _style()
    t = table.head(top)
    fig = plt.figure(figsize=(13, max(4.2, 0.32 * len(t) + 1.8)))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[3, 1.3])
    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(t))[::-1]
    def _name(r):
        inst = _short_inst(r.instrument)
        label = f"{r.pl_name}  ·  {inst}" if inst else str(r.pl_name)
        n = getattr(r, "n_spectra", 1)
        return label + (f"  ({n} spectra)" if n and n > 1 else "")
    names = [_name(r) for r in t.itertuples()]
    # a z-score has no natural zero baseline, so dots, not bars
    ax.hlines(y, 0, t["combined"], color=AXIS, lw=1.0, zorder=1)
    ax.plot(t["combined"], y, "o", ms=6.5, color=SLOTS[0], mec="white", mew=1.2, zorder=3)
    for yy, v in zip(y, t["combined"]):
        ax.annotate(f"{v:.1f}", (v, yy), xytext=(7 if v >= 0 else -7, 0),
                    textcoords="offset points", va="center", ha="left" if v >= 0 else "right",
                    fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    _ref_line(ax, x=0.0, text="typical normal planet", at=0.0)
    _ref_line(ax, x=threshold, text=f"flag threshold {threshold:.1f}")
    xs = np.r_[t["combined"].to_numpy(), threshold, 0.0]
    ax.set_xlim(xs.min() - 0.6, xs.max() + 0.25 * (xs.max() - xs.min()) + 0.6)
    ax.set_ylim(-0.8, len(t) - 0.2)
    ax.set_xlabel("Combined oddball score")
    ax.set_title(f"(a) Oddest real planets (top {len(t)} of {len(table)}; best spectrum each)")
    ax.grid(axis="y", visible=False)

    a1 = fig.add_subplot(gs[0, 1])
    a2 = fig.add_subplot(gs[1, 1], sharex=a1)
    m = arrays["mask"][0]
    _spectrum_panel(a1, a2, arrays["wl"], np.nan_to_num(arrays["depth"][0]),
                    np.nan_to_num(arrays["err"][0], nan=1.0), arrays["recon"][0],
                    arrays["resid"][0], mask=m)
    a1.legend(loc="upper left", fontsize=7.5)
    r0 = table.iloc[0]
    a1.set_title(f"(b) #1: {r0.pl_name} ({_short_inst(r0.instrument)}) · largest residual at "
                 f"{r0.oddest_wl_um:.2f} µm", fontsize=9)
    title = "Real NASA spectra ranked by the oddball hunter (binned to the Ariel grid)"
    if mock:
        title += "   [MOCK DATA]"
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def make_figures(out: Path):
    ev = dict(np.load(out / "eval_arrays.npz", allow_pickle=False))
    summary = json.loads((out / "summary.json").read_text())
    mock = summary.get("mock", False)
    metrics = pd.read_csv(out / "metrics.csv")
    curve = pd.read_csv(out / "recall_vs_snr.csv")
    calib = summary["calib"]
    ev["threshold"] = calib["threshold"]
    figure_main(ev, metrics, curve, calib, out / "fig_oddball_main.png", mock)
    figure_examples(ev, ev["wl"], out / "fig_oddball_examples.png", mock)
    if (out / "real_ranking.csv").exists() and (out / "real_arrays.npz").exists():
        table = pd.read_csv(out / "real_ranking.csv")
        arrays = dict(np.load(out / "real_arrays.npz", allow_pickle=False))
        figure_real(per_planet(table), arrays, calib["threshold"], out / "fig_real_oddballs.png",
                    mock=mock)
    log(f"  figures written to {out}")


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)

    abc = load_abc(args.data)
    mock = abc.source.startswith("MOCK") or args.mock
    ratio = noise_check(abc.spectra, abc.noise, abc.wl)
    add = (ratio < 0.4) if args.add_noise == "auto" else (args.add_noise == "yes")
    log(f"Noise check: neighbouring-bin differences / expected noise = {ratio:.2f} "
        f"(a spectrum that contains noise gives about 0.67 or more)")
    if add:
        log("  -> the ABC spectra are noise-free models: every validation/test spectrum gets one "
            "Ariel noise draw (instrument_noise), training adds a fresh draw to every batch")
        snr = abc.spectra.std(1) / np.median(abc.noise, 1)
    else:
        log("  -> the spectra already contain noise: used as they are")
        snr = abc.feature_snr()
    keep = snr >= args.min_snr
    log(f"ABC: {len(abc)} spectra; {keep.sum()} ({keep.mean():.0%}) have feature SNR >= {args.min_snr}")
    tr = abc.subset(keep & (abc.split == "train"))
    va = abc.subset(keep & (abc.split == "val"))
    te = abc.subset(keep & (abc.split == "test"))
    if args.max_train and len(tr) > args.max_train:
        tr = tr.subset(np.random.default_rng(args.seed).choice(len(tr), args.max_train, replace=False))
    log(f"  train {len(tr)}  val {len(va)}  test {len(te)}  (split by star system)  device={device}")

    log("Training PCA + autoencoder on normal planets ...")
    hunter = OddballHunter(latent=args.latent, k=args.k, seed=args.seed, device=device)
    rng = np.random.default_rng(args.seed + 7)
    va_obs = va.spectra + rng.normal(0.0, va.noise) if add else va.spectra
    hunter.fit(tr.spectra, tr.noise, va_obs, va.noise, epochs=args.epochs, batch=args.batch,
               lr=args.lr, patience=args.patience, denoise=args.denoise, noise_augment=add,
               val_clean=va.spectra if add else None)
    hunter.save(out / "model")
    log(f"  threshold (99th pct of validation planets): {hunter.calib['threshold']:.2f}")

    log("Injecting fake oddballs into test planets and scoring ...")
    x, labels, kinds, inj_snr, rel, chan = build_test_set(te.spectra, te.noise, abc.wl, abc.width,
                                                          frac=0.5, seed=args.seed + 1,
                                                          add_noise=add)
    sc = hunter.score(x, te.noise)
    metrics = evaluate(sc, labels, kinds, hunter.calib)
    curve = recall_vs_snr(sc["flag"], kinds, inj_snr)
    metrics.to_csv(out / "metrics.csv", index=False)
    curve.to_csv(out / "recall_vs_snr.csv", index=False)
    md = metrics_markdown(metrics)
    (out / "metrics.md").write_text(md + "\n")
    per = pd.DataFrame(dict(planet_id=te.planet_id, system_id=te.system_id, kind=kinds,
                            injected_snr=inj_snr, injected_rel_size=rel, offset_channel=chan,
                            **{m: sc[m] for m in METHODS}, flag=sc["flag"]))
    per.to_csv(out / "test_scores.csv", index=False)
    np.savez_compressed(out / "eval_arrays.npz", wl=abc.wl, x=x, clean=te.spectra, noise=te.noise,
                        labels=labels, kinds=kinds, snr=inj_snr,
                        ae_recon_spec=sc["ae_spectrum"], ae_resid=sc["ae_resid"],
                        ae_latent=sc["ae_latent"],
                        **{m: sc[m] for m in METHODS})
    summary = dict(
        mock=bool(mock), data=str(args.data), n_spectra=len(abc), n_kept=int(keep.sum()),
        noise_check=round(float(ratio), 3), noise_added=bool(add),
        min_snr=args.min_snr, n_train=len(tr), n_val=len(va), n_test=len(te),
        n_test_oddballs=int(labels.sum()), latent=args.latent, k=args.k, epochs_run=len(hunter.history),
        pca_explained=float(hunter.pca_var.sum()),
        calib={k: (list(v) if isinstance(v, tuple) else v) for k, v in hunter.calib.items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log("\n" + md + "\n")

    if args.real:
        try:
            real = load_real(args.data)
        except FileNotFoundError:
            real = None
            log("  no real spectra in --data (run spectra_loader.py build with --nasa)")
        if real is not None and len(real):
            table, arrays = score_real(hunter, real, args.min_coverage)
            if table is not None:
                table.to_csv(out / "real_ranking.csv", index=False)
                planets = per_planet(table)
                planets.to_csv(out / "real_ranking_by_planet.csv", index=False)
                np.savez_compressed(out / "real_arrays.npz", **arrays)
                log(f"Real spectra scored: {len(table)} spectra of {len(planets)} planets "
                    f"(coverage >= {args.min_coverage:.0%}); {int(table.flag.sum())} spectra above "
                    f"the threshold. Top 8 planets (best spectrum each):")
                show = planets.head(8)[["pl_name", "n_spectra", "coverage", "combined",
                                        "oddest_wl_um"]]
                log(show.to_string(index=False))
    make_figures(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extension 4: oddball hunter")
    ap.add_argument("--data", default="data/shared", help="folder from spectra_loader.py build")
    ap.add_argument("--out", default="results/oddball")
    ap.add_argument("--real", action="store_true", help="also rank real NASA spectra")
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from saved results")
    ap.add_argument("--min-snr", type=float, default=3.0, help="feature SNR cut for 'normal'")
    ap.add_argument("--min-coverage", type=float, default=0.5,
                    help="real spectra need data in this fraction of the 52 bins")
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--k", type=int, default=10, help="neighbours for the kNN distance")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--denoise", type=float, default=0.0,
                    help="extra input noise (x sigma) while training; 0 = plain AE")
    ap.add_argument("--add-noise", choices=["auto", "yes", "no"], default="auto",
                    help="add an Ariel noise draw to noise-free model spectra (auto = detect)")
    ap.add_argument("--max-train", type=int, default=0, help="subsample training set (quick runs)")
    ap.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU), cuda or auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true", help="label figures as mock data")
    args = ap.parse_args(argv)
    if args.figures_only:
        make_figures(Path(args.out))
    else:
        run(args)


if __name__ == "__main__":
    main()
