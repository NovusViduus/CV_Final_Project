"""
Extension 1: raw Ariel detector frames -> transit depth at 283 wavelengths.

  1. calibrate     ADC, bad pixels, linearity, dark, read pairs (CDS), flat field
  2. track jitter  Lucas-Kanade optical flow against the mean frame, then a Kalman smoother
  3. fit transit   transit shape from the white light curve, then one depth per wavelength
  4. PCA           pull noisy spectra towards the shapes seen in the training planets
  5. CNN           small 1D network that corrects the PCA spectrum and gives an error bar

Steps 1 to 3 run per planet (process_planet). Steps 4 and 5 learn from many planets (learn).
"""

import multiprocessing
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.stats import sigma_clip
from scipy.ndimage import binary_dilation, generic_filter
from scipy.optimize import least_squares

SENSORS = {"AIRS-CH0": (32, 356), "FGS1": (32, 32)}
ROI = slice(10, 22)  # rows (and FGS1 columns) that hold the star
EDGE = np.r_[0:5, 27:32]  # rows used for the background
N_BINS = 187  # time bins kept per visit
FGS_WIDTH = 0.2  # FGS1 covers 0.6 to 0.8 micron
MIN_TRAIN = 20  # fewer training planets than this and steps 4 and 5 make no sense
MODELS = ["Baseline", "+ jitter", "+ PCA", "+ CNN"]


# 0. files -------------------------------------------------------------------------------------
def find_data():
    """Folder of the competition data inside a Kaggle notebook."""
    for pattern in ("*/adc_info.csv", "*/*/adc_info.csv"):
        for hit in sorted(Path("/kaggle/input").glob(pattern)):
            if (hit.parent / "train_star_info.csv").exists():
                return hit.parent
    raise FileNotFoundError(
        "Ariel data not found. In Kaggle use Add Input > Competitions > ariel-data-challenge-2025"
    )


def load_tables(root):
    root = Path(root)
    wl = pd.read_csv(root / "wavelengths.csv").to_numpy(float).ravel()
    return dict(
        root=root,
        wl=wl,
        width=np.r_[FGS_WIDTH, np.gradient(wl[1:])],
        truth=pd.read_csv(root / "train.csv").set_index("planet_id"),
        star=pd.read_csv(root / "train_star_info.csv").set_index("planet_id"),
        adc=pd.read_csv(root / "adc_info.csv").iloc[0],
        axis=pd.read_parquet(root / "axis_info.parquet"),
    )


def airs_columns(tables):
    """Detector column of each of the 282 AIRS wavelengths."""
    axis = tables["axis"]["AIRS-CH0-axis2-um"].dropna().to_numpy()
    cols = np.abs(axis[None] - tables["wl"][1:, None]).argmin(1)
    if np.abs(axis[cols] - tables["wl"][1:]).max() > 0.01 or len(set(cols)) != len(cols):
        raise ValueError("the AIRS wavelength axis does not match wavelengths.csv")
    return cols


# 1. calibration -------------------------------------------------------------------------------
def calibrate(folder, sensor, visit, tables, cols=slice(None), chunk=2000):
    """Calibrated frames after CDS, shape (pairs, rows, cols). Bad pixels are NaN."""
    folder, shape = Path(folder), SENSORS[sensor]

    def cal(name, lead=()):
        x = pd.read_parquet(folder / f"{sensor}_calibration_{visit}" / f"{name}.parquet")
        return x.to_numpy().reshape(*lead, *shape)[..., cols]

    raw = pd.read_parquet(folder / f"{sensor}_signal_{visit}.parquet").to_numpy()
    raw = raw.reshape(-1, *shape)
    dark = cal("dark").astype(np.float32)
    flat = cal("flat").astype(np.float32)
    coef = cal("linear_corr", (6,)).astype(np.float32)
    bad = cal("dead").astype(bool) | np.ma.getmaskarray(sigma_clip(dark, sigma=5, maxiters=5))
    flat[bad] = np.nan
    gain = float(tables["adc"][f"{sensor}_adc_gain"])
    offset = float(tables["adc"][f"{sensor}_adc_offset"])
    # each pair is a short read then a long one, so the dark differs by the extra exposure time
    extra = 4.5 if sensor == "AIRS-CH0" else 0.1

    out = np.empty((len(raw) // 2, *dark.shape), np.float32)
    for a in range(0, len(out), chunk):
        b = min(a + chunk, len(out))
        x = raw[2 * a : 2 * b][..., cols].astype(np.float32) / gain + offset
        np.clip(x, 0, None, out=x)
        y = np.broadcast_to(coef[-1], x.shape).copy()
        for c in coef[-2::-1]:  # Horner, coefficients are stored from low to high order
            y *= x
            y += c
        out[a:b] = (y[1::2] - y[0::2] - dark * extra) / flat
    return out


# 2. jitter ------------------------------------------------------------------------------------
def optical_flow(frames):
    """Shift (dy, dx) in pixels of every frame against the mean frame, one step of Lucas-Kanade.

    The star gets dimmer in transit, which breaks the constant brightness rule of plain
    Lucas-Kanade. So the fit also has a free brightness and a free background per frame.
    """
    ref = frames.mean(0)  # a bad pixel is NaN in every frame
    bad = ~np.isfinite(ref)
    if bad.any():
        ref = np.where(bad, generic_filter(ref, np.nanmedian, size=3), ref)
        ref = np.where(np.isfinite(ref), ref, np.nanmedian(ref))
    gy, gx = np.gradient(ref)
    use = ~binary_dilation(bad, iterations=1)  # gradients next to a bad pixel are not safe
    m = np.stack([ref[use], gy[use], gx[use], np.ones(use.sum())], 1).astype(float)
    # photon noise grows with flux. The floor is tied to the star, because the empty background
    # can be zero or below after the dark is subtracted, and weights must stay positive
    w = 1 / np.maximum(ref[use], 0.02 * ref[use].max())
    solve = np.linalg.solve((m * w[:, None]).T @ m, (m * w[:, None]).T)
    a, cy, cx, _ = solve @ frames[:, use].T.astype(float)
    return np.stack([-cy / a, -cx / a], 1)


def kalman_smooth(z):
    """Random walk Kalman filter and backward smoother for one noisy track.

    The two noise levels come from the data: for a random walk seen through noise,
    var(step) = q + 2r and cov(step, next step) = -r.
    """
    step = np.diff(z)
    r = max(-np.mean((step[1:] - step.mean()) * (step[:-1] - step.mean())), 1e-3 * step.var())
    q = max(step.var() - 2 * r, 1e-6 * r)
    if not r > 0:
        return z.copy()
    x, p = np.empty_like(z), np.empty_like(z)
    x[0], p[0] = z[0], r
    for i in range(1, len(z)):
        prior = p[i - 1] + q
        gain = prior / (prior + r)
        x[i] = x[i - 1] + gain * (z[i] - x[i - 1])
        p[i] = (1 - gain) * prior
    for i in range(len(z) - 2, -1, -1):
        x[i] += p[i] / (p[i] + q) * (x[i + 1] - x[i])
    return x


# 3. light curves and the transit fit ----------------------------------------------------------
def bin_time(x, n):
    """Mean over n equal blocks of the first axis. Left over frames at the end are dropped."""
    size = len(x) // n
    return x[: n * size].reshape(n, size, *x.shape[1:]).mean(1)


def light_curves(folder, visit, tables):
    """Binned light curves and jitter of one visit, plus a few frames for the figures."""
    airs = calibrate(folder, "AIRS-CH0", visit, tables, airs_columns(tables))
    # AIRS gives only the vertical shift. Its columns are wavelengths, so there the planet's own
    # spectrum looks like a sideways shift during transit and would be "corrected" away.
    track_airs = optical_flow(airs)[:, :1]
    flux_airs = np.nanmean(airs[:, ROI], 1) - np.nanmean(airs[:, EDGE], (1, 2))[:, None]
    n_pairs, frame_airs = len(airs), airs[:200].mean(0)
    del airs
    fgs = calibrate(folder, "FGS1", visit, tables)
    flux_fgs = np.nanmean(fgs[:, ROI, ROI], (1, 2)) - np.nanmean(fgs[:, EDGE], (1, 2))
    # FGS1 is 12 times faster than AIRS: average it to the AIRS cadence before tracking
    images = bin_time(fgs, n_pairs)
    del fgs
    track_fgs = optical_flow(images)

    raw = np.concatenate([track_fgs, track_airs], 1)  # FGS1 dy, FGS1 dx, AIRS dy
    smooth = np.stack([kalman_smooth(c) for c in raw.T], 1)
    n = min(N_BINS, n_pairs)
    hours = tables["axis"]["AIRS-CH0-axis0-h"].dropna().to_numpy()[: 2 * n_pairs]
    return dict(
        time=bin_time(hours.reshape(-1, 2).mean(1), n),
        flux=np.c_[bin_time(flux_fgs, n), bin_time(flux_airs, n)].astype(np.float32),
        jitter=bin_time(smooth, n),
        track_raw=raw[:600].astype(np.float32),
        track_smooth=smooth[:600].astype(np.float32),
        frame_airs=frame_airs,
        frame_fgs=images[:20].mean(0),
    )


def blocked_light(hours, star, t0, k, u, rings=400):
    """Share of the starlight hidden by a planet of radius k (in star radii), linear limb law."""
    phase = 2 * np.pi * (hours - t0) / (24 * star["P"])
    cos_i = np.cos(np.radians(star["i"]))
    z = star["sma"] * np.sqrt(np.sin(phase) ** 2 + (cos_i * np.cos(phase)) ** 2)[:, None]
    r = (np.arange(rings) + 0.5) / rings
    cosine = (r**2 + z**2 - k**2) / (2 * r * np.maximum(z, 1e-9))
    covered = np.arccos(np.clip(cosine, -1, 1)) / np.pi  # share of each ring that is hidden
    light = (1 - u * (1 - np.sqrt(1 - r**2))) * r
    return covered @ light / light.sum()


def design(hours, jitter):
    """Columns for the slow drift (quadratic in time) and, if given, the jitter."""
    t = 2 * (hours - hours.mean()) / np.ptp(hours)
    cols = [np.ones_like(t), t, t**2]
    if jitter is not None:
        for j in jitter.T:
            j = j - j.mean()
            cols.append(j / max(j.std(), 1e-9))
    return np.stack(cols, 1)


def fit_shape(hours, flux, star, A):
    """Mid time, radius and limb darkening from one bright light curve."""
    flux = flux / np.median(flux)

    def residual(p):
        left = 1 - blocked_light(hours, star, *p)
        return flux - A @ np.linalg.lstsq(A * left[:, None], flux, rcond=None)[0] * left

    # A grazing orbit can miss the star entirely at the default radius.
    # In that case the objective is flat and the depth cannot be fitted.
    # Use only the orbit to get an overlapping start. Keep the original bounds.
    impact = star["sma"] * abs(np.cos(np.radians(star["i"])))
    radius = 0.1
    if impact >= 1 + radius - 0.5 / 400:
        if impact >= 1.4 - 0.5 / 400:
            raise ValueError("No overlap is possible within the fitted radius range.")
        radius = min(0.4, impact - 1 + 0.05)
    starts = [(t0, radius, 0.2) for t0 in np.linspace(*np.quantile(hours, [0.15, 0.85]), 40)]
    start = min(starts, key=lambda p: np.sum(residual(p) ** 2))
    bounds = ([hours[0], 0.005, 0.0], [hours[-1], 0.4, 1.0])
    return least_squares(residual, start, bounds=bounds, x_scale=[0.1, 0.01, 0.1]).x


def fit_depths(hours, flux, star, shape, A):
    """Depth and error of every column of flux, with the transit shape held fixed."""
    t0, k, u = shape
    s = blocked_light(hours, star, t0, k, u) / k**2
    depth, err = np.empty(flux.shape[1]), np.empty(flux.shape[1])
    for c in range(flux.shape[1]):
        f = flux[:, c] / np.median(flux[:, c])
        base = np.ones_like(f)
        for _ in range(4):  # flux = base * (1 - depth * s), solved by repeated linear fits
            m = np.c_[A, -base * s]
            coef = np.linalg.lstsq(m, f, rcond=None)[0]
            base = A @ coef[:-1]
        var = np.sum((f - m @ coef) ** 2) / (len(f) - m.shape[1])
        depth[c], err[c] = coef[-1], np.sqrt(var * np.linalg.inv(m.T @ m)[-1, -1])
    return depth, err


def fit_visit(curves, star, use_jitter=True):
    """283 depths and errors of one visit. FGS1 gets its own limb darkening."""
    t, flux, jit = curves["time"], curves["flux"].astype(float), curves["jitter"]
    parts = []
    for cols, j in ((slice(0, 1), jit[:, :2]), (slice(1, None), jit[:, 1:])):
        A = design(t, j if use_jitter else None)
        shape = fit_shape(t, flux[:, cols].sum(1), star, A)
        parts.append(fit_depths(t, flux[:, cols], star, shape, A))
    return tuple(np.concatenate(x) for x in zip(*parts))


def combine(depths, errs):
    """Inverse variance mean over visits."""
    w = 1 / np.square(errs)
    return (w * depths).sum(0) / w.sum(0), w.sum(0) ** -0.5


def process_planet(planet, tables, out, split="train"):
    """Steps 1 to 3 for one planet. Saves <out>/<planet>.npz, under 1 MB per visit."""
    path = Path(out) / f"{planet}.npz"
    if path.exists():
        return path
    folder = tables["root"] / split / str(planet)
    visits = sorted(int(p.stem.split("_")[-1]) for p in folder.glob("AIRS-CH0_signal_*.parquet"))
    if not visits:
        raise FileNotFoundError(f"no AIRS frames in {folder}")
    star = tables["star"].loc[planet]
    curves = [light_curves(folder, v, tables) for v in visits]
    save = {}
    for name, use in (("plain", False), ("jitter", True)):
        fits = [fit_visit(c, star, use) for c in curves]
        save[f"depth_{name}"], save[f"err_{name}"] = combine(*map(np.array, zip(*fits)))
    Path(out).mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, visits=len(visits), **save, **curves[0])
    tmp.rename(path)  # a stopped run never leaves half a file
    return path


def _work(job):
    planet, tables, out, stop = job
    if time.time() > stop:
        return planet, "skipped, out of time"
    try:
        process_planet(planet, tables, out)
        return planet, None
    except Exception as e:  # one broken planet must not end a run of several hours
        return planet, f"{type(e).__name__}: {e}"


def process_many(planets, tables, out, workers=4, hours=8.0):
    """Steps 1 to 3 for many planets in parallel. Returns {planet: problem} for the failed ones."""
    start, problems = time.time(), {}
    jobs = [(p, tables, out, start + 3600 * hours) for p in planets]
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")  # read by the new workers
    # spawn, not fork: a forked worker can freeze if the notebook has already used threads
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for n, (planet, problem) in enumerate(pool.imap_unordered(_work, jobs), 1):
            if problem:
                problems[planet] = problem
            if n % 20 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} after {(time.time() - start) / 60:.0f} min", flush=True)
    return problems


# 4. PCA ---------------------------------------------------------------------------------------
def split_planets(ids, seed=0):
    """70 / 15 / 15 split by planet."""
    ids = np.random.default_rng(seed).permutation(np.sort(ids))
    a, b = int(0.7 * len(ids)), int(0.85 * len(ids))
    return {"train": ids[:a], "val": ids[a:b], "test": ids[b:]}


def level(depth, err):
    """Mean AIRS depth of every planet, shape (N, 1)."""
    w = 1 / err[:, 1:] ** 2
    return ((w * depth[:, 1:]).sum(1) / w.sum(1))[:, None]


class SpectrumPCA:
    """Gaussian prior on spectrum shape (depth / mean depth), learned from the true spectra."""

    def __init__(self, depth, err, truth, k):
        self.bias = np.median(depth / truth, 0)  # fixed error per wavelength of the fit
        shape = truth / truth[:, 1:].mean(1, keepdims=True)
        self.mean = shape.mean(0)
        _, s, v = np.linalg.svd(shape - self.mean, full_matrices=False)
        var = s**2 / max(len(shape) - 1, 1)
        self.left = np.sqrt(var[k:].sum() / shape.shape[1])  # what k components cannot describe
        # an extra flat component lets the overall level move by about 5 percent
        self.basis = np.r_[np.ones((1, shape.shape[1])), v[:k]]
        self.prior = np.r_[0.05**2, np.maximum(var[:k], 1e-12)]

    def __call__(self, depth, err):
        depth, err = depth / self.bias, err / self.bias
        m = level(depth, err)
        mean, sigma = np.empty_like(depth), np.empty_like(depth)
        for i in range(len(depth)):
            w = 1 / ((err[i] / m[i]) ** 2 + self.left**2)
            cov = np.linalg.inv((self.basis * w) @ self.basis.T + np.diag(1 / self.prior))
            a = cov @ (self.basis * w) @ (depth[i] / m[i] - self.mean)
            mean[i] = m[i] * (self.mean + a @ self.basis)
            var = np.einsum("ij,ik,kj->j", self.basis, cov, self.basis) + self.left**2
            sigma[i] = m[i] * np.sqrt(var)
        return mean, sigma


# 5. CNN ---------------------------------------------------------------------------------------
def build_cnn(channels=32):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c = [], 4
            for dilation in (1, 2, 4, 8):
                layers += [
                    nn.Conv1d(c, channels, 7, padding=3 * dilation, dilation=dilation),
                    nn.GroupNorm(4, channels),
                    nn.GELU(),
                    nn.Dropout(0.1),
                ]
                c = channels
            self.body = nn.Sequential(*layers)
            self.local = nn.Conv1d(channels, 2, 1)
            self.whole = nn.Linear(channels, 2)  # shift of the whole spectrum
            for p in (*self.local.parameters(), *self.whole.parameters()):
                nn.init.zeros_(p)  # so training starts exactly at the PCA answer

        def forward(self, x):
            h = self.body(x)
            out = self.local(h) + self.whole(h.mean(2))[:, :, None]
            return out[:, 0], out[:, 1].clamp(-5, 5)

    return Net()


def cnn_inputs(depth, err, pca, pca_sigma, train):
    m = pca[:, 1:].mean(1, keepdims=True)
    # A different validation or test batch must never change training features.
    unit = np.median(pca_sigma[train] / m[train])
    edge = np.zeros_like(depth)
    edge[:, 0] = 1  # marks FGS1, which is not a neighbour of the first AIRS point
    x = np.stack([(depth / m - 1) * 20, np.log(err / m / unit), (pca / m - 1) * 20, edge], 1)
    return np.clip(x, -10, 10).astype(np.float32)


def train_cnn(x, pca, sigma, truth, train, val, seeds=5, epochs=400, patience=60):
    """Ensemble of small CNNs. They predict a correction in units of the PCA sigma."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    to = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)
    X, Y = to(x), to((truth - pca) / sigma)
    nll = lambda out, y: (out[1] + 0.5 * ((y - out[0]) / out[1].exp()) ** 2).mean()
    nets = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = build_cnn().to(device)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
        best, state, wait = np.inf, None, 0
        for _ in range(epochs):
            net.train()
            for batch in torch.randperm(len(train)).split(16):
                i = torch.as_tensor(train[batch.numpy()], device=device)
                opt.zero_grad()
                nll(net(X[i]), Y[i]).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                score = nll(net(X[val]), Y[val]).item()
            if score < best:
                best, wait = score, 0
                state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait > patience:
                    break
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets


def cnn_predict(nets, x, pca, sigma):
    import torch

    device = next(nets[0].parameters()).device
    with torch.no_grad():
        out = [net(torch.as_tensor(x, device=device)) for net in nets]
    mu = np.stack([o[0].cpu().numpy() for o in out])
    var = np.stack([np.exp(2 * o[1].cpu().numpy()) for o in out])
    return pca + sigma * mu.mean(0), sigma * np.sqrt(var.mean(0) + mu.var(0))


# scores and export ----------------------------------------------------------------------------
BANDS = {"FGS1": slice(0, 1), "AIRS-CH0": slice(1, None)}


def scale_errors(depth, err, truth, val):
    """Stretch the errors so that they are the right size on the validation planets."""
    err = err.copy()
    for cols in BANDS.values():
        z = ((depth - truth) / err)[val][:, cols]
        err[:, cols] *= np.sqrt(np.mean(z**2))
    return err


def scores(name, depth, err, truth):
    rows = []
    for band, cols in BANDS.items():
        d, e, t = depth[:, cols], err[:, cols], truth[:, cols]
        rows += [
            (name, band, "rmse_ppm", 1e6 * np.sqrt(np.mean((d - t) ** 2))),
            (name, band, "median_abs_error_ppm", 1e6 * np.median(np.abs(d - t))),
            (name, band, "r2", 1 - np.sum((d - t) ** 2) / np.sum((t - t.mean()) ** 2)),
            (name, band, "coverage68", np.mean(np.abs(d - t) < e)),
        ]
    return pd.DataFrame(rows, columns=["model", "target", "metric", "value"])


def load_curves(folder, ids):
    rows = {key: [] for key in ("depth_plain", "err_plain", "depth_jitter", "err_jitter")}
    for planet in ids:
        with np.load(Path(folder) / f"{planet}.npz") as archive:
            for key in rows:
                rows[key].append(archive[key])
    return {key: np.stack(values) for key, values in rows.items()}


def learn(curves_folder, tables, out, seeds=5, epochs=400):
    """Steps 4 and 5. Chooses with the validation planets and scores the test planets once."""
    out = Path(out)
    ids = np.array(sorted(int(p.stem) for p in Path(curves_folder).glob("*.npz")
                          if p.stem.isdigit()))
    split = split_planets(ids)
    if len(split["train"]) < MIN_TRAIN:
        raise ValueError(f"only {len(ids)} planets, PCA and CNN need about {MIN_TRAIN * 3 // 2}")
    data = load_curves(curves_folder, ids)
    truth = tables["truth"].loc[ids].to_numpy(float)
    train, val, test = (np.flatnonzero(np.isin(ids, split[s])) for s in ("train", "val", "test"))
    # median, so that a few failed fits do not decide
    miss = lambda d, rows: np.median(np.abs(d[rows] - truth[rows]))
    # jitter correction adds noise when there is little jitter, so it has to earn its place
    base = min(("jitter", "plain"), key=lambda b: miss(data[f"depth_{b}"], val))
    depth, err = data[f"depth_{base}"], data[f"err_{base}"]

    # a few transit fits fail. Do not learn from those, but do keep them in val and test.
    ratio = np.median(depth[train] / truth[train], 1)
    fine = train[(ratio > 0.5) & (ratio < 2)]
    print(f"{len(ids)} planets, {len(fine)} of {len(train)} training planets have a usable fit")

    if len(fine) < MIN_TRAIN:
        raise ValueError(f"only {len(fine)} usable training planets, need {MIN_TRAIN}")
    fits = {k: SpectrumPCA(depth[fine], err[fine], truth[fine], k)
            for k in (1, 2, 3, 5, 8, 12) if k < len(fine)}
    k = min(fits, key=lambda k: miss(fits[k](depth, err)[0], val))
    pca, pca_sigma = fits[k](depth, err)
    x = cnn_inputs(depth, err, pca, pca_sigma, fine)
    nets = train_cnn(x, pca, pca_sigma, truth, fine, val, seeds, epochs)

    results = {
        "Baseline": (data["depth_plain"], data["err_plain"]),
        "+ jitter": (data["depth_jitter"], data["err_jitter"]),
        "+ PCA": (pca, pca_sigma),
        "+ CNN": cnn_predict(nets, x, pca, pca_sigma),
    }
    results = {n: (d, scale_errors(d, e, truth, val)) for n, (d, e) in results.items()}
    best = min(results, key=lambda n: miss(results[n][0], val))
    print(f"PCA starts from the {base} fit and uses {k} components. Best on validation: {best}")

    (out / "spectra").mkdir(parents=True, exist_ok=True)
    metrics = pd.concat([scores(n, d[test], e[test], truth[test])
                         for n, (d, e) in results.items()])
    metrics.to_csv(out / "metrics.csv", index=False, float_format="%.5f")
    pd.DataFrame([(i, s) for s in split for i in split[s]], columns=["planet_id", "split"]).to_csv(
        out / "split.csv", index=False)
    for i in test:  # only planets that the models never saw
        export(out / "spectra", ids[i], tables, *(a[i] for a in results[best]))

    import torch

    torch.save({"input_unit": float(np.median(pca_sigma[fine] / pca[fine, 1:].mean(1, keepdims=True))),
                "base": base, "pca": vars(fits[k]), "cnn": [n.cpu().state_dict() for n in nets], "best": best},
               out / "model.pt")
    return dict(ids=ids, truth=truth, results=results, test=test, best=best, metrics=metrics)


def export(folder, planet, tables, depth, err):
    """One file in the shape that pipeline/INTERFACES.md asks for."""
    if not (np.isfinite(depth).all() and np.isfinite(err).all() and (err > 0).all()):
        raise ValueError(f"planet {planet}: the spectrum has missing values or errors of zero")
    Path(folder).mkdir(parents=True, exist_ok=True)
    np.savez(Path(folder) / f"{planet}.npz", wl=tables["wl"], width=tables["width"],
             depth=depth, err=err)


# figures --------------------------------------------------------------------------------------
BLUE, ORANGE, INK = "#257de0", "#f47230", "#333333"


def figure_planet(path, tables, planet, save=None):
    """Frames, jitter track, light curve and spectrum of one planet."""
    import matplotlib.pyplot as plt

    d, truth = np.load(path), tables["truth"].loc[planet].to_numpy(float)
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5), layout="constrained")
    ax[0, 0].imshow(d["frame_fgs"], cmap="magma")
    ax[0, 0].set(title="FGS1, calibrated", xlabel="column", ylabel="row")
    ax[0, 1].imshow(d["frame_airs"], cmap="magma", aspect="auto")
    ax[0, 1].set(title="AIRS-CH0, calibrated", xlabel="wavelength index", ylabel="row")
    ax[0, 2].plot(d["track_raw"][:, 0], ".", ms=3, color="#bbbbbb", label="optical flow")
    ax[0, 2].plot(d["track_smooth"][:, 0], color=BLUE, label="Kalman smoother")
    ax[0, 2].set(title="Jitter on FGS1", xlabel="frame", ylabel="vertical shift (pixels)")
    ax[0, 2].legend()
    white = d["flux"][:, 1:].sum(1)
    ax[1, 0].plot(d["time"], white / np.median(white), ".", color=INK)
    ax[1, 0].set(title="AIRS light curve, all wavelengths", xlabel="time (hours)",
                 ylabel="relative brightness")
    wl = tables["wl"]
    ax[1, 1].errorbar(wl, 100 * d["depth_jitter"], 100 * d["err_jitter"], fmt=".", ms=3,
                      color=BLUE, ecolor="#c5dbf5", label="measured")
    ax[1, 1].plot(wl, 100 * truth, color=ORANGE, zorder=5, label="true")
    ax[1, 1].set(title="Spectrum before PCA and CNN", xlabel="wavelength (micron)",
                 ylabel="transit depth (%)")
    ax[1, 1].legend()
    miss = 1e6 * (d["depth_jitter"] - truth)
    ax[1, 2].axhline(0, color=ORANGE)
    ax[1, 2].plot(wl, miss, ".", ms=3, color=BLUE)
    ax[1, 2].set(title="Measured minus true", xlabel="wavelength (micron)", ylabel="ppm")
    fig.suptitle(f"Planet {planet}")
    if save:
        fig.savefig(save, dpi=150)
    return fig


def figure_results(run, tables, save=None):
    """Error of each step on the test planets, and one test spectrum."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    m = run["metrics"]
    for a, band in zip(ax, BANDS):
        v = m[(m.metric == "median_abs_error_ppm") & (m.target == band)].set_index("model").value
        bars = a.barh(MODELS[::-1], v[MODELS[::-1]], color=BLUE, height=0.6)
        a.bar_label(bars, fmt="%.0f", padding=3)
        a.margins(x=0.12)
        a.set(title=f"{band}, test planets", xlabel="median error (ppm)")
    d, e = run["results"][run["best"]]
    rows = run["test"]
    # the typical test planet, not the best looking one
    size = np.median(np.abs(d[rows] - run["truth"][rows]), 1)
    i = rows[np.argsort(size)[len(rows) // 2]]
    wl = tables["wl"]
    ax[2].fill_between(wl[1:], 100 * (d[i] - e[i])[1:], 100 * (d[i] + e[i])[1:], color="#c5dbf5")
    ax[2].plot(wl[1:], 100 * d[i, 1:], color=BLUE, label=f"ours ({run['best']})")
    ax[2].plot(wl[1:], 100 * run["truth"][i, 1:], color=ORANGE, label="true")
    ax[2].set(title=f"Typical test planet, {run['ids'][i]}", xlabel="wavelength (micron)",
              ylabel="transit depth (%)")
    ax[2].legend()
    if save:
        fig.savefig(save, dpi=150)
    return fig
