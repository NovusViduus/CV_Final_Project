"""
Use a trained model on any spectra on the 52 ABC bins.

    from ext2_composition.predict import CompositionModel
    m = CompositionModel.load("ext2_composition/runs/best")
    out = m.predict(depth, noise, mask=None, aux=None)     # (N, 52) arrays
    out["mean"], out["sigma"]                              # DataFrames, one column per target
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import TARGETS, Scaler, aux_array, build_inputs
from .models import build_model

MIN_BINS = 5


def file_id(folder):
    """Fingerprint of the saved weights, so results can be traced to the model that made them."""
    return hashlib.md5((Path(folder) / "model.pt").read_bytes()).hexdigest()


class CompositionModel:
    def __init__(self, net, config, device="cpu"):
        self.net = net.to(device).eval()
        self.config = config
        self.scaler = Scaler(config["scaler"])
        self.device = device
        self.wl = np.array(config["wl"])  # bin centres in micron, long to short
        self.model_id = None  # md5 of the saved weights, None if never saved

    @classmethod
    def load(cls, folder="ext2_composition/runs/best", device="cpu"):
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text())
        net = build_model(config)
        net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        out = cls(net, config, device)
        out.model_id = file_id(folder)
        return out

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in self.net.state_dict().items()}, folder / "model.pt")
        (folder / "config.json").write_text(json.dumps(self.config, indent=2))
        return folder

    @torch.no_grad()
    def predict(self, depth, noise, mask=None, aux=None, batch=1024):
        """
        depth, noise  (N, 52) transit depth and its 1 sigma error, as fractions (not ppm)
        mask          (N, 52), True where the bin was observed. Default: every finite bin
        aux           optional DataFrame with any of the columns in data.AUX, in SI units
        """
        depth = np.atleast_2d(np.asarray(depth, float))
        noise = np.atleast_2d(np.asarray(noise, float))
        if depth.shape != noise.shape or depth.shape[1] != len(self.wl):
            raise ValueError(f"depth and noise must both be (N, {len(self.wl)})")
        seen = np.isfinite(depth) & np.isfinite(noise) & (noise > 0)
        if mask is not None:
            seen &= np.atleast_2d(np.asarray(mask, bool))
        if (seen.sum(1) < MIN_BINS).any():
            raise ValueError(f"every spectrum needs at least {MIN_BINS} observed bins")
        f = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
        d, n = f(np.where(seen, depth, 0.0)), f(np.where(seen, noise, 0.0))
        s = torch.tensor(seen, device=self.device)
        a = f(aux_array(aux, len(depth)))
        mean, logvar = [], []
        for i in torch.arange(len(d), device=self.device).split(batch):
            x, side = build_inputs(
                d[i],
                n[i],
                s[i],
                a[i],
                self.scaler,
                self.config["side"],
                self.config.get("features", ()),
            )
            m, lv = self.net(x, side)
            mean.append(m.cpu().numpy())
            logvar.append(lv.cpu().numpy())
        y_mean, y_std = (np.array(self.scaler.stats[k]) for k in ("y_mean", "y_std"))
        mean = np.vstack(mean) * y_std + y_mean
        sigma = np.exp(0.5 * np.vstack(logvar)) * y_std
        return {
            "mean": pd.DataFrame(mean, columns=TARGETS),
            "sigma": pd.DataFrame(sigma, columns=TARGETS),
        }
