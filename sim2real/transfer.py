"""Inference without the shared dataset. All arrays are (spectra, wavelength)."""
import numpy as np
import torch

from .models import MIN_BINS, Encoder, Generator, standardize


class SimToReal:
    """Load the fitted networks once and reuse them in the team pipeline."""
    def __init__(self, generator, encoder, wl):
        self.generator = generator.eval()
        self.encoder = encoder.eval()
        self.wl = np.asarray(wl)

    def save(self, path):
        torch.save(dict(generator=self.generator.state_dict(), encoder=self.encoder.state_dict(),
                        wl=torch.as_tensor(self.wl)), path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        generator, encoder = Generator(), Encoder()
        generator.load_state_dict(state['generator'])
        encoder.load_state_dict(state['encoder'])
        return cls(generator, encoder, state['wl'].numpy())

    def _prepare(self, depth, mask):
        x = torch.as_tensor(np.asarray(depth), dtype=torch.float32)
        if x.ndim != 2 or x.shape[1] != len(self.wl):
            raise ValueError(f"Use (N, {len(self.wl)}) rows on the checkpoint grid.")
        m = torch.isfinite(x)
        if mask is not None:
            if np.shape(mask) != x.shape:
                raise ValueError("Mask must match depth.")
            m &= torch.as_tensor(mask, dtype=torch.bool)
        if (m.sum(1) < MIN_BINS).any():
            raise ValueError(f"Need at least {MIN_BINS} observed bins in every row.")
        return standardize(x, m), m

    @torch.no_grad()
    def embed(self, depth, mask=None):
        """Map observed or simulated depth arrays to unit-length feature vectors."""
        z, _ = self._prepare(depth, mask)
        return self.encoder(z).numpy()

    @torch.no_grad()
    def refine(self, depth, mask=None, seed=5330):
        """Return a JWST-style standardized shape. Missing bins stay NaN."""
        z, m = self._prepare(depth, mask)
        noise = torch.randn(z.shape, generator=torch.Generator().manual_seed(seed))
        return self.generator(z, m, noise).masked_fill(~m, torch.nan).numpy()
