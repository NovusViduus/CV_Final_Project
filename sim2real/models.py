"""A small residual GAN and a contrastive encoder for partially observed spectra."""
import torch
from torch import nn
from torch.nn import functional as F


MIN_BINS = 8


def standardize(x, mask):
    """Per-spectrum z scores. Zeros are internal padding, never measurements."""
    x = x.masked_fill(~mask, 0)
    count = mask.sum(1, keepdim=True).clamp_min(1)
    # A float32 mean can produce a spurious unit signal on flat 0.003 depths.
    mean = x.sum(1, keepdim=True, dtype=torch.float64) / count
    centered = (x - mean).to(x.dtype).masked_fill(~mask, 0)
    variance = centered.square().sum(1, keepdim=True) / count
    return centered / variance.clamp_min(1e-24).sqrt()


class Generator(nn.Module):
    """Learn a stochastic correction to an ABC shape, in observed bins only."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 16, 5, padding=2), nn.LeakyReLU(.2),
            nn.Conv1d(16, 16, 3, padding=1), nn.LeakyReLU(.2),
            nn.Conv1d(16, 1, 3, padding=1))

    def forward(self, z, mask, noise=None):
        if noise is None:
            noise = torch.randn_like(z)
        inputs = torch.stack((z, mask, noise.masked_fill(~mask, 0)), dim=1)
        delta = self.net(inputs).squeeze(1)
        return standardize(z + delta, mask)


class Discriminator(nn.Module):
    """Score local spectral patches. Pool only where the centre was observed."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 16, 5, padding=2), nn.LeakyReLU(.2),
            nn.Conv1d(16, 16, 3, padding=1), nn.LeakyReLU(.2),
            nn.Conv1d(16, 1, 1))

    def forward(self, z, mask):
        patch = self.net(torch.stack((z, mask), dim=1)).squeeze(1)
        return (patch * mask).sum(1) / mask.sum(1)


class Encoder(nn.Module):
    """Cosine distances compare the resulting 32-dimensional representations."""
    def __init__(self, bins=52):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(bins, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32))

    def forward(self, z):
        return F.normalize(self.net(z), dim=1)


def contrast(a, b, temperature=.1):
    """Symmetric cross-view InfoNCE. Only the diagonal contains positive pairs."""
    logits = (a @ b.T) / temperature
    labels = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
