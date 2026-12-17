"""
The models. Each one takes (x, side) and returns a mean and a log variance per target.

  MLP   small baseline
  CNN   1D convolutions along the wavelength axis
  ViT   turns the spectrum into an image first, then uses a small vision transformer
"""

import torch
from torch import nn

from .data import TARGETS, input_sizes
from .images import n_channels, spectrum_to_image, upper_only

N_OUT = len(TARGETS)


class Head(nn.Module):
    """Join the spectrum features with the side inputs, then predict mean and log variance."""

    def __init__(self, d_in, n_side, hidden=128, dropout=0.1):
        super().__init__()
        self.side = nn.Sequential(nn.Linear(n_side, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.net = nn.Sequential(
            nn.Linear(d_in + 64, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * N_OUT),
        )

    def forward(self, features, side):
        out = self.net(torch.cat([features, self.side(side)], 1))
        return out[:, :N_OUT], out[:, N_OUT:].clamp(-8, 4)


class MLP(nn.Module):
    def __init__(self, in_ch, n_side, n_bins=52, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_ch * n_bins, hidden), nn.GELU())
        self.head = Head(hidden, n_side, hidden)

    def forward(self, x, side):
        return self.head(self.body(x.flatten(1)), side)


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k // 2),
            nn.BatchNorm1d(ch),
            nn.GELU(),
            nn.Conv1d(ch, ch, k, padding=k // 2),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class CNN(nn.Module):
    def __init__(self, in_ch, n_side, n_bins=52, ch=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(in_ch, ch, 5, padding=2),
            nn.BatchNorm1d(ch),
            nn.GELU(),
            ResBlock(ch),
            ResBlock(ch),
            nn.MaxPool1d(2),
            ResBlock(ch),
            ResBlock(ch),
            nn.MaxPool1d(2),
            ResBlock(ch),
            nn.Flatten(),
        )
        self.head = Head(ch * (n_bins // 4), n_side, 256)

    def forward(self, x, side):
        return self.head(self.body(x), side)


class Block(nn.Module):
    """One transformer layer: attention, then a small MLP."""

    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(n, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        att = torch.softmax(q @ k.transpose(-2, -1) * (d // self.heads) ** -0.5, -1)
        x = x + self.drop(self.proj((att @ v).transpose(1, 2).reshape(n, t, d)))
        return x + self.drop(self.mlp(self.norm2(x)))


class ViT(nn.Module):
    """Small vision transformer on the spectrum image, trained from scratch.

    Images such as the Gramian field repeat themselves across the diagonal. For those only the
    patches on and above the diagonal are used (91 of 169), which is much faster.

    Extra 1D channels, such as the spectrum over its noise, are added as striped images: every row
    is the same, so each column still stands for one wavelength.
    """

    def __init__(
        self, in_ch, n_side, images=("gasf", "mtf"), n_bins=52, patch=4, dim=128, depth=4, heads=4
    ):
        super().__init__()
        self.images = tuple(images)
        self.patch = nn.Conv2d(n_channels(self.images) + in_ch - 2, dim, patch, stride=patch)
        g = n_bins // patch
        grid = torch.ones(g, g)
        grid = torch.triu(grid) if upper_only(self.images) else grid
        self.register_buffer("used", grid.flatten().nonzero()[:, 0], persistent=False)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, len(self.used) + 1, dim) * 0.02)
        self.encoder = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = Head(dim, n_side, 256)

    def embed(self, x):
        with torch.no_grad():
            im = spectrum_to_image(x, self.images)
            if x.shape[1] > 2:
                stripes = x[:, 2:, None, :].expand(-1, -1, im.shape[2], -1)
                im = torch.cat([im, stripes], 1)
        tokens = self.patch(im).flatten(2).transpose(1, 2)[:, self.used]
        return torch.cat([self.cls.expand(len(tokens), -1, -1), tokens], 1) + self.pos

    def forward(self, x, side):
        return self.head(self.norm(self.encoder(self.embed(x))[:, 0]), side)


MODELS = {"mlp": MLP, "cnn": CNN, "vit": ViT}


def build_model(config):
    """Make the network described by a config (the saved config.json or the train options)."""
    in_ch, n_side = input_sizes(config.get("features", ()))
    extra = {"images": config.get("images", ("gasf", "mtf"))} if config["model"] == "vit" else {}
    return MODELS[config["model"]](in_ch, n_side, **extra)


def gaussian_nll(mean, logvar, y):
    return 0.5 * (logvar + (y - mean) ** 2 * torch.exp(-logvar)).mean()
