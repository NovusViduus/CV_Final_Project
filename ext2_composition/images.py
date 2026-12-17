"""
Ways to turn a spectrum into a 52 by 52 image for the vision transformer.

  gasf        Gramian Angular Summation Field, cos(a_i + a_j)
  gadf        Gramian Angular Difference Field, sin(a_i - a_j)
  mtf         Markov Transition Field, how often the spectrum moves from level i to level j
  recurrence  how close bin i and bin j are to each other
  scalogram   wavelet transform, row = feature width, column = wavelength
  lineplot    the spectrum drawn as a line

Here cos(a) is the spectrum squeezed into the range from -1 to 1.
"""

import torch

PAIRED = ("gasf", "gadf", "mtf", "recurrence")  # rows and columns are both wavelengths
IMAGES = PAIRED + ("scalogram", "lineplot")


def rescale(z, m):
    """Squeeze the observed bins of each spectrum into the range from -1 to 1."""
    seen = m > 0.5
    lo = z.masked_fill(~seen, float("inf")).amin(1, keepdim=True)
    hi = z.masked_fill(~seen, float("-inf")).amax(1, keepdim=True)
    return (2 * (z - lo) / (hi - lo + 1e-6) - 1).clamp(-1, 1)


def gasf(c, m):
    s = (1 - c**2).clamp_min(0).sqrt()
    return c[:, :, None] * c[:, None, :] - s[:, :, None] * s[:, None, :]


def gadf(c, m):
    s = (1 - c**2).clamp_min(0).sqrt()
    return s[:, :, None] * c[:, None, :] - c[:, :, None] * s[:, None, :]


def mtf(c, m, n_levels=8):
    # level of a bin = its rank among the observed bins, cut into equal groups
    rank = (c[:, None, :] < c[:, :, None]).float().mul(m[:, None, :]).sum(2)
    level = (rank / m.sum(1, keepdim=True) * n_levels).long().clamp(0, n_levels - 1)
    onehot = torch.nn.functional.one_hot(level, n_levels).float() * m[:, :, None]
    moves = onehot[:, :-1].transpose(1, 2) @ onehot[:, 1:]
    prob = moves / moves.sum(2, keepdim=True).clamp_min(1)
    return onehot @ prob @ onehot.transpose(1, 2)


def recurrence(c, m):
    return torch.exp(-((c[:, :, None] - c[:, None, :]) ** 2) / 0.1)


def scalogram(c, m, n_rows=52):
    """Ricker wavelet transform with widths from 0.7 to 12 bins."""
    b = c.shape[1]
    pos = torch.arange(b, device=c.device, dtype=torch.float32)
    width = torch.logspace(-0.155, 1.079, n_rows, device=c.device)
    t = (pos[None, None] - pos[None, :, None]) / width[:, None, None]
    wave = (1 - t**2) * torch.exp(-(t**2) / 2) / width[:, None, None].sqrt()
    mean = (c * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
    return torch.tanh(torch.einsum("rij,nj->nri", wave, (c - mean) * m))


def lineplot(c, m, n_rows=52):
    """Draw the spectrum. Row 0 is the top. Neighbouring bins are joined by a vertical line."""
    y = (1 - c) / 2 * (n_rows - 1)
    nxt = torch.cat([y[:, 1:], y[:, -1:]], 1)
    m_nxt = torch.cat([m[:, 1:], m[:, -1:]], 1)
    nxt = torch.where(m_nxt > 0.5, nxt, y)
    row = torch.arange(n_rows, device=c.device, dtype=torch.float32)[None, :, None]
    top, low = torch.minimum(y, nxt)[:, None], torch.maximum(y, nxt)[:, None]
    gap = (top - row).clamp_min(0) + (row - low).clamp_min(0)  # distance to the line
    return (1 - gap).clamp_min(0)


MAKERS = dict(
    gasf=gasf, gadf=gadf, mtf=mtf, recurrence=recurrence, scalogram=scalogram, lineplot=lineplot
)


def n_channels(kinds):
    return len(kinds) + 1 + ("mtf" in kinds and all(k in PAIRED for k in kinds))


def upper_only(kinds):
    """True if the part below the diagonal repeats the part above it."""
    return all(k in PAIRED for k in kinds)


def spectrum_to_image(x, kinds=("gasf", "mtf")):
    """(N, 2 or more, 52) model input to (N, channels, 52, 52) images.

    After the chosen images comes one channel that marks the observed pixels. If only the upper
    half will be used, the mirrored Markov field is added so that nothing is lost.
    """
    z, m = x[:, 0], x[:, 1]
    c = rescale(z, m) * m
    pair = m[:, :, None] * m[:, None, :]
    columns = m[:, None, :].expand(-1, m.shape[1], -1)
    out = [MAKERS[k](c, m) * (pair if k in PAIRED else columns) for k in kinds]
    out.append(pair if upper_only(kinds) else columns)
    if "mtf" in kinds and upper_only(kinds):
        out.append(out[kinds.index("mtf")].transpose(1, 2))
    return torch.stack(out, 1)
