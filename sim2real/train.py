"""Train on unpaired examples. There are no known ABC-JWST planet matches."""
import numpy as np
import torch
from torch.nn import functional as F

from .models import Discriminator, Encoder, Generator, contrast, standardize


def update(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def train(data, steps, seed):
    """One discriminator, refiner and encoder update per step on CPU."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen, disc, encoder = Generator(), Discriminator(), Encoder()
    opt_g, opt_d, opt_e = [torch.optim.Adam(model.parameters(), lr=rate, betas=(.5, .999))
                           for model, rate in [(gen, .0005), (disc, .001), (encoder, .001)]]
    groups = list(data.rows.groupby('host').indices.values())
    batch = min(32, len(groups), len(data.sim))
    if batch < 2:
        raise ValueError("Contrastive learning needs at least two hosts and simulations.")
    history = []
    for step in range(1, steps + 1):
        # One visit per host per batch. Repeat reductions cannot act as negatives.
        hosts = rng.choice(len(groups), batch, replace=False)
        j = [rng.choice(groups[h]) for h in hosts]
        depth, err, m = data.depth[j], data.err[j], data.mask[j]
        i = rng.choice(len(data.sim), batch, replace=False)
        x, sigma = data.sim[i], data.noise[i]
        clean, real = standardize(x, m), standardize(depth, m)

        # Match masks exactly so the adversary cannot exploit wavelength coverage.
        fake = gen(clean, m)
        d_loss = (F.softplus(-disc(real, m)) + F.softplus(disc(fake.detach(), m))).mean()
        update(opt_d, d_loss)
        disc.requires_grad_(False)
        preserve = ((fake - clean).abs().sum(1) / m.sum(1)).mean()
        g_loss = F.softplus(-disc(fake, m)).mean() + .25 * preserve
        update(opt_g, g_loss)
        disc.requires_grad_(True)

        # All ABC candidates share one footprint. Two views of the same row
        # have independent noise, so matching requires more than finding gaps.
        shared = m[:1].expand_as(m)
        with torch.no_grad():
            styled = gen(standardize(x, shared), shared)
        noisy = standardize(x + sigma * torch.randn_like(x), shared)
        sim_loss = contrast(encoder(styled), encoder(noisy))

        # On the real side, jitter each measurement within its quoted error.
        def view():
            return encoder(standardize(depth + .5 * err * torch.randn_like(depth), m))

        real_loss = contrast(view(), view())
        update(opt_e, sim_loss + real_loss)
        history.append([step, d_loss.item(), g_loss.item(), preserve.item(),
                        sim_loss.item(), real_loss.item()])
        if step % 250 == 0 or step == steps:
            print(f"{step:4d}  D {d_loss.item():.3f}  G {g_loss.item():.3f}  "
                  f"contrast ABC {sim_loss.item():.3f}  JWST {real_loss.item():.3f}", flush=True)
    return gen.eval(), encoder.eval(), history
