"""Holdout diagnostics. No atmospheric labels exist for the real spectra."""
import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance
from sklearn.linear_model import Ridge
from torch.nn import functional as F

from spectra_loader import TARGETS
from .models import MIN_BINS, standardize


def roughness(z, mask):
    """RMS difference of measured neighbours, never across a gap in coverage."""
    adjacent = mask[:, 1:] & mask[:, :-1]
    if not adjacent.any(1).all():
        raise ValueError("Roughness requires at least one adjacent pair per spectrum.")
    return ((z.diff().square() * adjacent).sum(1) / adjacent.sum(1)).sqrt()


@torch.no_grad()
def repeated_planets(depth, mask, rows, encoder):
    """Rank other JWST records on pairwise common wavelengths, excluding self."""
    rows = rows.reset_index(drop=True)
    a, b = torch.triu_indices(len(depth), len(depth), offset=1)
    overlap = mask[a] & mask[b]
    keep = overlap.sum(1) >= MIN_BINS
    a, b, overlap = a[keep], b[keep], overlap[keep]
    left, right = standardize(depth[a], overlap), standardize(depth[b], overlap)
    raw = F.cosine_similarity(left, right)
    learned = F.cosine_similarity(encoder(left), encoder(right))
    scores = torch.full((3, len(depth), len(depth)), -torch.inf)
    scores[:, a, b] = scores[:, b, a] = torch.stack([raw, learned, (raw + learned) / 2])
    matches = []
    for i, row in rows.iterrows():
        eligible = torch.isfinite(scores[0, i]).numpy()
        same = (rows.pl_name == row.pl_name).to_numpy()
        # A query needs both a possible match and at least one distractor.
        if not (eligible & same).any() or not (eligible & ~same).any():
            continue
        paper = (rows.bibcode == row.bibcode).to_numpy()
        match = dict(spec_id=row.spec_id, pl_name=row.pl_name, host=row.host,
                     candidates=eligible.sum(), chance=same[eligible].mean(),
                     other_paper_positives=(eligible & same & ~paper).sum())
        for key, j in zip(('raw', 'encoder', 'combined'), scores[:, i].argmax(1).tolist()):
            match[f'{key}_match'] = rows.spec_id[j]
            match[f'{key}_hit'] = same[j]
            match[f'{key}_same_paper'] = paper[j]
        matches.append(match)
    return pd.DataFrame(matches)


def composition(predict, depth, err, mask):
    """Adapter for Extension 2. Named columns avoid confusing CO with CH4."""
    result = predict(depth, err, mask)
    if (not isinstance(result, pd.DataFrame) or len(result) != len(depth)
            or not result.columns.is_unique or not set(TARGETS).issubset(result.columns)):
        raise ValueError(f"Expected one prediction per spectrum with columns {TARGETS}")
    if not result.index.equals(pd.RangeIndex(len(depth))):
        raise ValueError("Return predictions in original input order with a 0-based index.")
    result = result[TARGETS]
    if not np.isfinite(result.to_numpy(float)).all():
        raise ValueError("Composition predictions must be finite.")
    return result


def retrieval(query, gallery):
    """Match 32 noisy views to their refined counterparts under a common mask."""
    q, g = [F.normalize(x, dim=1).reshape(-1, 32, x.shape[1]) for x in (query, gallery)]
    top = (q @ g.transpose(1, 2)).argmax(2)
    return (top == torch.arange(32)).float().mean().item()


@torch.no_grad()
def probe(train, test, gen, encoder):
    """Linear readout of simulated labels, independent of the team's CNN/ViT."""
    # Do not learn anything from the test masks or labels.
    def views(data):
        m = data.mask[torch.randint(len(data.mask), (len(data.sim),))]
        noisy = standardize(data.sim + torch.randn_like(data.sim) * data.noise, m)
        return m, noisy, data.targets[TARGETS].to_numpy()

    _, train_z, y = views(train)
    mask, noisy, truth = views(test)
    fake = gen(standardize(test.sim, mask), mask)
    readout = Ridge(alpha=1.).fit(encoder(train_z).numpy(), y)
    errors = {'train_mean': y.mean(axis=0),
              'noisy_abc': readout.predict(encoder(noisy).numpy()),
              'gan_abc': readout.predict(encoder(fake).numpy())}
    return pd.DataFrame({k: np.abs(v - truth).mean(0) for k, v in errors.items()}, index=TARGETS)


@torch.no_grad()
def evaluate(data, gen, encoder, seed):
    """Each real observation supplies one coverage pattern for 32 random ABC rows."""
    torch.manual_seed(seed)
    mask = data.mask.repeat_interleave(32, 0)
    if len(data.sim) < len(mask):
        raise ValueError("Need 32 held-out simulations per JWST observation.")
    idx = torch.randperm(len(data.sim))[:len(mask)]
    sim = data.sim[idx]
    clean = standardize(sim, mask)
    noisy = standardize(sim + torch.randn_like(sim) * data.noise[idx], mask)
    styled = gen(clean, mask)
    real = standardize(data.depth, data.mask)

    values = {name: roughness(x, mask).numpy()
              for name, x in [('clean', clean), ('noisy', noisy), ('gan', styled)]}
    target = roughness(real, data.mask).numpy()
    # Concatenating unit vectors gives equal weight to both cosine scores.
    def both(x):
        return torch.cat((F.normalize(x, dim=1), encoder(x)), dim=1)

    summary = {
        'roughness_mean': {name: float(x.mean()) for name, x in {**values, 'jwst': target}.items()},
        'roughness_w1': {name: float(wasserstein_distance(x, target)) for name, x in values.items()},
        'cosine_to_clean': {'noisy': F.cosine_similarity(clean, noisy).mean().item(),
                            'gan': F.cosine_similarity(clean, styled).mean().item()},
        'abc_match_32': {'queries': len(idx), 'chance': 1 / 32,
                         'raw': retrieval(noisy, styled),
                         'encoder': retrieval(encoder(noisy), encoder(styled)),
                         'combined': retrieval(both(noisy), both(styled))}}
    matches = repeated_planets(data.depth, data.mask, data.rows, encoder)
    if len(matches):
        archive = dict(queries=len(matches), planets=matches.pl_name.nunique(),
                       hosts=matches.host.nunique(), chance=float(matches.chance.mean()),
                       candidates=[int(matches.candidates.min()), int(matches.candidates.max())],
                       queries_with_other_paper=int((matches.other_paper_positives > 0).sum()))
        for key in ('raw', 'encoder', 'combined'):
            hits = matches[f'{key}_hit']
            archive[key] = int(hits.sum())
            archive[f'{key}_same_paper_hits'] = int((hits & matches[f'{key}_same_paper']).sum())
        summary['jwst_archive'] = archive
    # Select the first ABC sample under the broadest observed footprint, before
    # looking at the model outputs. It isn't the same planet as the JWST record.
    j = int(data.mask.sum(1).argmax())
    i = 32 * j
    summary['example'] = dict(abc=str(data.sim_id[idx[i]]), spec_id=data.rows.spec_id[j],
                              planet=data.rows.pl_name[j])
    example = np.stack([clean[i], styled[i], real[j]])
    example[:, ~data.mask[j].numpy()] = np.nan
    return summary, matches, example, {**values, 'jwst': target}
