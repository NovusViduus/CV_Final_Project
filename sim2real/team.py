"""Publish the default retrieval scores locally and exercise the team's Extension 2."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ext3_domain import REFERENCE
from spectra_loader import load_real
from .data import select_jwst
from .transfer import SimToReal


def figure_scores(summary):
    """Convert fractional ABC scores and JWST hit counts to a common percentage."""
    abc, jwst = summary['abc_match_32'], summary['jwst_archive']
    rows = []
    for name, key in [('Raw', 'raw'), ('Encoder', 'encoder'), ('Combined', 'combined')]:
        for target, value in [('ABC', abc[key]), ('JWST archive', jwst[key] / jwst['queries'])]:
            rows.append((name, target, 'Top-1 match (%)', 100 * value))
    return pd.DataFrame(rows, columns=['model', 'target', 'metric', 'value'])


def compare():
    """Evaluate the same real records twice. Keep metadata, errors and masks fixed."""
    from ext2_composition.predict import CompositionModel
    from pipeline.extensions import ext3_adapt
    from pipeline.match import MIN_COVERAGE, PLANETS_CSV
    from pipeline.run import planet_aux

    real = load_real('data/shared')
    model = CompositionModel.load('ext2_composition/runs/best')
    if not (np.allclose(model.wl, real.wl)
            and np.allclose(model.wl, SimToReal.load(REFERENCE / 'transfer.pt').wl)):
        raise ValueError('Wavelength grids disagree.')
    rows = select_jwst(real)
    rows = rows[(rows.split == 'test') & (rows.bins >= MIN_COVERAGE * len(real.wl))]
    ix = rows.index.to_numpy()
    depth, err, mask = real.depth[ix], real.err[ix], real.mask[ix]
    changed = ext3_adapt(depth, err, mask)
    planets = pd.read_csv(PLANETS_CSV).set_index('pl_name')
    aux = planet_aux(planets.reindex(rows.pl_name))
    table = rows[['pl_name', 'spec_id', 'bins']].reset_index(drop=True)
    table['model_id'] = model.model_id
    table['mean_abs_change_ppm'] = np.nanmean(np.where(mask, abs(changed - depth), np.nan), 1) * 1e6
    for stage, x in [('before', depth), ('after', changed)]:
        prediction = model.predict(x, err, mask, aux)
        for kind in ('mean', 'sigma'):
            values = prediction[kind]
            if not np.isfinite(values.to_numpy()).all() or (kind == 'sigma' and (values <= 0).any().any()):
                raise ValueError(f'Invalid {kind} from the composition model.')
            table = table.join(values.add_prefix(f'{stage}_{kind}_'))
    return table


if __name__ == '__main__':
    torch.set_num_threads(1)
    out = Path('results/ext3')
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((REFERENCE / 'metrics-5330.json').read_text())['test']
    figure_scores(summary).to_csv(out / 'metrics.csv', index=False)
    predictions = compare()
    predictions.to_csv(out / 'jwst_comparison.csv', index=False)
    print(f"Compared {len(predictions)} spectra of {predictions.pl_name.nunique()} planets.")
