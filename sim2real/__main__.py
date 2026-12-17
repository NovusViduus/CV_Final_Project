"""Run from the repository root with python -m sim2real."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import load_data
from .evaluate import composition, evaluate, probe
from .figures import make_figures
from .train import train
from .transfer import SimToReal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/shared'))
    parser.add_argument('--out', type=Path, default=Path('results/sim2real'))
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=5330, help="Training seed")
    parser.add_argument('--eval-seed', type=int, default=5330, help="Keep evaluation draws fixed across runs")
    parser.add_argument('--checkpoint', type=Path, help="Evaluate fitted weights instead of training")
    parser.add_argument('--predictor', help="Extension 2 wrapper, module:function(depth, err, mask)")
    args = parser.parse_args()
    if args.steps < 1 or min(args.seed, args.eval_seed) < 0:
        parser.error('Use positive steps and a nonnegative seed.')

    torch.set_num_threads(1)
    wl, parts = load_data(args.data)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.checkpoint:
        model = SimToReal.load(args.checkpoint)
        if not np.allclose(model.wl, wl):
            raise ValueError("The data and checkpoint use different wavelength grids.")
    else:
        gen, enc, history = train(parts['train'], args.steps, args.seed)
        model = SimToReal(gen, enc, wl)
        model.save(out / 'transfer.pt')
        pd.DataFrame(history, columns=['step', 'D', 'G', 'l1', 'abc_nce', 'jwst_nce']).to_csv(
            out / 'training.csv', index=False)

    summary = {'seed': None if args.checkpoint else args.seed, 'eval_seed': args.eval_seed,
               'steps': None if args.checkpoint else args.steps,
               'splits': {k: dict(abc=len(d.sim), jwst=len(d.depth), hosts=d.rows.host.nunique())
                          for k, d in parts.items()}}
    pd.concat([d.rows for d in parts.values()]).to_csv(out / 'jwst_splits.csv', index=False)
    for offset, split in enumerate(('val', 'test'), start=1):
        metrics, matches, example, roughness = evaluate(
            parts[split], model.generator, model.encoder, args.eval_seed + offset)
        summary[split] = metrics
        matches.to_csv(out / f'{split}_matches.csv', index=False)
        if split == 'test':
            pd.DataFrame({'wl_um': wl, 'abc_z': example[0], 'gan_z': example[1],
                          'jwst_z': example[2]}).to_csv(out / 'example.csv', index=False)
            make_figures(out, wl, example, roughness, metrics)

    test = parts['test']
    torch.manual_seed(args.eval_seed + 3)
    probe(parts['train'], test, model.generator, model.encoder).to_csv(
        out / 'abc_mae.csv', index_label='target')
    depth, err, mask = test.depth.numpy(), test.err.numpy(), test.mask.numpy()
    depth, err = np.where(mask, depth, np.nan), np.where(mask, err, np.nan)
    np.savez_compressed(out / 'jwst_test.npz', wl=wl, depth=depth, err=err, mask=mask,
                        embedding=model.embed(depth, mask), spec_id=test.rows.spec_id.to_numpy(str))
    if args.predictor:
        module, name = args.predictor.split(':')
        predict = getattr(importlib.import_module(module), name)
        predictions = composition(predict, depth, err, mask)
        ids = test.rows[['spec_id', 'pl_name']]
        pd.concat([ids, predictions], axis=1).to_csv(out / 'jwst_predictions.csv', index=False)
    summary['composition_predictor'] = args.predictor
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / 'metrics.json').write_text(result + '\n')
    print(result)
    print(f"Outputs in {out}")


if __name__ == '__main__':
    main()
