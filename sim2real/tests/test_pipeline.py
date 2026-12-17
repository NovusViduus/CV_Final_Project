"""Exercise the actual training update, holdout scoring and reusable checkpoint."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sim2real import SimToReal
from sim2real.data import Spectra
from sim2real.evaluate import evaluate, retrieval
from sim2real.train import train


def fixture():
    rng = torch.Generator().manual_seed(19)
    x = .01 + .0002 * torch.randn((128, 52), generator=rng)
    m = torch.rand((4, 52), generator=rng) > .15
    labels = pd.DataFrame(dict(host=list('aabc'), pl_name=['A b', 'A b', 'B b', 'C b'],
                               bibcode=list('pqrs'), spec_id=list('abcd')))
    return Spectra(x, torch.full_like(x, .0001), x[:4] * m,
                   .0001 * m, m, labels, np.arange(len(x)), pd.DataFrame())


class PipelineTests(unittest.TestCase):
    def test_training_round_trip_and_gaps(self):
        torch.set_num_threads(1)
        d = fixture()
        gen, enc, history = train(d, steps=3, seed=44)
        self.assertTrue(np.isfinite(history).all())
        model = SimToReal(gen, enc, np.linspace(7, .5, 52))
        with tempfile.TemporaryDirectory() as dirname:
            path = Path(dirname) / 'tiny.pt'
            model.save(path)
            other = SimToReal.load(path)
        x, m = d.depth.numpy(), d.mask.numpy()
        np.testing.assert_array_equal(other.embed(x, m), model.embed(x, m))
        result = other.refine(x, m, seed=42)
        np.testing.assert_array_equal(np.isnan(result), ~m)
        np.testing.assert_allclose(np.nanstd(result, axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(result, model.refine(x, m, seed=42))
        with self.assertRaises(ValueError):
            other.embed(x, np.zeros_like(m))
        with self.assertRaises(ValueError):
            other.refine(x[:, :-1])
        summary, matches, example, _ = evaluate(d, gen, enc, seed=123)
        self.assertEqual(summary['abc_match_32']['queries'], 128)
        self.assertEqual(summary['jwst_archive']['queries_with_other_paper'], 2)
        self.assertEqual(len(matches), 2)
        self.assertEqual(example.shape, (3, 52))

    def test_retrieval_with_same_mask_distractors(self):
        x = torch.eye(32).repeat(2, 1)
        self.assertEqual(retrieval(x, x), 1.)
        self.assertEqual(retrieval(x, x.roll(1, 0)), 0.)
