"""Checks at the shared loader, model, and composition boundaries."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from sim2real.data import observed, physical, select_jwst
from sim2real.models import Encoder, Generator, contrast, standardize
from sim2real.evaluate import roughness, repeated_planets, composition


class TransferTests(unittest.TestCase):
    def test_loader_keeps_hosts_together_and_filters_bad_bins(self):
        x = np.tile(np.arange(10, 20) / 1000, (6, 1))
        r = SimpleNamespace(
            depth=x, err=x.copy(), mask=np.ones_like(x, bool),
            meta=pd.DataFrame(dict(
                pl_name=["TOI-270 b", "TOI-270 d", "TOI-270 b", "A b", "B c", "C d"],
                facility=["NASA (JWST)", "jwst", "Hubble", "JWST", "JWST", "JWST"],
                spec_id=list("abcdef"))))
        r.err[3, :3] = 0
        r.mask[4, :2] = False
        r.depth[5, :3] = np.nan
        rows = select_jwst(r)
        self.assertEqual(list(rows.spec_id), list("abe"))
        self.assertEqual(rows.host.iloc[0], rows.host.iloc[1])
        self.assertEqual(rows.split.iloc[0], rows.split.iloc[1])
        self.assertEqual(rows.bins.iloc[-1], 8)
        self.assertFalse(observed(r)[5, 0])

    def test_simulated_depth_and_noise_quality(self):
        x = np.array([[.001, .002], [.01, 1.01], [.02, .02], [.02, .03]])
        n = np.full_like(x, 1e-5)
        n[-1, 0] = -1
        self.assertEqual(physical(x, n).tolist(), [True, False, False, False])

    def test_masked_values_never_leak_into_features(self):
        torch.manual_seed(42)
        x = torch.randn(3, 52)
        m = torch.rand_like(x) > .3
        dirty = x.masked_fill(~m, float('nan'))
        z = standardize(dirty, m)
        torch.testing.assert_close(z, standardize(x, m))
        self.assertTrue((z[~m] == 0).all())
        gen, enc = Generator(), Encoder(52)
        noise = torch.randn_like(x)
        styled = gen(z, m, noise)
        self.assertTrue((styled[~m] == 0).all())
        self.assertFalse(torch.allclose(styled, gen(z, m, -noise)))
        torch.testing.assert_close(enc(styled).norm(dim=1), torch.ones(3))
        self.assertTrue(torch.isfinite(standardize(torch.ones_like(x), m)).all())

    def test_flat_fractional_depth_has_no_shape(self):
        x = torch.full((1, 52), .003)
        torch.testing.assert_close(standardize(x, x > 0), torch.zeros_like(x))

    def test_contrast_pairs_and_adjacency(self):
        eye = torch.eye(4)
        self.assertLess(contrast(eye, eye), contrast(eye, eye.roll(1, 0)))
        z = torch.tensor([[1., 2., 0., 10., 11.]])
        self.assertAlmostEqual(roughness(z, z != 0).item(), 1.)

    def test_real_matching_ignores_self_and_requires_overlap(self):
        x = torch.arange(12.).repeat(4, 1)
        x[2] = -x[2]
        m = torch.ones_like(x, dtype=torch.bool)
        m[3, :7] = False
        rows = pd.DataFrame(dict(spec_id=list('abcd'), pl_name=['A b','A b','C b','C b'],
                                 bibcode=['x', 'x', 'y', 'z'], host=['a', 'a', 'c', 'c']))
        matched = repeated_planets(x, m, rows, Encoder(12))
        self.assertEqual(list(matched.spec_id), ['a','b'])
        self.assertEqual(list(matched.raw_match), ['b','a'])

        self.assertTrue(matched.raw_same_paper.all())
        self.assertEqual(matched.other_paper_positives.sum(), 0)

    def test_misordered_composition_rows_rejected(self):
        from spectra_loader import TARGETS
        x = np.ones((2, 52))
        def reversed_rows(d, e, m):
            return pd.DataFrame(np.zeros((2, 6)), columns=TARGETS, index=[1, 0])
        with self.assertRaises(ValueError):
            composition(reversed_rows, x, x, x > 0)

    def test_named_composition_outputs_only(self):
        x = np.ones((2, 52))
        with self.assertRaises(ValueError):
            composition(lambda d, e, m: np.zeros((2, 6)), x, x, x > 0)
        from spectra_loader import TARGETS
        predict = lambda d, e, m: pd.DataFrame({k: [i, i] for i, k in enumerate(TARGETS[::-1])})
        df = composition(predict, x, x, x > 0)
        self.assertEqual(list(df.columns), TARGETS)
        self.assertEqual(df.log_CO.iloc[0], TARGETS[::-1].index('log_CO'))


if __name__ == '__main__':
    unittest.main()
