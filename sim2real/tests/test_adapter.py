"""The team pipeline calls adapt on arrays in physical transit-depth units."""
import unittest

import numpy as np

from ext3_domain import adapt


class AdapterTests(unittest.TestCase):
    def test_units_mask_error_bound_and_batch_independence(self):
        rng = np.random.default_rng(71)
        x = .012 + .0003 * rng.normal(size=(3, 52))
        err = rng.uniform(1e-5, 3e-4, x.shape)
        m = rng.random(x.shape) > .2
        x[~m] = np.nan
        err[~m] = np.nan
        original = x.copy()
        y = adapt(x, err, m)
        self.assertEqual(y.shape, x.shape)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(np.isnan(y), ~m)
        np.testing.assert_allclose(np.nanmean(x, 1), np.nanmean(y, 1), atol=1e-12)
        self.assertTrue(np.all(np.abs(y[m] - x[m]) <= err[m] + 1e-14))
        self.assertGreater(np.nanmax(np.abs(y - x)), 1e-7)
        np.testing.assert_allclose(y[:1], adapt(x[:1], err[:1], m[:1]), atol=1e-10)
        changed = np.where(m, x, 999.)
        np.testing.assert_allclose(adapt(changed, err, m)[m], y[m], atol=1e-12)

    def test_flat_and_sparse_rows_are_unchanged(self):
        x = np.full((2, 52), .003)
        x[0, :3] += .0001
        m = np.ones_like(x, bool)
        m[0, 5:] = False
        np.testing.assert_array_equal(adapt(x, x / 100, m), x)

    def test_invalid_shape_rejected(self):
        x = np.ones((1, 52))
        for d, e, m in [(x[0], x, x), (x, x, x[:, :-1]), (x, x[:, :1], x)]:
            with self.assertRaises(ValueError):
                adapt(d, e, m > 0)
