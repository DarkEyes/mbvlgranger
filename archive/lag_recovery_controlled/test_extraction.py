import unittest

from dtaidistance import dtw
import numpy as np

from extraction import check_closed_path, latest_source_lags, witness_path


class LatestSourceTests(unittest.TestCase):
    def test_one_to_one_signed_and_uncovered(self):
        result = latest_source_lags([(0, 1), (2, 2), (4, 3)], 5, 5)
        np.testing.assert_array_equal(result, [np.nan, 1, 0, -1, np.nan])

    def test_many_sources_to_one_target(self):
        path = np.array([(10, 15), (12, 15), (11, 15), (12, 15)])
        original = path.copy()
        lag = latest_source_lags(path, 20, 20)
        self.assertEqual(lag[15], 3)
        self.assertEqual(np.isfinite(lag).sum(), 1)
        np.testing.assert_array_equal(path, original)

    def test_one_source_to_many_and_asymmetry(self):
        path = np.array([(1, 1), (1, 2), (1, 3)])
        np.testing.assert_array_equal(latest_source_lags(path, 5, 5), [np.nan, 0, 1, 2, np.nan])
        np.testing.assert_array_equal(latest_source_lags(path[:, ::-1], 5, 5),
                                      [np.nan, -2, np.nan, np.nan, np.nan])

    def test_rebased_partial_path(self):
        local_one_based = np.array([(1, 1), (2, 1), (3, 2)])
        observed = local_one_based - 1 + [2, 5]
        result = latest_source_lags(observed, 9, 9)
        np.testing.assert_array_equal(result[4:8], [np.nan, 2, 2, np.nan])
        self.assertTrue(np.isnan(latest_source_lags([], 9, 9)).all())

    def test_rejects_invalid_indices(self):
        for path in ([(3, 0)], [(0, -1)], [(0.5, 0)], [(1,)]):
            with self.subTest(path=path), self.assertRaises(ValueError):
                latest_source_lags(path, 3, 3)

    def test_backend_orientation_and_decreasing_lag(self):
        x = np.array([0., 2., 5., 10., 11., 13.])
        source = np.array([0, 0, 1, 2, 4, 5])
        y = x[source]
        distance, costs = dtw.warping_paths(y, x, window=2, use_pruning=True)
        path = np.asarray(dtw.best_path(costs))[:, ::-1]
        witness = witness_path(source)
        expected = [0, 1, 1, 1, 0, 0]
        for candidate in (path, witness):
            check_closed_path(candidate, len(x), 1)
            np.testing.assert_array_equal(latest_source_lags(candidate, len(x), len(y)), expected)
        self.assertTrue(np.isfinite(distance))
        self.assertIn((3, 4), map(tuple, witness))


if __name__ == "__main__":
    unittest.main()
