import importlib.util
import unittest

import numpy as np

from calibration import fit


@unittest.skipUnless(importlib.util.find_spec("scipy"), "optional calibration dependency")
class CalibrationTests(unittest.TestCase):
    def test_recording_split(self):
        requests = [([[2, 1], [0, 1]], [True, False]), ([[1, 3], [1, 8]], [True, False])]
        examples = {key: requests for key in range(4)}
        weights = fit(examples, 0)
        self.assertGreater(weights[0], 0)
        self.assertLess(weights[1], 0)
        examples[0] = [([[0, 1], [9, 1]], [True, False])]
        np.testing.assert_array_equal(weights, fit(examples, 0))

    def test_unsupported_query(self):
        with self.assertRaises(ValueError):
            fit({0: [], 1: [([[0, 1]], [False])]}, 0)
