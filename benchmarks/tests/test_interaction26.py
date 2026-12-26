import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'requires NumPy')
class Interaction26(unittest.TestCase):
    def test_mask_bits_and_stable_order(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
        try:
            from interaction26 import scores
        finally:
            sys.path.pop(0)
        base = np.array([[2., 8., -1.]] * 3)
        features = np.tile(np.array([-1., -.9, -.8, -.7, -.6, -.5, -.4, -.3, -2., -4., .25]), (3, 1))
        for mask in range(64):
            s = scores(base, features, mask)
            expected = 2.5 + 1.125 * features[0, mask % 8] * (.25 if mask >= 32 else 1.)
            if mask & 8:
                expected -= .3
            if mask & 16:
                expected -= .6
            np.testing.assert_allclose(s, expected)
            self.assertEqual(s.argmin(), 0)
        features[1, 8] = -3.
        self.assertEqual(scores(base, features, 8).argmin(), 1)
        self.assertEqual(scores(base, features, 0).argmin(), 0)
