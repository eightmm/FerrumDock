import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    from scipy.spatial import cKDTree
except ImportError:
    np = None


@unittest.skipIf(np is None, 'optional NumPy/SciPy contact experiments')
class ContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = str(Path(__file__).resolve().parents[1] / 'empirical_scoring')
        sys.path.insert(0, path)
        try:
            import contacts25
            import directional25
            cls.c = contacts25
            cls.d = directional25
        finally:
            sys.path.remove(path)

    def test_direction_and_degenerate_geometry(self):
        d = np.zeros(3)
        h = np.array([1., 0., 0.])
        self.assertTrue(self.d.good(d, h, 3*h))
        for a in (h, -h, 4*h, np.array([1., 2., 0.])):
            self.assertFalse(self.d.good(d, h, a))
        self.assertFalse(self.d.good(d, d, h))

    def test_polar_role_dedup_and_short_exclusion(self):
        rec = [('ASP A   1', 'OA', False, True, -1, False, (r, 0., 0.))
               for r in (1.9, 3.5)]
        lig = [('L', 'N', True, False, 1, False, None)]
        fp, counts = self.c.fingerprint(np.zeros((1, 3)), lig, rec,
                                        cKDTree([r[-1] for r in rec]))
        self.assertEqual(counts['short'], 1)
        self.assertEqual(counts['polar'], 1)
        self.assertEqual({v[0] for v in fp}, {'polar', 'ionic'})

    def test_seed_consensus_excludes_self_and_other_seeds_tail(self):
        info = [({'a'} if i < 20 or i % 20 >= 3 else {'b'}, {}) for i in range(100)]
        xyz = np.zeros((100, 1, 3))
        xyz[20:, 0, 0] = 3.
        v = self.c.selectors(info, xyz)[0]
        self.assertEqual((v['cross'], v['same'], v['support']), (0., 1., 0.))
