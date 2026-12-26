import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'optional scipy environment')
class RerankPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'posebusters_v2'))
        try:
            import rerank_pilot
            cls.p = rerank_pilot
        finally:
            sys.path.pop(0)

    def test_hydrogen_direction(self):
        np = self.p.np
        dh = np.array([[1., 0., 0.]])
        for sign, expected in ((1, -.5), (-1, 0)):
            self.assertAlmostEqual(self.p.hydrogen(dh, dh * sign * 1.95, np.array([1.95])), expected)

    def test_charge_cutoff_and_burial(self):
        np = self.p.np

        def atoms(x):
            n = len(x)
            return SimpleNamespace(xyz=np.array(x), q=np.ones(n), heavy=np.ones(n, bool),
                                   acceptor=np.ones(n, bool), hd=np.zeros(n, bool),
                                   parent=np.full(n, -1))

        lig = atoms([[0., 0., 0.]])
        for dist, count, burial in ((4., 7, 0), (4., 8, .25), (8., 8, 0), (9., 8, 0)):
            rec = atoms([[dist, 0., 0.]] * count)
            hb, charge, penalty = self.p.corrections(lig, lig.xyz, rec, self.p.cKDTree(rec.xyz))
            self.assertEqual((hb, penalty), (0., burial))
            self.assertAlmostEqual(charge, count * 8 / 16 * .75**2 if dist == 4 else 0.)
