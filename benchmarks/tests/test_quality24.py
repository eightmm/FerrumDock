import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'optional numpy experiment')
class Frozen24Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = str(Path(__file__).resolve().parents[1] / 'empirical_scoring')
        sys.path.insert(0, path)
        try:
            import frozen24
            import sweep24
            cls.f = frozen24
            cls.s = sweep24
        finally:
            sys.path.remove(path)

    def test_full_grid_and_vdw_quarantine(self):
        w = self.s.masks()
        self.assertEqual(w.shape, (131072,20))
        self.assertEqual(np.count_nonzero(w[:,self.s.VDW]),65536)
        self.assertEqual((w==self.f.CORE).all(axis=1).sum(),1)
        hits = np.ones(len(w))
        hits[w[:,self.s.VDW]>0] = 99
        self.assertEqual(self.s.pick(w,hits),0)

    def test_raw_order_finiteness_and_missing_columns(self):
        c = dict(core_v1_score=1., raw_terms=dict.fromkeys(self.f.TERMS,0.))
        c['raw_terms']['vina_inter'] = 1.
        x,order = self.f.features([c,c])
        self.assertEqual(order.tolist(),[0,1])
        self.assertEqual(x.shape,(2,20))
        c['raw_terms']['hbond'] = float('nan')
        with self.assertRaises(ValueError):
            self.f.features([c])
        del c['raw_terms']['hbond']
        with self.assertRaises(ValueError):
            self.f.features([c])

    def test_padding_and_fit_avoid_invalid_candidates(self):
        x = np.zeros((1,3,20))
        x[0,:,0] = [2,3,0]
        x[0,1,4] = -4
        valid = np.array([[True,True,False]])
        w = self.s.tune(x,valid,np.array([[False,True,False]]),self.f.CORE)
        self.assertEqual(w[self.s.VDW],0)
        self.assertEqual(self.s.scores(x,valid,w[None,:]).argmin(axis=2).item(),1)
