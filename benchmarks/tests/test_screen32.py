import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'NumPy required')
class Rerank32Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
        try:
            import screen32
            cls.module = screen32
        finally:
            sys.path.pop(0)

    def test_masks_charge_gating_and_stable_ties(self):
        dims = (2,1,3)
        base = np.zeros((*dims,3))
        extra = np.zeros((*dims,11))
        raw = np.zeros((*dims,20))
        raw[:,:,1,12] = -12.
        extra[:,:,2,3] = -1.
        network = np.zeros((*dims,5))
        network[:,:,0,0] = 1.
        basin = np.zeros((*dims,12))
        returned = np.zeros(dims)
        returned[:,:,2] = 1.
        v = self.module.keys(base,extra,raw,np.array([True,False]),network,basin,returned)
        picks = self.module.select(*v)
        self.assertEqual(picks.shape,(4098,2,1))
        self.assertEqual(picks[0,:,0].tolist(),[0,0])
        self.assertEqual(picks[1,:,0].tolist(),[1,1])
        for mask in (256,4097):
            self.assertEqual(picks[mask,:,0].tolist(),[0,1])
        for mask in (512,2048):
            self.assertEqual(picks[mask,:,0].tolist(),[2,2])
        self.assertEqual(self.module.describe(513),'unsatisfied+metal')
