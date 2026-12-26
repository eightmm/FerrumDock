import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy
    from rdkit import Chem
except ImportError:
    np = None


@unittest.skipIf(np is None, 'NumPy, SciPy and RDKit required')
class Pool34Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
        try:
            import pool34
            import report34
            import loss34
            import prune37
            cls.loss = loss34
            cls.prune = prune37
            cls.pool = pool34
            cls.report = report34
        finally:
            sys.path.pop(0)

    def test_symmetry_does_not_align_or_remove_boundary(self):
        x = np.array([[0.,0.,0.],[4.,0.,0.]])
        xyz = np.array([x,x[::-1],x+[2.,0.,0.]])
        d,s = self.pool.agreement(xyz,[(0,1),(1,0)])
        self.assertEqual(d[0,1],16.)
        self.assertEqual(s[0,1],0.)
        self.assertEqual(s[0,2],4.)
        self.assertEqual(self.pool.greedy(np.zeros(3),s),[0,2])
        with self.assertRaises(ValueError):
            self.pool.agreement(xyz,[(0,0)])

    def test_one_vote_per_other_stream(self):
        xyz = np.array([[[v,0.,0.]] for v in (0.,0.,1.,1.,2.,9.)])
        d,_ = self.pool.agreement(xyz,[])
        support = self.pool.votes(d,np.array([0,0,1,1,2,3]))
        np.testing.assert_allclose(support,[2/3]*5+[0.])

    def test_policy_separation_and_ties(self):
        xyz = np.array([[[v,0.,0.]] for v in (0.,3.,6.,9.)])
        picks = dict(self.pool.policies(xyz,[(0,)],np.arange(4),np.array([0.,0.,1.,2.]),
                                        np.array([0.,0.,2.,0.]),np.array([5.,0.,1.,2.])))
        self.assertEqual(len(picks),24)
        self.assertEqual(picks[self.pool.BASE],[0,1,2,3])
        self.assertEqual(picks['i1_e0_v0_d0'][0],2)
        self.assertEqual(picks['i0_e1_v0_d0'][0],1)
        for k,p in picks.items():
            self.assertEqual(p[0],picks[k[:-1]+'0'][0])

    def test_pruning_trace_and_hybrid_boundary(self):
        xyz = np.array([[[v,0.,0.]] for v in (0.,1.5,4.)])
        distances = self.pool.agreement(xyz,[])
        keys = np.arange(3.)
        _,raw,blocker,rank,why = self.loss.trace(keys,distances[0],[False,True,False])
        self.assertEqual((raw,blocker,rank,why),(1,0,0,'suppressed'))
        self.assertEqual(self.loss.trace(keys,distances[0],[False]*3)[-1],'absent')
        across = dict(self.prune.variants(keys,distances,np.arange(3)))
        same = dict(self.prune.variants(keys,distances,np.zeros(3)))
        self.assertEqual(across['direct_hybrid'],[0,1,2])
        self.assertEqual(same['direct_hybrid'],[0,2])
        self.assertEqual(across['direct_2.0'],[0,2])

    def test_adaptive_boundary(self):
        self.assertEqual(self.report.choose_arm({'alternative':'3'},5),'two3')
        self.assertEqual(self.report.choose_arm({'alternative':'3'},6),'multi')
