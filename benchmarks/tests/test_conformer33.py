import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    np = None


@unittest.skipIf(np is None,'RDKit and NumPy required')
class ConformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
        try:
            import strain33
            import conf33
            import eval33
            import pair33
            cls.pair = pair33
            cls.strain,cls.conf,cls.report = strain33,conf33,eval33
        finally:
            sys.path.pop(0)

    def test_bounded_ensemble_underfill_requires_matching_effort(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
        try:
            try:
                from pool34 import validate_width
            except ModuleNotFoundError as exc:
                if exc.name=='scipy':
                    self.skipTest('SciPy required')
                raise
        finally:
            sys.path.pop(0)
        m = dict(configuration=dict(empirical_policy='empirical-core-v1;pool=20;pre_rmsd=default'),
                 effort=dict(empirical_evaluations=80))
        validate_width(m,16,True)
        for size,allow in [(16,False),(15,True),(20,True),(0,True),(21,True)]:
            with self.assertRaises(ValueError):
                validate_width(m,size,allow)
        m['configuration']['empirical_policy']='empirical-core-v1;pool=16;pre_rmsd=default'
        with self.assertRaises(ValueError):
            validate_width(m,16,True)

    def test_joint_replay_preserves_trials_and_same_pose_hit(self):
        a = dict(target='x', seed='42', arm='single', candidate_id='4', total_evaluations='78',
                 top1='0', top3='1', top9='1', rmsd='2.01')
        b = dict(a, arm='multi', top1='1', rmsd='2')
        first = dict(a, valid='1', joint='0', failed='')
        second = dict(b, valid='1', joint='1', failed='')
        check = self.pair.validate_trials
        check([a, b], [second, first])
        for change in [dict(joint='1'), dict(valid='2'), dict(failed='bond'),
                       dict(total_evaluations='1'), dict(candidate_id='9')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                check([a, b], [dict(first, **change), second])
        for rows in ([first], [first, first, second]):
            with self.assertRaises(ValueError):
                check([a, b], rows)
        for change in [dict(top9='0'), dict(rmsd='nan'), dict(top3='2'), dict(rmsd='2')]:
            with self.assertRaises(ValueError):
                check([dict(a, **change)])

    def test_graph_rejections(self):
        for smiles in ('CC.O','CC(O)F','FC=CCl','CB(O)O'):
            with self.subTest(smiles=smiles),self.assertRaises(self.strain.Unavailable):
                self.strain.graph(smiles)

    def test_pose_minimum_fixed_heavy_and_stereo(self):
        for smiles in ('C[C@H](O)F','C/C=C/Cl','[H]/N=C(\\N)c1ccccc1'):
            with self.subTest(smiles=smiles):
                m = self.strain.graph(smiles)
                native = Chem.AddHs(m)
                self.assertEqual(AllChem.EmbedMolecule(native,randomSeed=42),0)
                before = native.GetConformer().GetPositions()
                xyz = before[[a.GetIdx() for a in native.GetAtoms() if a.GetAtomicNum()!=1]]
                frozen,relaxed = self.strain.pose_energy(native,xyz,self.strain.identity(m))
                self.assertGreaterEqual(frozen+1e-5,relaxed)
                np.testing.assert_array_equal(native.GetConformer().GetPositions(),before)
                with self.assertRaisesRegex(RuntimeError,'order'):
                    self.strain.pose_energy(native,xyz[::-1],self.strain.identity(m))

    def test_quota_preserves_rank_one_and_global_diversity(self):
        pool = [(float(i),np.array([[2.*i,0.,0.]]),0,'first') for i in range(10)]
        pool += [(10.,np.zeros((1,3)),1,'second'),(11.,np.array([[30.,0.,0.]]),1,'second')]
        one = self.conf.select(pool,1)
        self.assertEqual([r[0] for r in one],[0.,11.,1.,2.,3.,4.,5.,6.,7.])
        self.assertEqual(len(self.conf.select(pool,2)),9)
        with self.assertRaises(ValueError):
            self.conf.select(pool,3)

    def test_pooling_and_incomplete_triples(self):
        values = [(0.,np.zeros((2,3))),(-1.,np.zeros((2,3))),(0.,np.array([[2.,0.,0.]]*2))]
        sel = self.conf.select(values)
        self.assertEqual([v[0] for v in sel],[-1.,0.])
        core = np.array([[0.,.01,.02],[0.,.01,.02]])
        frozen = np.array([[10.,0.,np.nan],[10.,0.,0.]])
        ok,picks = self.report.rank(core,frozen,np.zeros_like(frozen))
        self.assertEqual(ok.tolist(),[False,True])
        for key in ('local_linear','local_bounded'):
            self.assertEqual(picks[key].tolist(),[0,1])
