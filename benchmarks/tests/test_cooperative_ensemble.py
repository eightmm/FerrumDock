import copy
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import rdkit
except ImportError:
    np = None


@unittest.skipIf(np is None,'RDKit and NumPy required')
class CooperativeEnsembleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
        import cooperative_ensemble
        cls.ce = cooperative_ensemble

    def test_split_budget_shared_sibling_and_fallback(self):
        arms = self.ce.recipes({'arms':{'energy4':[0,1],'diverse2':[0,7]}})
        for name,seq in arms.items():
            self.assertEqual(sum(cap for _,_,cap in seq),32768)
            if name!='full':
                self.assertEqual(seq[0],(0,0,16384))
                self.assertEqual(seq[1][1],1)
        arms = self.ce.recipes({'arms':{'energy4':[0,0],'diverse2':[0,0]}})
        self.assertEqual(arms['split'],arms['diverse2'])
        self.assertNotEqual(arms['split'][0],arms['split'][1])

    def test_reference_mapping_changes_serial_not_coordinates(self):
        original = [dict(serial=2,coords=[1,2,3]),dict(serial=4,coords=[3,4,5])]
        mapped = self.ce.remap(original,[4,2],[9,1])
        self.assertEqual(mapped[0],dict(serial=9,coords=[3,4,5]))
        self.assertEqual(original[1]['serial'],4)
        for src,dst in [([4,4],[9,1]),([4,2],[1,1]),([4],[1])]:
            with self.assertRaises(ValueError):
                self.ce.remap(original,src,dst)

    def test_symmetry_strict_cutoff_and_stream_local_id(self):
        perms = np.array([[0,1],[1,0]])
        xyz = np.array([[0.,0.,0.],[5.,0.,0.]])
        poses = [(1,1,0,xyz+[0,2,0]),(1,0,0,xyz),(2,0,1,xyz[::-1]),(3,0,2,xyz+[0,-1.99,0])]
        chosen = self.ce.select(poses,perms)
        self.assertEqual([c[:3] for c in chosen],[(1,0,0),(1,1,0)])

    def test_cluster_radius_does_not_change_two_angstrom_hit_rule(self):
        from cooperative_clusters import classify
        xyz = np.zeros((1,3))
        pool = [(0,0,1,xyz+[3.,0.,0.]),(1,0,2,xyz+[2.,0.,0.])]
        def run(c):
            return classify(pool,np.array([[0]]),xyz[None,:,:],c)
        self.assertEqual(run(1.),dict(top1=0,top3=1,top9=1,modes=2))
        self.assertEqual(run(3.),dict(top1=0,top3=0,top9=0,modes=1))
        self.assertEqual(run(0.),run(1.))
        for c in (-1.,float('inf'),float('nan')):
            with self.assertRaisesRegex(ValueError,'cutoff'):
                run(c)

    def test_direct_refinement_replay_and_effort(self):
        from cooperative_refine import decode
        record = dict(atom_coords_angstrom=[[1.,2.,3.],[4.,5.,6.]],direct_objective=-4.)
        def run(header,xyz='1 2 3 4 5 6'):
            return decode(header+' 1 2 3 4 5 6 '+xyz,record,[1,0])
        e,x,n,status = run('-4 33 improved -5','2 3 4 5 6 7')
        self.assertEqual((e,n,status),(-5,33,'improved'))
        np.testing.assert_array_equal(x,[[5,6,7],[2,3,4]])
        self.assertEqual(run('-4 2 failed -4')[2],2)
        for header in ('-4 34 improved -6','-3 2 kept -3','-4 3 improved -4','-4 2 kept -5'):
            with self.assertRaises(ValueError):
                run(header)
        with self.assertRaises(ValueError):
            run('-4 2 kept -4','1 2 3 4 5 7')

    def test_starts_protect_rigid_and_random_slots(self):
        base = [dict(record='cohort',seed=42,raw_starts=[dict(pose=dict(torsions_rad=[1.0],translation_angstrom=[1.,2.,3.])) for _ in range(16)])]
        actual = copy.deepcopy(base)
        for slot in actual[0]['raw_starts'][:8]:
            slot['pose']['torsions_rad']=[0.]
        self.ce.check_starts(actual,base,2)
        for slot,key in [(0,'translation_angstrom'),(8,'torsions_rad'),(0,'torsions_rad')]:
            wrong = copy.deepcopy(actual)
            wrong[0]['raw_starts'][slot]['pose'][key][0]=2.
            with self.assertRaises(ValueError):
                self.ce.check_starts(wrong,base,2)
