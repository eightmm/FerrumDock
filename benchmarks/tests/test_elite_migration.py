import copy
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import rdkit
    from scipy.spatial.transform import Rotation
except ImportError:
    np = None


@unittest.skipIf(np is None,'NumPy, SciPy, RDKit required')
class EliteMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
        import elite_migration
        cls.m = elite_migration

    def setUp(self):
        self.xyz = np.array([[1.,0.,0.],[2.,1.,3.],[0.,2.,0.],[0.,0.,3.],[0.,0.,0.]])
        self.indices = [4,0,3,2]
        self.q = Rotation.from_rotvec([.1,.2,.3])
        self.start = dict(atom_coords_angstrom=self.xyz.tolist(),pose=dict(
            torsions_rad=[0.,0.],translation_angstrom=[1.,-2.,.5],
            quaternion_wxyz=np.roll(self.q.as_quat(),1).tolist()))

    def fit(self,target):
        return self.m.rigid_transfer(self.start,self.indices,target,np.zeros(3),np.full(3,30.))

    def test_proper_transform_moves_anchor_hydrogens_and_orientation(self):
        rot = Rotation.from_rotvec([.4,-.8,.2])
        target = rot.apply(self.xyz)+[4.,3.,-1.]
        before = copy.deepcopy(self.start)
        frame,xyz = self.fit(target[self.indices])
        np.testing.assert_allclose(xyz,target,rtol=0,atol=1e-12)
        np.testing.assert_allclose(frame[:3],rot.apply([1.,-2.,.5])+[4.,3.,-1.],rtol=0,atol=1e-12)
        q = Rotation.from_quat(np.roll(frame[3:],-1))
        np.testing.assert_allclose(q.as_matrix(),(rot*self.q).as_matrix(),rtol=0,atol=1e-12)
        self.assertEqual(before,self.start)

    def test_reflection_degeneracy_and_out_of_box(self):
        target = self.xyz[self.indices]*[-1.,1.,1.]
        _,xyz = self.fit(target)
        self.assertFalse(np.allclose(xyz[self.indices],target))
        np.testing.assert_allclose(np.linalg.norm(xyz-xyz[0],axis=1),np.linalg.norm(self.xyz-self.xyz[0],axis=1))
        self.assertIsNone(self.fit(np.zeros((4,3))))
        self.assertIsNone(self.fit(target+80.))
        self.start['pose']['torsions_rad'][0]=.1
        with self.assertRaises(ValueError):
            self.fit(target)

    def test_spread_replay_anchors_and_atom_coordinates(self):
        f = dict(input_sha256={'ligand.fdmol':'a'*64},box_center_angstrom=[1,2,3],box_size_angstrom=[20,16,12])
        receiver = (f,self.indices,{1042:dict(raw_starts=[self.start]*16)},None)
        text,fitted,gaps = self.m.spread_schedule(receiver,[42])
        self.assertEqual(text,self.m.spread_schedule(receiver,[42])[0])
        self.assertEqual(gaps[1042][0],0)
        self.assertGreater(gaps[1042][1],0)
        for line in text.splitlines()[1:]:
            seed,slot,*frame = line.split()
            a = np.array(list(map(float,frame)))
            self.assertTrue(np.all(np.abs(a[:3]-[1,2,3])<=[10,8,6]))
            delta = Rotation.from_quat(np.roll(a[3:],-1))*self.q.inv()
            expected = delta.apply(self.xyz-[1,-2,.5])+a[:3]
            np.testing.assert_allclose(fitted[int(seed),int(slot)][0],expected,rtol=0,atol=1e-12)
        self.start['pose']['torsions_rad'][0]=.1
        with self.assertRaises(ValueError):
            self.m.spread_schedule(receiver,[42])

    def test_archive_revisits_earlier_elites_and_excludes_failed_history(self):
        donor = self.xyz[self.indices]
        # Same candidate ID in two generations must not collapse distinct poses.
        history = [({42+1000*i:({'status':'ok'},[(score,i,3,donor+shift)])},)
                   for i,(score,shift) in enumerate([(-10,0),(-4,1),(-8,3)])]
        f = dict(input_sha256={'ligand.fdmol':'hash'},box_center_angstrom=[0]*3,box_size_angstrom=[30]*3)
        receiver = (f,self.indices,{3042:dict(raw_starts=[self.start]*16)},None)
        def schedule():
            return self.m.schedule(history,receiver,[42],np.array([[0,1,2,3]]))
        _,fitted = schedule()
        self.assertEqual(fitted[3042,0][1],(0,3))
        self.assertEqual(fitted[3042,4][1],(2,3))
        history[1][0][1042][0]['status']='search_error'
        text,fitted = schedule()
        self.assertFalse(fitted)
        self.assertEqual(text,'hash\n3042 0 keep\n3042 4 keep\n')

    def test_schedule_cannot_change_unassigned_pose_or_inherit_torsions(self):
        before = {1042:dict(raw_starts=[copy.deepcopy(self.start) for _ in range(16)])}
        after = copy.deepcopy(before)
        after[1042]['elite_slots']=[0]
        fitted = {(1042,0):(self.xyz,17)}
        self.m.verify_frames(before,after,fitted)
        for slot in (0,1,4):
            changed = copy.deepcopy(after)
            changed[1042]['raw_starts'][slot]['pose']['torsions_rad'][0]=.7
            with self.assertRaises(ValueError):
                self.m.verify_frames(before,changed,fitted)
