import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
except ImportError:
    np = None


@unittest.skipIf(np is None, 'NumPy and SciPy required')
class PocketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
        import pocket_frames
        cls.module = pocket_frames

    def setUp(self):
        self.p = self.module.Pocket.__new__(self.module.Pocket)
        self.p.tree = cKDTree([[0.,0.,0.]])
        self.p.probes = self.p.contacts = self.p.changed = 0
        self.p.receiver = self.p.donor = [('lig','C',False,False,0,True,(0,0,0))]
        self.p.rec = [('ALA','C',False,False,0,True,(0,0,0))]

    def test_contacts_prefer_novel_nonempty_stable_rank(self):
        rank = self.module.novel_rank
        self.assertEqual(rank([set(),{1},{2}]),1)
        self.assertEqual(rank([{1},set(),set()]),1)
        self.assertEqual(rank([{1,2},{1},set(),{3}]),3)
        self.assertEqual(rank([{1,2},{2,3},{1,3}]),1)

    def test_archive_uses_each_generation_graph_and_counts_old_donors(self):
        from shared_archive import Archive
        archive = Archive.__new__(Archive)
        archive.stage, archive.older, archive.changed = 3, 0, 0
        archive.donor, archive.receiver = 'A', 'B'
        seen = []
        def fp(x, ligand):
            seen.append(ligand)
            return {x}
        archive.fp = fp
        bank = [(0,2,0,1),(1,0,1,1),(2,1,2,2),(3,2,3,3),(4,1,4,4)]
        self.assertEqual(archive.novel(bank[:1]),bank[:1])
        self.assertEqual(archive.novel(bank),[bank[0],bank[2]])
        self.assertEqual(seen,['A','A','B','A'])
        self.assertEqual((archive.changed,archive.older),(1,1))

    def test_surface_preserves_distance_floor_before_maximizing_worse_fit(self):
        from cooperative_donors import Surface
        guide = Surface.__new__(Surface)
        guide.changed = 0
        scores = iter((np.array([10,8,4,5]),np.array([10,0,4,5])))
        guide.assess = lambda *args: next(scores)
        candidates = [(None,np.zeros((4,1,3)))]*2
        # First pair misses the spread floor, second has one poor fit.
        self.assertEqual(guide.spread(candidates,[0],None,None,np.array([80.,100.,95.,81.])),3)
        self.assertEqual(guide.changed,1)

    def test_radius_finds_widest_low_energy_pair_without_padding(self):
        from cooperative_donors import adaptive_bank
        perms = np.array([[0]])
        def pose(i,x,e):
            return e,0,i,np.array([[x,0.,0.]])
        a,b,c = pose(0,0,0),pose(1,1.5,1),pose(2,3.,2.01)
        bank,radius = adaptive_bank([c,b,a],perms)
        self.assertEqual((radius,bank[1][2]),(1.,1))
        self.assertEqual(adaptive_bank([a,pose(1,3.,2.)],perms)[1],3.)
        self.assertEqual(len(adaptive_bank([a],perms)[0]),1)
        self.assertEqual(adaptive_bank([],perms)[0],[])

    def test_balanced_partner_retains_leader_and_energy_band(self):
        from cooperative_donors import Balanced
        guide = Balanced.__new__(Balanced)
        guide.changed,guide.donor,guide.perms = 0,None,np.array([[0]])
        guide.fp = lambda xyz,lig: {int(xyz[0,0])//4}
        bank = [(e,0,i,np.array([[x,0.,0.]])) for i,(x,e) in enumerate([(0,0),(2,1),(4,3),(12,3.01)])]
        self.assertEqual([x[2] for x in guide.novel(bank)],[0,2])
        self.assertEqual(guide.changed,1)

    def test_pocket_avoids_overlap_and_box_excursions_before_spread(self):
        xyz = np.array([[[0.,0.,0.]],[[3.,0.,0.]],[[4.,0.,0.]],[[12.,0.,0.]]])
        pick = self.p.spread([(None,xyz)]*2,[0],np.zeros(3),np.full(3,16),np.array([1,2,3,10]))
        self.assertEqual((pick,self.p.probes,self.p.changed),(2,8,1))
        with self.assertRaisesRegex(ValueError,'invalid probes'):
            self.p.assess(xyz*np.nan,np.zeros(3),np.ones(3))

    def test_contact_mutation_keeps_anchor_and_orientation_consistent(self):
        anchor = np.array([3.5,0.,0.])
        xyz = np.array([[4.4,0.,0.],[1.,0.,2.]])
        frame = ([*anchor,1.,0.,0.,0.],xyz)
        def change(donor):
            return self.p.mutate(frame,donor,[0],np.zeros(3),np.full(3,16),np.random.default_rng(42))
        self.assertIs(change(np.array([[8.,0.,0.]])),frame)
        values, moved = change(np.array([[3.5,0.,0.]]))
        self.assertEqual(self.p.probes,9)
        self.assertEqual(values,change(np.array([[3.5,0.,0.]]))[0])
        rot = Rotation.from_quat(np.roll(values[3:],-1))
        np.testing.assert_allclose(rot.apply(xyz-anchor)+values[:3],moved,atol=1e-12,rtol=0)
        self.assertTrue(np.all(np.abs(values[:3])<=8))
