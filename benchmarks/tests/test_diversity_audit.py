import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
try:
    import numpy as np
    import diversity_audit as audit
    import diversity_fill as fill
except ModuleNotFoundError as exc:
    if exc.name not in {'numpy','scipy','rdkit'}:
        raise
    audit = None


@unittest.skipIf(audit is None,'requires numerical benchmark environment')
class DiversityAudit(unittest.TestCase):
    def test_threshold_and_uncapped_greedy(self):
        x = np.arange(20)*2.
        x[1] = 1.999
        self.assertEqual(audit.centers(np.square(x[:,None]-x)),[0,*range(2,20)])

    def test_symmetry_and_receptor_frame(self):
        a = np.array([[0.,0.,0.],[4.,0.,0.]])
        b = a + [0.,2.,0.]
        pool = [(i,x) for i,x in enumerate([a,a[::-1],b]+[a]*17+[b*4])]
        result = audit.measure(pool,[(0,1),(1,0)],pool[:3])
        self.assertEqual(result,dict(unique=3,unique20=2,unique_output=2))
        with self.assertRaises(ValueError):
            audit.measure(pool[:19],[(0,1)],pool[:1])

    def test_fill_keeps_score_leader_and_recovers_slot_after_symmetry_duplicate(self):
        a = np.array([[0.,0.,0.],[4.,0.,0.]])
        pool = [(0,a),(0,a[::-1])]+[(i,a+[0.,2.*i,0.]) for i in range(1,10)]
        perms = np.asarray([[0,1]]*32+[[1,0]])
        winners = fill.fill(pool,perms)
        self.assertEqual(fill.indices(pool,winners),[0,*range(2,10)])
        self.assertEqual(fill.indices(pool,fill.fill(pool[:2],perms)),[0])

    def test_fill_matches_full_matrix_with_stable_score_ties(self):
        rng = np.random.default_rng(571)
        for n in (2,9,160):
            pool = [(i%3,rng.normal(size=(2,3))) for i in range(n)]
            perms = np.asarray([[0,1],[1,0]])
            ranked = sorted(pool,key=lambda p:p[0])
            _,dist = audit.agreement(np.stack([p[1] for p in ranked]),perms)
            self.assertEqual(fill.indices(ranked,fill.fill(pool,perms)),audit.centers(dist)[:9])

    def test_balanced_pairs_not_ratios_of_aggregate_times(self):
        order = audit.timing.ORDER
        times = [(1+i//2)*(1.05 if arm=='B' else 1.) for i,arm in enumerate(order)]
        r = audit.paired_cost(times,order)
        for key in ('low_pct','high_pct','median_overhead_pct'):
            self.assertAlmostEqual(r[key],5.)
        for t,o in [(times[:-1],order),([0]+times[1:],order),(times,'A'*20),([np.nan]*20,order)]:
            with self.assertRaises(ValueError):
                audit.paired_cost(t,o)
