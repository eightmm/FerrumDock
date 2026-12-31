import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
try:
    import numpy as np
    import vina_route_report as report
    import vina_routes as routes
    import vina_held_routes as held
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy','scipy','rdkit','meeko'):
        raise
    report = None


@unittest.skipIf(report is None,'requires pinned chemistry environment')
class VinaRouteTests(unittest.TestCase):
    def test_preserve_two_conformers_not_eight_ligands(self):
        data = {'t':dict(arms={'diverse2':[0,1]*4},selected=[dict(path='a'),dict(path='b')],
                         receptor='r',box='b')}
        for arm,width in [('plain',1),('two_g1',2),('eight_g1',8)]:
            rows = list(routes.jobs(data,arm,42))
            self.assertEqual([r['ligand'] for r in rows],(['a','b']*4)[:width])
            self.assertEqual([r['seed'] for r in rows],[42+1000*i for i in range(width)])
            flags = routes.flags(arm)
            self.assertEqual(width*int(flags[flags.index('--exhaustiveness')+1]),1024)
            self.assertEqual(flags[flags.index('--mc-steps')+1],'30')
            self.assertEqual('--dump-empirical-pool' in flags,width>1)
            self.assertIn('--ordered-pair-gradients',flags)
        self.assertNotEqual(routes.flags('plain15'),routes.flags('plain'))

    def test_paired_build_order_and_target_bootstrap(self):
        pairs = list(held.order())
        self.assertEqual(len(pairs),30)
        for a,b in zip(pairs[::2],pairs[1::2],strict=True):
            self.assertEqual(a[:2],b[:2])
            self.assertEqual({a[2],b[2]},{0,1})
        rows = [dict(target=t,seed=s,policy=p,top1=int(t=='a' and p=='two_g1'),top9=1)
                for t in ('a','b') for s in held.SEEDS for p in held.ARMS]
        summary = held.summarize(rows,['a','b'])
        row, = [r for r in summary if r['metric']=='top1' and r['policy']=='two_g1']
        self.assertEqual((row['trials'],row['hits'],row['vs_plain_pp'],row['lo'],row['hi']),
                         (10,5,50,0,100))
        with self.assertRaises(ValueError):
            held.summarize(rows[:-1]+rows[:1],['a','b'])

    def test_flex_strata_preserve_pair_effort_and_reject_drift(self):
        from vina_flex_report import aggregate
        data = {t: dict(arms={'diverse2':[0,1]*4}, selected=[dict(receipt=dict(torsions=n))
                for _ in range(2)]) for t,n in [('a',7),('b',8)]}
        rows = [dict(target=t,seed=s,policy=p,top1=int(t=='a' and p=='two_g1'),top9=1,
                     calls=10+(s-44 if p=='two_g1' else 0),proposals=3)
                for t in data for s in held.SEEDS for p in held.ARMS]
        results = [r for r in aggregate(rows,data) if r['metric']=='top1' and r['policy']=='two_g1']
        self.assertEqual([(r['stratum'],r['hits'],r['unequal_calls']) for r in results],
                         [('all',5,8),('0-7',5,4),('8+',0,4)])
        self.assertEqual(results[0]['plain_calls'],results[0]['calls'])
        with self.assertRaises(ValueError):
            list(aggregate(rows[:-1]+rows[:1],data))
        data['b']['selected'][1]['receipt']['torsions'] = 7
        with self.assertRaises(ValueError):
            list(aggregate(rows,data))

    def test_pool_gap_cross_stream_ids_and_post_selection_accounting(self):
        from vina_pool_gaps import gaps, summarize
        ref = np.zeros((1,1,3))
        pool = [(i,np.array([[2.0 if i==9 else 3.,0.,0.]]),0,'ab'[i//5],i%5) for i in range(10)]
        lost = gaps(pool,pool[:9],ref,'ab')
        self.assertEqual((lost['pool_only'],lost['second_only'],lost['fill_loss']), (1,1,0))
        self.assertEqual((lost['hit_suppressed'],lost['all_hits_beyond_cut']), (0,1))
        gained = gaps(pool,pool[:1]+pool[9:],ref,'ab')
        self.assertEqual((gained['top1'],gained['top9'],gained['fill_gain']), (0,1,1))
        pool[3][1][0,0] = 1.
        blocked = gaps(pool,pool[:2],ref,'ab')
        self.assertEqual((blocked['both'],blocked['fill_loss'],blocked['absent']), (1,1,0))
        self.assertEqual((blocked['hit_suppressed'],blocked['all_hits_beyond_cut']), (1,0))
        with self.assertRaises(ValueError):
            gaps(pool,[pool[0],pool[2],pool[1]],ref,'ab')
        with self.assertRaises(ValueError):
            gaps(pool,pool[1:3],ref,'ab')
        with self.assertRaises(ValueError):
            gaps(pool+[pool[0]],pool[:1],ref,'ab')
        rows = [dict(target=t,seed=s,torsions=t,absent=int(t==8)) for t in range(39) for s in held.SEEDS]
        summary = list(summarize(rows))
        self.assertEqual(summary[-1]['targets_always_absent'],1)
        with self.assertRaises(ValueError):
            list(summarize(rows[:-1]+rows[:1]))
        dev = [dict(target=t,seed=42,torsions=t,absent=0) for t in range(64)]
        self.assertEqual(list(summarize(dev,dev=True))[0]['trials'],64)
        with self.assertRaises(ValueError):
            list(summarize(dev+dev,dev=True))

    def test_protected_tail_spacing_preserves_prefix_and_boundary(self):
        from vina_flex_fill import tail_indices
        x = np.array([0., 1.5, 2., 4., 5.499999, 5.5, 8.])
        distance = (x[:, None] - x[None, :]) ** 2
        original = [0, 2, 3, 6]
        self.assertEqual(tail_indices(distance, original), [0, 2, 3, 5, 6])
        self.assertEqual(tail_indices(distance[:3, :3], [0, 2]), [0, 2])
        with self.assertRaises(ValueError):
            tail_indices(distance, [0, 1, 3, 6])

    def test_tail_fill_tradeoff_uses_identical_pool_and_reference_only_for_hits(self):
        from vina_flex_fill import compare
        # All scores tied. The tighter spacing admits x=5.5 and displaces x=23.
        pool = [(0., np.array([[x, 0., 0.]]), 0, 'a', i)
                for i, x in enumerate([0., 2., 4., 5.5, 8., 11., 14., 17., 20., 23.])]
        original = pool[:3] + pool[4:]
        for x, y, gain, loss in [(23., 0., 0, 1), (5.5, 1.9, 1, 0), (0., 0., 0, 0)]:
            row = compare(pool, original, [[0]], np.array([[[x, y, 0.]]]))
            self.assertEqual((row['gain'], row['loss']), (gain, loss))
            self.assertEqual((row['base_modes'], row['tail_modes'], row['tail_unique_2a']), (9, 9, 8))

    def test_hits_use_receptor_frame_and_explicit_permutations(self):
        x = np.array([[0.,0.,0.],[5.,0.,0.]])
        refs = np.array([x,x[::-1]])
        self.assertEqual(report.outcome([x+3,x[::-1]],refs),(0,1))
        self.assertEqual(report.outcome([x+[2.,0.,0.]],refs),(1,1))
        self.assertEqual(report.outcome([],refs),(0,0))
        self.assertEqual(report.outcome([x],None),(None,None))
        with self.assertRaises(ValueError):
            report.outcome([x[:1]],refs)
