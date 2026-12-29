import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from ensemble64 import adaptive_arm, assign, tasks, summarize


class EnsembleTests(unittest.TestCase):
    def test_adaptive_uses_only_active_torsions(self):
        self.assertEqual([adaptive_arm(n) for n in (0,4,5,7,8,40)],
                         ['diverse2','diverse2','diverse4','diverse4','diverse8','diverse8'])
        for invalid in (-1,True,3.2,None):
            with self.assertRaises(ValueError):
                adaptive_arm(invalid)

    def test_nested_energy_window_and_ties(self):
        xyz = [0,1,2,9,-9,100]
        arms = assign([-5,-4,-3,4,5,5.01],lambda i,j:abs(xyz[i]-xyz[j]))
        self.assertEqual(arms['single'],[0]*8)
        self.assertEqual(arms['energy4'],[0,1,2,3]*2)
        self.assertEqual(arms['diverse2'],[0,3]*4)
        self.assertEqual(arms['diverse4'],[0,3,4,2]*2)
        self.assertEqual(arms['diverse8'],[0,3,4,2,1,0,3,4])
        self.assertTrue(all(5 not in order for order in arms.values()))

    def test_invalid_energy_or_distance(self):
        for energy in ([],[2,1],[1,float('inf')],[float('nan')]):
            with self.assertRaises(ValueError):
                assign(energy,lambda i,j:1)
        for d in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                assign([0,1],lambda i,j:d)

    def test_replay_rejects_incomplete_or_duplicated_denominators(self):
        for ids in (['t'],['t','t']):
            with self.assertRaises(ValueError):
                summarize({},'dev',ids,[42],2,'hash')

    def test_pareto_uses_nearest_distance_floor_then_energy(self):
        import importlib.util
        if not importlib.util.find_spec('rdkit') or not importlib.util.find_spec('numpy'):
            self.skipTest('Panel v2 chemistry environment required')
        from start_diversity import pareto8
        from pool_depth import pilot
        x = [0,8.4,9,10,20]
        # At 90% of maximum, take the cheaper point. Recompute nearest distances.
        self.assertEqual(pareto8([0,1,2,10,11],lambda i,j:abs(x[i]-x[j])),[0,2,3,1])
        self.assertEqual(pareto8([0,1,1],lambda i,j:[0,9,10][i] if j==0 else 1),[0,2,1])
        for bad in (0.49,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                pareto8([0,1],lambda i,j:bad)
        with self.assertRaises(ValueError):
            pareto8([1,0],lambda i,j:1)
        rows = {f'{n}{i}':dict(selected=[dict(receipt=dict(torsions=n))])
                for n in (0,3,6,9) for i in ('b','a','c')}
        self.assertEqual(pilot(rows),[f'{n}{i}' for n in (0,3,6,9) for i in ('a','b')])

    def test_hybrid_comparison_requires_both_arms_and_keeps_effort_drift(self):
        from ensemble64 import EFFORT
        rows = {('t',42,arm): dict(distinct=8, candidates=160, top1=i, top3=1, top9=1, pool=1,
                                  **dict.fromkeys(EFFORT,100+i))
                for i,arm in enumerate(('diverse8','hybrid8'))}
        def report():
            return summarize(rows,'dev',['t'],[42],1,'hash',comparison='hybrid8')
        control, hybrid = report()
        self.assertEqual((control['top1'],hybrid['top1_gains'],hybrid['different_effort']),(0,1,1))
        del rows['t',42,'diverse8']
        with self.assertRaisesRegex(ValueError,'incomplete trials'):
            report()

    def test_task_reuse_does_not_drop_or_merge_stream_seeds(self):
        for n in (1,3,8):
            arms = assign(list(range(n)),lambda i,j:abs(i-j))
            plan = dict(seeds=[42,43],prepared={'t':dict(arms=arms,selected=[dict(path=str(i)) for i in range(n)],
                                                         receptor='r',box='b')})
            items = list(tasks(plan))
            by_id = {x['task_id']:x for x in items}
            self.assertEqual(len(items),len(by_id))
            expected = set()
            for s in plan['seeds']:
                for order in arms.values():
                    self.assertEqual(len(order),8)
                    for j,c in enumerate(order):
                        key = f't_s{s}_r{j}_c{c}'
                        expected.add(key)
                        self.assertEqual((by_id[key]['seed'],by_id[key]['ligand']),(s+1000*j,str(c)))
            self.assertEqual(set(by_id),expected)
            if n==1:
                self.assertEqual(len(items),16)
