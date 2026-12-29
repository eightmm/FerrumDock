import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
try:
    import numpy as np
    import vina_route_report as report
    import vina_routes as routes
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

    def test_hits_use_receptor_frame_and_explicit_permutations(self):
        x = np.array([[0.,0.,0.],[5.,0.,0.]])
        refs = np.array([x,x[::-1]])
        self.assertEqual(report.outcome([x+3,x[::-1]],refs),(0,1))
        self.assertEqual(report.outcome([x+[2.,0.,0.]],refs),(1,1))
        self.assertEqual(report.outcome([],refs),(0,0))
        self.assertEqual(report.outcome([x],None),(None,None))
        with self.assertRaises(ValueError):
            report.outcome([x[:1]],refs)
