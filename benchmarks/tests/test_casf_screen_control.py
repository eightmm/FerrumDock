import sys
import unittest
from pathlib import Path


class ScreenControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
        try:
            import casf_screen_control
            cls.control = casf_screen_control
        finally:
            sys.path.pop(0)

    def test_best_per_ligand_before_evaluation(self):
        lines = ['1abc_ligand_42 -2','2abc_ligand_9 -3','1abc_ligand_1 -5','2abc_ligand_8 -1']
        codes = {'1abc','2abc'}
        best = self.control.best_scores(lines,codes,2)
        self.assertEqual(best,{'1abc':-5,'2abc':-3})
        self.assertEqual(self.control.metrics(best,{'1abc'})['roc_auc'],1)
        for bad in [lines[:-1],lines+[lines[0]],lines[:-1]+['2abc_ligand_09 1'],
                    lines[:-1]+['2abc_ligand_8 NaN'],lines[:-1]+['3abc_ligand_8 1']]:
            with self.assertRaises(ValueError):
                self.control.best_scores(bad,codes,2)
