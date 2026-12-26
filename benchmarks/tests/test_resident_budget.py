import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import resident_budget_report as report
    import resident_budget_sweep as sweep
finally:
    sys.path.pop(0)


class ResidentBudgetTests(unittest.TestCase):
    def test_complexity_uses_branches_not_torsdof(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / 'ligand.fdmol'
            src.write_text('pdbqt ligand.pdbqt\n')
            for n, cap in [(0, 32), (3, 32), (4, 48), (7, 48), (8, 64), (12, 64), (13, 96)]:
                src.with_suffix('.pdbqt').write_text('BRANCH 1 2\nENDBRANCH 1 2\n' * n + 'TORSDOF 19\n')
                self.assertEqual(sweep.complexity_cap(src), cap)
            src.write_text('pdbqt ../ligand.pdbqt\n')
            with self.assertRaises(ValueError):
                sweep.complexity_cap(src)

    @staticmethod
    def rows():
        return [dict(chains='1024', steps='15', local=cap, target=target, seed='42', repeat='0',
                     batch_wall=wall, run=cap, status='completed', method='rdkit_chiral_substruct',
                     ptx='one', total_evaluations='100', top1_sym_rmsd='2', top9_sym_rmsd='1',
                     top1_direct_rmsd='3', top9_direct_rmsd='2')
                for cap, wall in [('128', '3'), ('48', '2')] for target in ('a', 'b')]

    def test_frontier_counts_wall_once_includes_failures(self):
        rows = self.rows()
        control, small = report.summarize(rows, True, 100)
        self.assertFalse(control['frontier'])
        self.assertTrue(small['frontier'])
        self.assertEqual((control['wall_s'], control['top1'], control['top1_direct']), (3, 2, 0))
        rows[-1].update(status='failed', total_evaluations='')
        control, small = report.summarize(rows, True, 100)
        self.assertTrue(control['frontier'])
        self.assertEqual((small['top1_delta_pp'], small['completed_per_s']), (-50, 0.5))
        self.assertIsNone(small['total_evaluations'])

    def test_reject_unpaired_or_mixed_receipts(self):
        rows = self.rows()
        for bad in [rows[:-1], rows + rows[:1], rows[:-1]+[dict(rows[-1], ptx='two')],
                    rows[:-1]+[dict(rows[-1], batch_wall='4')], rows[:-1]+[dict(rows[-1], method='fallback')]]:
            with self.assertRaises(ValueError):
                report.summarize(bad, True, 100)

    def test_timing_only_has_no_rmsd_claim(self):
        for row in report.summarize(self.rows(), False):
            self.assertNotIn('top1', row)
            self.assertNotIn('frontier', row)
