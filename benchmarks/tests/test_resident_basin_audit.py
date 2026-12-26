import importlib.util
from pathlib import Path
import unittest


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'requires NumPy')
class BasinAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'resident_basin_audit.py'
        spec = importlib.util.spec_from_file_location('resident_basin_audit', path)
        cls.audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.audit)

    def test_nontransitive_and_strict_cutoff(self):
        states = {i: dict(objective=0, heavy_coords=[[i, 0, 0]]) for i in (2, 1, 0)}
        self.assertEqual(self.audit.leaders(states, 2), [0, 2])
        states[1]['objective'] = -1
        self.assertEqual(self.audit.leaders(states, 2), [1])

    def test_changed_best_carries_forward_not_current(self):
        first = dict(kind='observation', role='best', chain_id=0, step=0, objective=-1)
        end = dict(kind='observed_step', step=0)
        rows = [first, end, dict(first, step=1, role='current', objective=1), dict(end, step=1)]
        result = self.audit.snapshots(rows, 1, 1)
        self.assertEqual(result[1], {0: first})
        for invalid in (rows[:-1], rows[1:2] + rows, [dict(first, chain_id=1)] + rows[1:]):
            with self.assertRaises(ValueError):
                self.audit.snapshots(invalid, 1, 1)
