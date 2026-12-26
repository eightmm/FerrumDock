from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from cpu_cache_pairs import paired
from recovery_wave import by_task


class WaveControls(unittest.TestCase):
    def test_two_sided_bootstrap(self):
        trials = [{'A': {'wall': 100}, 'B': {'wall': value}} for value in (90, 110)]
        lo, hi = paired(trials, 'wall')['ci95']
        self.assertAlmostEqual(lo, -10)
        self.assertAlmostEqual(hi, 10)

    def test_readback_matches_ids_not_completion_order(self):
        ids = ['a', 'b']
        a = b'a\t1\t3\t10\tx\ty\tz\t{}\n'
        b = b'b\t2\t3\t11\tx\ty\tz\t{}\n'
        self.assertEqual(by_task(a+b, ids), by_task(b+a, ids))
        self.assertNotEqual(by_task(a+b, ids), by_task(a+b.replace(b'11', b'12'), ids))
        for invalid in [a+a, a, a+b.replace(b'b', b'c'), a+b.replace(b'\tx', b'')]:
            with self.assertRaises(ValueError):
                by_task(invalid, ids)
