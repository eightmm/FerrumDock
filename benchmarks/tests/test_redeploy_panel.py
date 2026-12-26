import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import redeploy_panel as panel
finally:
    sys.path.pop(0)


class RedeployTests(unittest.TestCase):
    def setUp(self):
        self.data = ''.join(f'arm {arm} 0 10 2 1 1 2 0 4.2 1\nmode 0 -1 1 3 0 0 2 0 0 0\n'
                            for arm in panel.ARMS)

    @staticmethod
    def score(data):
        return panel.score(data, [1, 2], {1:(0,0,0), 2:(3,0,0)}, [(0,1),(1,0)])

    def test_symmetry_and_empty_bank(self):
        rows = self.score(self.data)
        self.assertTrue(all(r['hit1'] == 1 and r['direct1'] == 0 for r in rows))
        empty = self.data.replace('4.2 1\nmode 0 -1 1 3 0 0 2 0 0 0\n','4.2 0\n')
        self.assertTrue(all(r['hit9'] == 0 for r in self.score(empty)))

    def test_invalid_receipts(self):
        for old, new in [('random 0','random 1'),('10 2','10 3'),('1 3 0','1 nan 0'),
                         ('1 3 0','2 3 0'),('random','protected')]:
            with self.assertRaises(ValueError):
                self.score(self.data.replace(old,new))
        with self.assertRaises(ValueError):
            self.score(self.data.rsplit('1 3 0',1)[0]+'1 4 0 0 2 0 0 0\n')
