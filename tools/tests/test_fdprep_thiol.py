import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_model as model


class ThiolScope(unittest.TestCase):
    def test_only_verified_unrelated_disulfide_is_compatible(self):
        rows = ['SSBOND   1 CYS A   34    CYS A   55',
                'ATOM    486  SG  CYS A  34      20.907   7.824  31.726  1.00 -0.11           S  ',
                'ATOM    704  SG  CYS A  55      20.758   8.211  29.579  1.00 -0.11           S  ',
                'CONECT  486  485  704', 'CONECT  704  486  703']
        target = ('A',133,'','CYS')
        model.check_thiol_links(rows, target)
        model.check_thiol_links([], target)
        for bad in [rows[:-1],rows+rows[:1],rows+['LINK  '],rows+['MODRES'],
                    ['SSBOND']+rows[1:], [rows[0].replace('  34',' 133')]+rows[1:],
                    [s.replace('29.579','26.579') for s in rows],
                    [s.replace('  SG ','  CB ') for s in rows]]:
            with self.assertRaises(ValueError):
                model.check_thiol_links(bad,target)
        with self.assertRaises(ValueError):
            model.check_thiol_links(rows, ('A',34,'','CYS'))
