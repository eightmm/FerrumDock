from pathlib import Path
import sys
import unittest

try:
    import numpy as np
    import scipy
    from rdkit import Chem
except ImportError:
    np = None


@unittest.skipIf(np is None,'requires chemistry environment')
class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
        try:
            import eval38
            import dock38
            cls.ev,cls.dock = eval38,dock38
        finally:
            sys.path.pop(0)

    def test_state_preservation_in_reference_and_self(self):
        query = Chem.MolFromSmiles('Cc1nc[nH]c1C')
        target = Chem.RenumberAtoms(query,list(reversed(range(7))))
        matches,_ = self.ev.mappings(query,target)
        self.assertEqual(matches.tolist(),[list(reversed(range(7)))])
        self.assertEqual(self.ev.mappings(query,query)[0].tolist(),[list(range(7))])

    def test_ring_budget_and_shared_ids(self):
        for alt,count in ((1,8),(2,9),(3,8)):
            tasks = self.dock.unique(alt)
            self.assertEqual(sum(map(len,tasks)),count)
            for arm in self.dock.schedules(alt).values():
                self.assertEqual(len(arm),4)
                self.assertTrue(all(c in tasks[j] for j,c in enumerate(arm)))
        with self.assertRaises(ValueError):
            self.dock.schedules(0)

    def test_protect_three_never_replaces_members(self):
        direct = np.full((5,5),5.)
        np.fill_diagonal(direct,0.)
        sym = direct.copy()
        sym[0,1] = sym[1,0] = sym[0,3] = sym[3,0] = 0.
        chosen = self.ev.selection(np.zeros(5),direct,sym)
        self.assertEqual(chosen['direct'],[0,1,2,3,4])
        self.assertEqual(chosen['sym'],[0,2,4])
        self.assertEqual(chosen['protect3'],[0,1,2,4])
