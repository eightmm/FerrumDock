import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'posebusters_v2'))
from stereo_audit import compare


@unittest.skipUnless(importlib.util.find_spec('rdkit'), 'optional RDKit')
class StereoAudit(unittest.TestCase):
    def test_labels_and_unmodified_inputs(self):
        from rdkit import Chem
        for left, right, expected in [ ('C/C=C/C', 'C/C=C\\C', 'opposite'),
                                       ('C/C=C/C', 'CC=CC', 'unspecified'),
                                       ('F[C@@H](Cl)Br', 'F[C@H](Cl)Br', 'opposite'),
                                       ('CCO', 'OCC', 'no_label_difference') ]:
            a = Chem.AddHs(Chem.MolFromSmiles(left))
            b = Chem.MolFromSmiles(right)
            before = a.ToBinary(), b.ToBinary()
            self.assertEqual(compare(a, b)[0], expected)
            self.assertEqual(before, (a.ToBinary(), b.ToBinary()))

    def test_reject_mismatch_and_truncated_mapping(self):
        from rdkit import Chem
        for left, right in [('CC', 'CC'), ('CC', 'C=C'), ('[13CH3]O', 'CO'), ('[NH4+]', 'N')]:
            with self.assertRaises(ValueError):
                compare(Chem.MolFromSmiles(left), Chem.MolFromSmiles(right), limit=1)
