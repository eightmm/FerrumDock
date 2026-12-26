from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_source_delta as audit


def atom(i, name, x, qt=False):
    return (f'ATOM  {i:5d} {name:>4s} GLU A  10    {x:8.3f}   2.000   3.000'.ljust(77 if qt else 76)
            + ('OA' if qt else ' O') + '\n')


class SourceAudit(unittest.TestCase):
    def test_original_vs_intermediate_and_reciprocal_conect(self):
        raw = (atom(8, 'OE1', 1) + atom(5, 'OE2', 2) + atom(7, 'O', 3)
               + 'CONECT    8    5    7\nCONECT    5    8\n').encode()
        out = atom(9, 'OE2', 5, True) + atom(3, 'OE1', 1, True) + atom(6, 'OXT', 4, True)
        delta = audit.compare(raw, out, {})
        self.assertEqual(delta['common_element_xyz'], 1)
        self.assertEqual(delta['named_xyz_changes'][0]['source'], 5)
        self.assertEqual(delta['unmatched_source'], [7])
        self.assertEqual(delta['unmatched_export'], [6])
        self.assertEqual(delta['conect_absent_from_bonds'], [[5, 8]])
        self.assertEqual(delta['conect_unmapped'], [[7, 8]])
        self.assertFalse(audit.compare(raw, out, {(3, 9)})['conect_absent_from_bonds'])

    def test_equivalent_atom_name_swap_is_not_coordinate_loss(self):
        raw = (atom(1, 'OE1', 1) + atom(2, 'OE2', 2)).encode()
        out = atom(9, 'OE1', 2, True) + atom(3, 'OE2', 1, True)
        delta = audit.compare(raw, out, {})
        self.assertEqual(delta['common_element_xyz'], 2)
        self.assertEqual(len(delta['named_xyz_changes']), 2)
        with self.assertRaisesRegex(ValueError, 'invalid heavy atom'):
            audit.compare(raw + raw, out, {})
