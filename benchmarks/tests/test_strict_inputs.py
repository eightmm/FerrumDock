import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
from strict_inputs import topology


class StrictInputsTest(unittest.TestCase):
    def test_compare_by_source_serial_not_flattened_index(self):
        oracle = 'atom 7 0\natom 11 32\natom 3 5\npair 7 3\n'
        native = 'atom 3 5\natom 7 0\npair 3 7\n'
        self.assertEqual(topology(oracle), topology(native))
        self.assertNotEqual(topology(oracle), topology(native.replace('3 5', '3 4')))
        self.assertNotEqual(topology(oracle), topology(native.split('pair')[0]))

    def test_invalid_or_duplicate_membership_fails_closed(self):
        atoms = 'atom 7 0\natom 3 5\natom 8 32\n'
        for line in ('atom 8 0', 'atom 7 0', 'atom 1 33', 'pair 7 7', 'pair 3 1',
                     'pair 3 8', 'pair 3 7\npair 7 3', 'unknown 7 3'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                topology(atoms + line)
        with self.assertRaises(ValueError):
            topology('atom 7 32')
