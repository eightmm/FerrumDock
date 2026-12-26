import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_q27 as q27


class Q27Test(unittest.TestCase):
    def test_source_before_header(self):
        with self.assertRaisesRegex(ValueError, 'source identity'):
            q27.prepare(b'HEADER', 'not-a-real-header')

    def test_forbid_missing_covalent_evidence(self):
        with self.assertRaisesRegex(ValueError, 'reciprocal'):
            q27._audit({}, {(1116, 9389)})
        with self.assertRaisesRegex(ValueError, 'explicit bond'):
            q27._audit({}, {(1116, 9389), (9389, 1116), (1122, 1116)})

    @unittest.skipUnless(os.getenv('FDPREP_Q27_ROOT'), 'requires pinned 7Q27 inputs')
    def test_checked_buffer_and_alias(self):
        root = Path(os.environ['FDPREP_Q27_ROOT'])
        source = (root/'source/inputs/7Q27_8KC/7Q27_8KC_protein.pdb').read_bytes()
        header = root/'research09/7Q27.pdb'
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/'bad.pdb'
            bad.write_bytes(header.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'header identity'):
                q27.prepare(source, bad)
        view, record = q27.prepare(source, header)
        lines = source.decode().splitlines()
        atoms = q27._records(lines)
        out = q27._records(view.decode().splitlines())
        expected = {i for i,l in atoms.items() if l[17:20] == 'BO3'} | {1122}
        self.assertEqual(len(expected), 33)
        self.assertEqual(out, {i:l for i,l in atoms.items() if i not in expected})
        self.assertLess(record['separation_A'], .06)
        self.assertEqual(record['excluded_boric_acid'][1]['nearest_pair'], [9548, 2881])
        edges = {(int(l[6:11]), int(k)) for l in lines if l.startswith('CONECT') for k in l[11:].split()}
        with self.assertRaisesRegex(ValueError, 'external'):
            q27._audit(atoms, edges | {(9545, 2881)})
        moved = atoms.copy()
        moved[1122] = atoms[1122][:30] + '   0.000' + atoms[1122][38:]
        with self.assertRaisesRegex(ValueError, 'positions'):
            q27._audit(moved, edges)
        with self.assertRaisesRegex(ValueError, 'metal contact'):
            q27._audit({**atoms, 2881: atoms[2881][:76] + 'Zn2+'}, edges)
