"""Tests for the read-only periodic element inventory (pinned chemistry environment)."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_elements as elements
import meeko_offline as pi

try:
    PINNED = all(version(k) == v for k, v in pi.PINNED.items())
except PackageNotFoundError:
    PINNED = False


def atom(serial=1, name='C', element='C', resname='LIG', chain='A', resseq=1, record='HETATM',
         charge='  ', altloc=' ', x='   0.000'):
    return (f'{record:<6}{serial:>5} {name:<4}{altloc}{resname:>3} {chain}{resseq:>4}    '
            f'{x}   0.000   0.000  1.00  0.00          {element:>2}{charge}')


def pdb(*lines):
    return ('\n'.join(lines) + '\n').encode()


@unittest.skipUnless(PINNED, 'requires pinned rdkit and meeko')
class InventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pi.load_backend()

    def rows(self, data):
        return {row['symbol']: row for row in elements.inventory(data)['table']}

    def test_full_table_and_report(self):
        data = pdb(atom())
        report = elements.inventory(data)
        self.assertEqual([row['Z'] for row in report['table']], list(range(1, 119)))
        self.assertEqual(report['source_sha256'], hashlib.sha256(data).hexdigest())
        self.assertEqual(report['source']['rdkit_version'], pi.PINNED['rdkit'])
        self.assertIn('not qualified', report['warning'])
        self.assertEqual(report['present'], ['C'])
        self.assertEqual(report['units']['vdw_radius'], 'angstrom')
        json.dumps(report, allow_nan=False)

    def test_na_element_is_independent_of_atom_name(self):
        data = pdb(atom(1, ' NA', 'N', 'HEM'), atom(2, 'NA', 'NA', ' NA', resseq=2, charge='1+'))
        rows = self.rows(data)
        self.assertEqual((rows['N']['atom_count'], rows['Na']['atom_count']), (1, 1))
        self.assertEqual((rows['N']['Z'], rows['Na']['Z']), (7, 11))
        sodium = elements.inventory(data)['atoms'][1]
        self.assertEqual(sodium['charge_field'], '1+')
        self.assertEqual(sodium['raw'], data.decode().splitlines()[1])

    def test_unusual_elements_and_distinct_residues(self):
        symbols = ('FE', 'Ni', 'MO', 'SE', 'B', 'XE')
        lines = [atom(i, f'X{i}', symbol) for i, symbol in enumerate(symbols, 1)]
        lines += [atom(7, 'X7', 'FE'), atom(8, 'X8', 'FE', resseq=2), atom(9, 'X9', 'FE', chain='B')]
        report = elements.inventory(pdb(*lines))
        self.assertEqual(report['present'], ['B', 'Fe', 'Ni', 'Se', 'Mo', 'Xe'])
        rows = {row['symbol']: row for row in report['table']}
        self.assertEqual([rows[s]['Z'] for s in report['present']], [5, 26, 28, 34, 42, 54])
        self.assertEqual((rows['Fe']['atom_count'], rows['Fe']['residue_count']), (4, 3))
        self.assertEqual(report['residue_count'], 3)
        self.assertEqual(rows['U']['atom_count'], 0)

    def test_invalid_backend_values_are_none(self):
        class Table:
            def bad(self, z):
                raise RuntimeError

            def zero(self, z):
                return 0.0

            def nan(self, z):
                return float('nan')

        for getter in ('bad', 'zero', 'nan'):
            self.assertIsNone(elements._value(Table(), getter, 1))

    def test_crlf_and_unrelated_records(self):
        data = ('REMARK test\r\n' + atom() + '\r\nTER\r\nEND\r\n').encode()
        self.assertEqual(elements.inventory(data)['atom_count'], 1)

    def test_rejects_malformed_and_ambiguous(self):
        good = atom()
        cases = {
            'empty': b'',
            'non-ascii': good.encode() + b'\nREMARK \xff\n',
            'control': pdb('REMARK\ta', good),
            'short': pdb(good[:70]),
            'long': pdb(good + 'xx'),
            'shifted': pdb(good.replace('LIG ', 'LIG  ', 1)),
            'record name': pdb('ATOM1 ' + good[6:]),
            'indented record': pdb(' ' + good),
            'model': pdb('MODEL        1', good, 'ENDMDL'),
            'after end': pdb(good, 'END', atom(2)),
            'serial': pdb(good[:6] + '  abc' + good[11:]),
            'zero serial': pdb(atom(0)),
            'duplicate serial': pdb(atom(1), atom(1, 'C2')),
            'altloc': pdb(atom(altloc='A')),
            'coordinate': pdb(atom(x='     nan')),
            'blank element': pdb(atom(element='')),
            'unknown element': pdb(atom(element='XX')),
            'dummy element': pdb(atom(element='*')),
            'deuterium': pdb(atom(element='D')),
            'tritium': pdb(atom(element='T')),
            'isotope number': pdb(atom(element='13')),
            'charge': pdb(atom(charge='++')),
            'residue names': pdb(atom(1), atom(2, 'C2', resname='ALA')),
            'atom names': pdb(atom(1), atom(2)),
        }
        for label, data in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                elements.inventory(data)


if __name__ == '__main__':
    unittest.main()
