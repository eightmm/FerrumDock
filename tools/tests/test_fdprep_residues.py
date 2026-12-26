import json
import sys
import tempfile
import unittest
from pathlib import Path
from importlib.util import find_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdprep_cli import arguments, run
from fdprep_residues import inventory, reconcile
from fdprep_gly_start import repair


def atom(serial, name, n, xyz, chain='A', occ=1.0):
    return (f'ATOM  {serial:5} {name:>4} GLY {chain}{n:4}    '
            + ''.join(f'{v:8.3f}' for v in xyz) + f'{occ:6.2f}  0.00          {name[0]:>2}  \n').encode()


def fragment():
    lines = []
    for chain, z in [('A', 0), ('B', 15)]:
        for n in range(1, 6):
            x = 4.35*(n-1)
            for name, xyz in [('N', (x-1.5, 0, z) if n != 1 else (x-.527, 0, z+1.36)),
                              ('CA', (x, 0, z)), ('C', (x+1.52, 0, z)), ('O', (x+2.14, 1.065, z))]:
                if (chain, n, name) != ('A', 1, 'N'):
                    lines.append(atom(len(lines)+1, name, n, xyz, chain))
    return b''.join(lines)


class ResidueInventory(unittest.TestCase):
    def test_missing_zero_and_gaps_are_distinct(self):
        raw = atom(1, 'CA', 1, (1, 0, 0), occ=0.) + atom(2, 'N', 4, (8, 0, 0))
        info = inventory(raw)
        self.assertEqual(info['incomplete'][0]['backbone'], ['C', 'N', 'O'])
        self.assertEqual(info['zero_occupancy'][0]['atoms'], ['CA'])
        self.assertTrue(info['peptide_warnings'][0]['numbering_jump'])
        self.assertIsNone(info['peptide_warnings'][0]['peptide_CN_A'])
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            reconcile(raw, raw)
        with self.assertRaisesRegex(ValueError, 'identity'):
            reconcile(raw, raw.replace(b'GLY A   4', b'GLY B   4'))

    def test_extra_standard_heavy_atom_in_either_view(self):
        base = b''.join(atom(i, name, 1, (i, 0, 0))
                        for i, name in enumerate(('N', 'CA', 'C', 'O', 'OXT', 'H'), 1))
        self.assertFalse(reconcile(base, base)['source']['unexpected_heavy'])
        modified = base + atom(7, 'CB', 1, (0, 1, 0))
        self.assertEqual(inventory(modified)['unexpected_heavy'][0]['atoms'], ['CB'])
        for pair in ((base, modified), (modified, base)):
            with self.assertRaisesRegex(ValueError, 'unexpected standard'):
                reconcile(*pair)

    def test_only_validated_snn_can_account_for_a_shared_nitrogen(self):
        raw = fragment()
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            reconcile(raw, raw)
        site = dict(gly='GLY A   1 ', imide_link=dict(from_atom='N1', to_atom='CA'), serials={'N1': 55})
        checked = reconcile(raw, raw, validated_snn=[site])
        self.assertEqual(checked['validated_shared_atoms'][0]['shared_N1_serial'], 55)
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            reconcile(raw, raw, validated_snn=[dict(site, gly='GLY B   1 ')])
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            reconcile(raw, raw, validated_snn=[site, site])

    def test_standalone_inventory_does_not_require_binary(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / 'a.pdb'
            src.write_bytes(fragment())
            out = run(arguments(['residues', str(src), '-o', directory + '/out']))
            info = json.loads((out / 'residues.json').read_text())
            self.assertEqual(info['standard_residues'], 10)
            self.assertEqual(len(info['incomplete']), 1)

    @unittest.skipUnless(find_spec('numpy'), 'requires NumPy')
    def test_explicit_donor_and_add_only(self):
        raw = fragment()
        result, record = repair(raw, ('A:1', 'B'))
        self.assertEqual(result.split(b'\n', 1)[1], raw)
        self.assertEqual(record['serial'], 40)
        self.assertAlmostEqual(record['fit_rms_A'], 0., places=6)
        self.assertFalse(reconcile(raw, result)['repaired']['incomplete'])
        for invalid in (raw.replace(b'GLY B   4', b'ALA B   4'), raw + b'CONECT    1    2\n',
                        raw + atom(48, 'CA', 9, record['xyz'], 'X'), result,
                        raw.replace(b'GLY A   2', b'GLY A  12')):
            with self.assertRaises(ValueError):
                repair(invalid, ('A:1', 'B'))
