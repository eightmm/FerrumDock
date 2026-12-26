import hashlib
import json
import tempfile
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdprep_obstacles import check_header, partition, windows, verify_models


def atom(serial, label, name, element, x, record='HETATM', site=2):
    return (f'{record:6}{serial:5} {label:>4} {name:>3} A{site:4}    '
            f'{x:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00          {element:>2}  \n').encode()


class Obstacles(unittest.TestCase):
    protein = atom(1, 'CA', 'ALA', 'C', 0, 'ATOM', 1)
    mos = atom(2, 'MO', 'MOS', 'Mo', 10) + atom(3, 'O1', 'MOS', 'O', 11.8)
    ligand = 'ATOM      7' + ' ' * 66 + 'NA\nATOM      9' + ' ' * 66 + 'HD\n'
    radii = dict(N=1.6, Mo=2.1, O=1.55)

    def test_preserves_source_identity_and_covers_all_heavy_pairs(self):
        src = self.protein + self.mos + b'CONECT    2    3\n'
        typed, sites, atoms = partition(src, ['MOS'])
        self.assertEqual(typed, self.protein)
        self.assertEqual(sites[0]['serials'], [2, 3])
        self.assertEqual([(a['serial'], a['element']) for a in atoms], [(2, 'Mo'), (3, 'O')])
        encoded, lig = windows(atoms, self.ligand, self.radii)
        self.assertEqual(lig, {7: 'N'})
        result = json.loads(encoded)['restraints']
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0]['lower_angstrom'], 0.75 * (1.6 + 2.1))
        self.assertEqual(result[1]['point'], [11.8, 0, 0])
        self.assertEqual(result[1]['ligand_serial'], 7)

    def test_refuses_ambiguous_linked_and_close_sites(self):
        for data, names in [(self.mos, ['ALA']), (self.mos, ['X']), (self.mos, ['MOS', 'MOS']),
                            (self.mos + b'CONECT    2    1\n', ['MOS']),
                            (self.mos + b'LINK  ' + b' ' * 15 + b'A   2 ' + b' ' * 35 + b'\n', ['MOS']),
                            (atom(2, 'MO', 'MOS', 'Mo', 3.5), ['MOS']),
                            (atom(2, 'U', 'UNK', 'U', 10), ['UNK']),
                            (atom(2, 'O', 'HOH', 'O', 10), ['HOH'])]:
            with self.subTest(names=names, data=data), self.assertRaises(ValueError):
                partition(self.protein + data, names)

    def test_export_checks_every_model_and_ligand_site(self):
        _, _, atoms = partition(self.protein + self.mos, ['MOS'])
        encoded, ligand = windows(atoms, self.ligand, self.radii)
        def model(x, number=1):
            row = atom(7, 'N', 'UNL', 'N', x).decode()[:77] + 'NA'
            return f'MODEL {number}\n{row}\nENDMDL\n'
        self.assertAlmostEqual(verify_models(model(7), encoded, ligand, 1)[0], 0.225)
        for bad in [model(7) + model(11.8, 2), model(7) + model(7, 3), model(7).replace('NA', 'OA'),
                    model(7).replace('ENDMDL', ''), model(7).replace('    7 ', '   10 ')]:
            with self.assertRaises(ValueError):
                verify_models(bad, encoded, ligand, bad.count('MODEL'))

    def test_nonmetals_need_header_and_positive_occupancy(self):
        xenon = atom(2, 'XE', 'XE', 'Xe', 10)
        _, sites, atoms = partition(self.protein + xenon, ['XE'])
        with self.assertRaisesRegex(ValueError, 'geometry-header'):
            check_header(sites, atoms, None)
        for value in (b'  0.00', b'   nan', b'  1.10'):
            with self.assertRaisesRegex(ValueError, 'occupancy'):
                partition(self.protein + xenon[:54] + value + xenon[60:], ['XE'])

    def test_metal_requires_review_even_when_receptor_lost_ligand_link(self):
        _, sites, atoms = partition(self.protein + self.mos, ['MOS'])
        with self.assertRaisesRegex(ValueError, 'geometry-header'):
            check_header(sites, atoms, None)
        data = b'HEADER'.ljust(62) + b'1ABC\nHET    MOS  A   2       2\n'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'header.pdb'
            def checked(content, digest=None):
                path.write_bytes(content)
                return check_header(sites, atoms, ('1ABC', digest or hashlib.sha256(content).hexdigest(), path))
            self.assertEqual(checked(data)['entry'], '1ABC')
            for record in (self.protein, self.mos, b'MODEL        1\n'):
                with self.assertRaisesRegex(ValueError, 'coordinate-free'):
                    checked(data + record)
            with self.assertRaisesRegex(ValueError, 'oversized'):
                checked(data + b' ' * 2_000_000)
            with self.assertRaisesRegex(ValueError, 'REMARK 610'):
                checked(data + b'REMARK 610     MOS A    2\n')
            self.assertEqual(checked(data + b'REMARK 610     MOS B    2\n')['entry'], '1ABC')
            with self.assertRaisesRegex(ValueError, 'digest'):
                checked(data, '0' * 64)
            with self.assertRaisesRegex(ValueError, 'counts'):
                checked(data.replace(b'       2\n', b'       3\n'))
            link = b'LINK  '.ljust(21) + b'B   1 ' + b' ' * 24 + b'A   2     1555\n'
            for record in (link, link[:56], link[:56] + b'\r\n'):
                with self.assertRaisesRegex(ValueError, 'coordination'):
                    checked(data + record)

    def test_no_partial_restraint_sets(self):
        _, _, atoms = partition(self.protein + self.mos, ['MOS'])
        for text in ('', self.ligand.replace('NA', 'Na'), self.ligand * 2):
            with self.assertRaises(ValueError):
                windows(atoms, text, self.radii)
        with self.assertRaisesRegex(ValueError, '4096'):
            windows(atoms * 2049, self.ligand, self.radii)
