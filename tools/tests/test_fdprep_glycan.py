"""Synthetic graph guards and backend checks for tools/fdprep_glycan.py."""
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_glycan as glycan

_HAS_CHEM = all(importlib.util.find_spec(m) is not None for m in ('gemmi', 'rdkit', 'meeko'))


def _stub_ccd():
    """Minimal synthetic CCD sugar graphs for offline stdlib tests."""
    nag_heavy = {'C1': 'C', 'C2': 'C', 'N2': 'N', 'O3': 'O', 'O4': 'O', 'O6': 'O'}
    nag_bonds = {
        glycan.edge('C1', 'C2'): 'single',
        glycan.edge('C2', 'N2'): 'single',
        glycan.edge('C2', 'O3'): 'single',
        glycan.edge('C2', 'O4'): 'single',
        glycan.edge('C1', 'O6'): 'single',
    }
    nag_h = {'H1': 'C1', 'HN2': 'N2', 'HO3': 'O3', 'HO4': 'O4', 'HO6': 'O6'}

    bma_heavy = {'C1': 'C', 'C2': 'C', 'O2': 'O', 'O4': 'O'}
    bma_bonds = {
        glycan.edge('C1', 'C2'): 'single',
        glycan.edge('C2', 'O2'): 'single',
        glycan.edge('C2', 'O4'): 'single',
    }
    bma_h = {'H1': 'C1', 'HO2': 'O2', 'HO4': 'O4'}

    fuc_heavy = {'C1': 'C', 'C2': 'C', 'O2': 'O'}
    fuc_bonds = {
        glycan.edge('C1', 'C2'): 'single',
        glycan.edge('C2', 'O2'): 'single',
    }
    fuc_h = {'H1': 'C1', 'HO2': 'O2'}

    return {
        'NAG': dict(name='NAG', sha256='a' * 64, heavy=nag_heavy, bonds=nag_bonds,
                    h_parent=nag_h, hydroxyls={'O3': 'HO3', 'O4': 'HO4', 'O6': 'HO6'}),
        'BMA': dict(name='BMA', sha256='b' * 64, heavy=bma_heavy, bonds=bma_bonds,
                    h_parent=bma_h, hydroxyls={'O2': 'HO2', 'O4': 'HO4'}),
        'FUC': dict(name='FUC', sha256='c' * 64, heavy=fuc_heavy, bonds=fuc_bonds,
                    h_parent=fuc_h, hydroxyls={'O2': 'HO2'}),
    }


def _stub_build_template(tree_spec, ccd_map):
    nodes = glycan._flatten_tree(tree_spec)
    exp_heavy = dict(glycan.ASN_ELEMENTS)
    exp_bonds = dict(glycan.ASN_BONDS)
    exp_polar_h = ['N', 'ND2']
    for prefix, resname, parent_atom, linked_oxygens in nodes:
        sugar = ccd_map[resname]
        for name, elem in sugar['heavy'].items():
            exp_heavy[f'{prefix}{name}'] = elem
        for (a, b), order in sugar['bonds'].items():
            exp_bonds[glycan.edge(f'{prefix}{a}', f'{prefix}{b}')] = order
        exp_bonds[glycan.edge(parent_atom, f'{prefix}C1')] = 'single'
        linked_h = {sugar['hydroxyls'][o] for o in linked_oxygens}
        for h_name, p_name in sugar['h_parent'].items():
            if h_name not in linked_h and sugar['heavy'][p_name] in ('N', 'O'):
                exp_polar_h.append(f'{prefix}{p_name}')
    return f'TPL:{tree_spec}', exp_heavy, exp_bonds, sorted(exp_polar_h)


def _atom_line(rec, serial, name, resname, chain, resseq, icode, x, y, z, elem, occ=1.0, charge='  '):
    aname = f' {name:<3}' if len(name) <= 3 else name
    return (f'{rec:<6}{serial:5} {aname} {resname:>3} {chain}{resseq:4}{icode}   '
            f'{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f} 10.00          {elem:>2}{charge}\n')


def _build_synthetic_pdb(ccd, *, include_branch=False, include_h=False,
                         asn_both_hd2=False, linked_ho4=False, link_dist=1.44,
                         asn_icode=' ', extra_record=''):
    lines = []
    if extra_record:
        lines.append(extra_record)
    serial = 1
    ids = {}

    def add_atom(rec, site_tag, name, resname, chain, resseq, icode, x, y, z, elem):
        nonlocal serial
        s = serial
        serial += 1
        ids[(site_tag, name)] = s
        lines.append(_atom_line(rec, s, name, resname, chain, resseq, icode, x, y, z, elem))
        return s

    # ASN residue
    asn_order = ['N', 'CA', 'C', 'O', 'CB', 'CG', 'OD1', 'ND2']
    for i, name in enumerate(asn_order):
        add_atom('ATOM  ', 'asn', name, 'ASN', 'A', 72, asn_icode, i * 1.4, 0.0, 0.0, glycan.ASN_ELEMENTS[name])
    if include_h:
        add_atom('ATOM  ', 'asn', 'H', 'ASN', 'A', 72, asn_icode, 0.0, 1.0, 0.0, 'H')
        add_atom('ATOM  ', 'asn', 'HD21', 'ASN', 'A', 72, asn_icode, 7 * 1.4, 1.0, 0.0, 'H')
        if asn_both_hd2:
            add_atom('ATOM  ', 'asn', 'HD22', 'ASN', 'A', 72, asn_icode, 7 * 1.4, -1.0, 0.0, 'H')

    # Root NAG
    x0 = 7 * 1.4 + link_dist
    nag1_coords = {'C1': (x0, 0.0, 0.0), 'C2': (x0 + 1.5, 0.0, 0.0), 'N2': (x0 + 1.5, 1.4, 0.0),
                   'O3': (x0 + 1.5, -1.4, 0.0), 'O4': (x0 + 3.0, 0.0, 0.0), 'O6': (x0, 0.0, 1.4)}
    for name, (x, y, z) in nag1_coords.items():
        add_atom('HETATM', 'nag1', name, 'NAG', 'B', 1, ' ', x, y, z, ccd['NAG']['heavy'][name])
    if include_h:
        add_atom('HETATM', 'nag1', 'HN2', 'NAG', 'B', 1, ' ', x0 + 1.5, 2.4, 0.0, 'H')
        add_atom('HETATM', 'nag1', 'HO3', 'NAG', 'B', 1, ' ', x0 + 1.5, -2.4, 0.0, 'H')
        if not include_branch or linked_ho4:
            add_atom('HETATM', 'nag1', 'HO4', 'NAG', 'B', 1, ' ', x0 + 4.0, 0.0, 0.0, 'H')

    conects = [
        (ids[('asn', 'ND2')], ids[('nag1', 'C1')]),
        *[(ids[('nag1', a)], ids[('nag1', b)]) for a, b in ccd['NAG']['bonds']],
    ]
    if include_h:
        conects.append((ids[('nag1', 'N2')], ids[('nag1', 'HN2')]))
        conects.append((ids[('nag1', 'O3')], ids[('nag1', 'HO3')]))
        if not include_branch or linked_ho4:
            conects.append((ids[('nag1', 'O4')], ids[('nag1', 'HO4')]))

    if include_branch:
        # NAG2 on O4 of NAG1
        x1 = x0 + 3.0 + 1.43
        nag2_coords = {'C1': (x1, 0.0, 0.0), 'C2': (x1 + 1.5, 0.0, 0.0), 'N2': (x1 + 1.5, 1.4, 0.0),
                       'O3': (x1 + 1.5, -1.4, 0.0), 'O4': (x1 + 3.0, 0.0, 0.0), 'O6': (x1, 0.0, 1.4)}
        for name, (x, y, z) in nag2_coords.items():
            add_atom('HETATM', 'nag2', name, 'NAG', 'B', 2, ' ', x, y, z, ccd['NAG']['heavy'][name])
        conects.append((ids[('nag1', 'O4')], ids[('nag2', 'C1')]))
        conects.extend((ids[('nag2', a)], ids[('nag2', b)]) for a, b in ccd['NAG']['bonds'])

        # BMA on O4 of NAG2
        x2 = x1 + 3.0 + 1.43
        bma_coords = {'C1': (x2, 0.0, 0.0), 'C2': (x2 + 1.5, 0.0, 0.0),
                      'O2': (x2 + 1.5, 1.4, 0.0), 'O4': (x2 + 3.0, 0.0, 0.0)}
        for name, (x, y, z) in bma_coords.items():
            add_atom('HETATM', 'bma', name, 'BMA', 'B', 3, ' ', x, y, z, ccd['BMA']['heavy'][name])
        conects.append((ids[('nag2', 'O4')], ids[('bma', 'C1')]))
        conects.extend((ids[('bma', a)], ids[('bma', b)]) for a, b in ccd['BMA']['bonds'])

        # FUC on O6 of NAG1
        z1 = 1.4 + 1.43
        fuc_coords = {'C1': (x0, 0.0, z1), 'C2': (x0, 1.5, z1), 'O2': (x0, 1.5, z1 + 1.4)}
        for name, (x, y, z) in fuc_coords.items():
            add_atom('HETATM', 'fuc', name, 'FUC', 'B', 4, ' ', x, y, z, ccd['FUC']['heavy'][name])
        conects.append((ids[('nag1', 'O6')], ids[('fuc', 'C1')]))
        conects.extend((ids[('fuc', a)], ids[('fuc', b)]) for a, b in ccd['FUC']['bonds'])

    for a, b in conects:
        lines.append(f'CONECT{a:5}{b:5}\n')
    return ''.join(lines).encode('ascii'), ids


class FdprepGlycanUnit(unittest.TestCase):
    def setUp(self):
        self.ccd = _stub_ccd()

    def _assemble(self, data):
        with (patch.object(glycan, 'ccd_sugar', side_effect=lambda _r, n: self.ccd[n]),
              patch.object(glycan, 'build_template', side_effect=_stub_build_template)):
            return glycan.assemble(data, Path('/unused'))

    def test_optional_dispatch_skips_only_absent_sugars(self):
        raw = b'REMARK NAG\r\nATOM      1  CA  ASN A   1      10.000  11.000  12.000  1.00 20.00           C  \r\n'
        with patch.object(glycan, 'assemble', side_effect=ValueError('invalid sugar')) as strict:
            self.assertEqual(glycan.assemble_if_present(raw, None), (raw, {}, []))
            strict.assert_not_called()
            for name in (b'NAG', b'BMA', b'FUC'):
                for record in (b'ATOM  ', b'HETATM'):
                    data = raw.replace(b'ASN', name).replace(b'ATOM  ', record)
                    with self.assertRaisesRegex(ValueError, 'invalid sugar'):
                        glycan.assemble_if_present(data, None)
                    strict.assert_called_with(data, None)

    def test_single_asn_nag_and_hydrogen_preservation(self):
        data, ids = _build_synthetic_pdb(self.ccd, include_h=True, asn_icode='G')
        view, templates, decisions = self._assemble(data)

        self.assertEqual(list(templates), ['G01'])
        self.assertEqual(len(decisions), 1)
        d = decisions[0]
        json.dumps(decisions, allow_nan=False)
        self.assertEqual(d['policy'], glycan.POLICY)
        self.assertEqual(d['asn'], 'ASN A  72G')
        self.assertEqual(d['template'], 'G01')
        self.assertEqual(len(d['sugars']), 1)
        self.assertEqual(d['sugars'][0]['resname'], 'NAG')
        self.assertEqual(d['serials']['ND2'], ids[('asn', 'ND2')])
        self.assertEqual(d['serials']['1C1'], ids[('nag1', 'C1')])
        self.assertEqual(d['original_atoms']['1C1'], ['NAG B   1 ', 'C1', ids[('nag1', 'C1')]])

        # All original ATOM + HETATM lines (including all H) must be preserved verbatim in coordinates/serials.
        orig_atoms = [l for l in data.decode('ascii').splitlines() if l.startswith(('ATOM  ', 'HETATM'))]
        view_atoms = [l for l in view.decode('ascii').splitlines() if l.startswith(('ATOM  ', 'HETATM'))]
        self.assertEqual(len(orig_atoms), len(view_atoms))
        self.assertTrue(all(l.startswith('ATOM  ') and l[17:27] == 'G01 A  72G' for l in view_atoms))
        self.assertEqual({int(l[6:11]): l[27:] for l in orig_atoms},
                         {int(l[6:11]): l[27:] for l in view_atoms})

    def test_branched_tree_nag_nag_bma_fuc(self):
        data, ids = _build_synthetic_pdb(self.ccd, include_branch=True)
        view, templates, decisions = self._assemble(data)

        self.assertEqual(list(templates), ['G01'])
        self.assertEqual(len(decisions), 1)
        d = decisions[0]
        self.assertEqual([(s['resname'], s['prefix'], s['parent_atom']) for s in d['sugars']],
                         [('NAG', '1', 'ND2'), ('NAG', '2', 'O4'), ('BMA', '3', 'O4'), ('FUC', '4', 'O6')])
        self.assertEqual(d['serials']['3C1'], ids[('bma', 'C1')])
        self.assertEqual(d['serials']['4C1'], ids[('fuc', 'C1')])
        self.assertEqual(len(d['serials']), len(glycan.ASN_ELEMENTS) + 6 + 6 + 4 + 3)

        # Build matching exported graph and verify validate() passes.
        serial_map = {orig: i for i, orig in enumerate(sorted(d['serials'].values()), 10)}
        inv_ids = {name: serial_map[s] for name, s in d['serials'].items()}
        bonds = {glycan.edge(inv_ids[a], inv_ids[b]): (o, False) for a, b, o in d['expected_bonds']}
        bonds[glycan.edge(inv_ids['N'], 1)] = ('single', False)
        bonds[glycan.edge(inv_ids['C'], 2)] = ('single', False)
        metadata = {s: (0, 0) for s in inv_ids.values()}
        parents = {}
        h_serial = 1000
        for p_name in d['polar_h_parents']:
            parents[h_serial] = inv_ids[p_name]
            bonds[glycan.edge(h_serial, inv_ids[p_name])] = ('single', False)
            metadata[h_serial] = (0, 0)
            h_serial += 1

        glycan.validate(decisions, serial_map, bonds, metadata, parents)
        self.assertEqual(d['output_serials'], inv_ids)

    def test_fail_closed_assemble_rejections(self):
        # Excess amide H on ASN ND2 (no hydrogen deletion!)
        bad_hd2, _ = _build_synthetic_pdb(self.ccd, include_h=True, asn_both_hd2=True)
        with self.assertRaisesRegex(ValueError, 'excess amide hydrogen'):
            self._assemble(bad_hd2)

        # Excess hydroxyl H on linked sugar O4 (no hydrogen deletion!)
        bad_ho4, _ = _build_synthetic_pdb(self.ccd, include_branch=True, include_h=True, linked_ho4=True)
        with self.assertRaisesRegex(ValueError, 'excess hydroxyl hydrogen'):
            self._assemble(bad_ho4)

        # Stretched glycosidic bond (e.g. 2.184 A)
        bad_dist, _ = _build_synthetic_pdb(self.ccd, link_dist=2.184)
        with self.assertRaisesRegex(ValueError, 'glycosidic bond length'):
            self._assemble(bad_dist)

        # Extra linkage metadata records
        for rec in ('LINK  \n', 'MODRES\n', 'ANISOU\n', 'SSBOND\n', 'MODEL        1\n'):
            bad_meta, _ = _build_synthetic_pdb(self.ccd, extra_record=rec)
            with self.subTest(rec=rec), self.assertRaises(ValueError):
                self._assemble(bad_meta)

        # Missing C1-ND2 CONECT (free sugar)
        base, ids = _build_synthetic_pdb(self.ccd)
        free_nag = base.replace(f'CONECT{ids[("asn", "ND2")]:5}{ids[("nag1", "C1")]:5}\n'.encode(), b'')
        with self.assertRaisesRegex(ValueError, 'C1 glycosidic CONECT'):
            self._assemble(free_nag)

        # Non-NAG root sugar (BMA linked directly to ASN)
        bma_root = base.replace(b' NAG ', b' BMA ')
        with self.assertRaises(ValueError):
            self._assemble(bma_root)

        # No glycan sites at all
        no_glycan = b''.join(l for l in base.splitlines(True) if b'NAG' not in l and not l.startswith(b'CONECT'))
        with self.assertRaisesRegex(ValueError, 'no linked glycan sites'):
            self._assemble(no_glycan)

        # Altered internal sugar CONECT topology
        bad_topo = base + f'CONECT{ids[("nag1", "O3")]:5}{ids[("nag1", "O6")]:5}\n'.encode()
        with self.assertRaisesRegex(ValueError, 'CONECT topology differs'):
            self._assemble(bad_topo)

        # Nonzero charge on sugar atom
        bad_charge = base.replace(b' C1  NAG', b' C1  NAG', 1)
        lines = bad_charge.decode('ascii').splitlines(True)
        for i, l in enumerate(lines):
            if l.startswith('HETATM') and l[12:16].strip() == 'C1':
                lines[i] = l[:78] + '1+\n'
                break
        with self.assertRaisesRegex(ValueError, 'charge'):
            self._assemble(''.join(lines).encode('ascii'))

        # Altloc on atom
        bad_alt = base.replace(b'  CA  ASN', b'  CA AASN')
        with self.assertRaisesRegex(ValueError, 'altloc'):
            self._assemble(bad_alt)

    def test_validate_rejects_graph_charge_link_and_hydrogen_errors(self):
        data, _ = _build_synthetic_pdb(self.ccd)
        _, _, decisions = self._assemble(data)
        d = decisions[0]
        serial_map = {orig: i for i, orig in enumerate(sorted(d['serials'].values()), 100)}
        ids = {name: serial_map[s] for name, s in d['serials'].items()}
        bonds = {glycan.edge(ids[a], ids[b]): (o, False) for a, b, o in d['expected_bonds']}
        bonds[glycan.edge(ids['N'], 1)] = ('single', False)
        bonds[glycan.edge(ids['C'], 2)] = ('single', False)
        meta = {s: (0, 0) for s in ids.values()}
        parents = {}
        for idx, p_name in enumerate(d['polar_h_parents'], 500):
            parents[idx] = ids[p_name]
            bonds[glycan.edge(idx, ids[p_name])] = ('single', False)
            meta[idx] = (0, 0)

        glycan.validate(decisions, serial_map, bonds, meta, parents)

        with self.assertRaises(ValueError):
            glycan.validate([], serial_map, bonds, meta, parents)
        # Wrong bond order on glycosidic bond
        with self.assertRaises(ValueError):
            glycan.validate(decisions, serial_map,
                            {**bonds, glycan.edge(ids['ND2'], ids['1C1']): ('double', False)}, meta, parents)
        # Rotatable flag on rigid receptor glycan bond
        with self.assertRaises(ValueError):
            glycan.validate(decisions, serial_map,
                            {**bonds, glycan.edge(ids['ND2'], ids['1C1']): ('single', True)}, meta, parents)
        # Extra external heavy link
        with self.assertRaises(ValueError):
            glycan.validate(decisions, serial_map,
                            {**bonds, glycan.edge(ids['1O4'], 999): ('single', False)}, meta, parents)
        # Nonzero formal charge
        with self.assertRaises(ValueError):
            glycan.validate(decisions, serial_map, bonds, {**meta, ids['ND2']: (1, 0)}, parents)
        # Extra polar hydrogen
        with self.assertRaises(ValueError):
            glycan.validate(decisions, serial_map,
                            {**bonds, glycan.edge(999, ids['ND2']): ('single', False)},
                            {**meta, 999: (0, 0)}, {**parents, 999: ids['ND2']})
        # Missing serial
        bad_map = dict(serial_map)
        bad_map.pop(d['serials']['1C1'])
        with self.assertRaises(ValueError):
            glycan.validate(decisions, bad_map, bonds, meta, parents)


def _mini_cif(comp_id, atoms, bonds, charge=0):
    lines = [
        f'data_{comp_id}',
        f'_chem_comp.id {comp_id}',
        f'_chem_comp.pdbx_formal_charge {charge}',
        'loop_',
        '_chem_comp_atom.atom_id',
        '_chem_comp_atom.type_symbol',
        '_chem_comp_atom.charge',
    ]
    for a, elem, q in atoms:
        lines.append(f'{a} {elem} {q}')
    lines.extend([
        'loop_',
        '_chem_comp_bond.atom_id_1',
        '_chem_comp_bond.atom_id_2',
        '_chem_comp_bond.value_order',
        '_chem_comp_bond.pdbx_aromatic_flag',
    ])
    for a, b, order, arom in bonds:
        lines.append(f'{a} {b} {order} {arom}')
    return ('\n'.join(lines) + '\n').encode('ascii')


@unittest.skipUnless(_HAS_CHEM, 'requires rdkit, meeko, gemmi')
class FdprepGlycanBackend(unittest.TestCase):
    def _write_ccd_root(self, tmp):
        root = Path(tmp)
        (root / 'ccd').mkdir()
        # Complete chemically valid pyranose CCDs for NAG, BMA, FUC
        nag_atoms = [
            ('C1', 'C', 0), ('C2', 'C', 0), ('C3', 'C', 0), ('C4', 'C', 0),
            ('C5', 'C', 0), ('C6', 'C', 0), ('C7', 'C', 0), ('C8', 'C', 0),
            ('N2', 'N', 0), ('O1', 'O', 0), ('O3', 'O', 0), ('O4', 'O', 0),
            ('O5', 'O', 0), ('O6', 'O', 0), ('O7', 'O', 0),
            ('H1', 'H', 0), ('H2', 'H', 0), ('H3', 'H', 0), ('H4', 'H', 0),
            ('H5', 'H', 0), ('H61', 'H', 0), ('H62', 'H', 0),
            ('H81', 'H', 0), ('H82', 'H', 0), ('H83', 'H', 0),
            ('HN2', 'H', 0), ('HO1', 'H', 0), ('HO3', 'H', 0), ('HO4', 'H', 0), ('HO6', 'H', 0),
        ]
        nag_bonds = [
            ('C1', 'C2', 'SING', 'N'), ('C1', 'O1', 'SING', 'N'), ('C1', 'O5', 'SING', 'N'),
            ('C2', 'C3', 'SING', 'N'), ('C2', 'N2', 'SING', 'N'), ('C3', 'C4', 'SING', 'N'),
            ('C3', 'O3', 'SING', 'N'), ('C4', 'C5', 'SING', 'N'), ('C4', 'O4', 'SING', 'N'),
            ('C5', 'C6', 'SING', 'N'), ('C5', 'O5', 'SING', 'N'), ('C6', 'O6', 'SING', 'N'),
            ('C7', 'C8', 'SING', 'N'), ('C7', 'N2', 'SING', 'N'), ('C7', 'O7', 'DOUB', 'N'),
            ('C1', 'H1', 'SING', 'N'), ('C2', 'H2', 'SING', 'N'), ('C3', 'H3', 'SING', 'N'),
            ('C4', 'H4', 'SING', 'N'), ('C5', 'H5', 'SING', 'N'), ('C6', 'H61', 'SING', 'N'),
            ('C6', 'H62', 'SING', 'N'), ('C8', 'H81', 'SING', 'N'), ('C8', 'H82', 'SING', 'N'),
            ('C8', 'H83', 'SING', 'N'), ('N2', 'HN2', 'SING', 'N'), ('O1', 'HO1', 'SING', 'N'),
            ('O3', 'HO3', 'SING', 'N'), ('O4', 'HO4', 'SING', 'N'), ('O6', 'HO6', 'SING', 'N'),
        ]
        bma_atoms = [
            ('C1', 'C', 0), ('C2', 'C', 0), ('C3', 'C', 0), ('C4', 'C', 0),
            ('C5', 'C', 0), ('C6', 'C', 0), ('O1', 'O', 0), ('O2', 'O', 0),
            ('O3', 'O', 0), ('O4', 'O', 0), ('O5', 'O', 0), ('O6', 'O', 0),
            ('H1', 'H', 0), ('H2', 'H', 0), ('H3', 'H', 0), ('H4', 'H', 0),
            ('H5', 'H', 0), ('H61', 'H', 0), ('H62', 'H', 0),
            ('HO1', 'H', 0), ('HO2', 'H', 0), ('HO3', 'H', 0), ('HO4', 'H', 0), ('HO6', 'H', 0),
        ]
        bma_bonds = [
            ('C1', 'C2', 'SING', 'N'), ('C1', 'O1', 'SING', 'N'), ('C1', 'O5', 'SING', 'N'),
            ('C2', 'C3', 'SING', 'N'), ('C2', 'O2', 'SING', 'N'), ('C3', 'C4', 'SING', 'N'),
            ('C3', 'O3', 'SING', 'N'), ('C4', 'C5', 'SING', 'N'), ('C4', 'O4', 'SING', 'N'),
            ('C5', 'C6', 'SING', 'N'), ('C5', 'O5', 'SING', 'N'), ('C6', 'O6', 'SING', 'N'),
            ('C1', 'H1', 'SING', 'N'), ('C2', 'H2', 'SING', 'N'), ('C3', 'H3', 'SING', 'N'),
            ('C4', 'H4', 'SING', 'N'), ('C5', 'H5', 'SING', 'N'), ('C6', 'H61', 'SING', 'N'),
            ('C6', 'H62', 'SING', 'N'), ('O1', 'HO1', 'SING', 'N'), ('O2', 'HO2', 'SING', 'N'),
            ('O3', 'HO3', 'SING', 'N'), ('O4', 'HO4', 'SING', 'N'), ('O6', 'HO6', 'SING', 'N'),
        ]
        fuc_atoms = [
            ('C1', 'C', 0), ('C2', 'C', 0), ('C3', 'C', 0), ('C4', 'C', 0),
            ('C5', 'C', 0), ('C6', 'C', 0), ('O1', 'O', 0), ('O2', 'O', 0),
            ('O3', 'O', 0), ('O4', 'O', 0), ('O5', 'O', 0),
            ('H1', 'H', 0), ('H2', 'H', 0), ('H3', 'H', 0), ('H4', 'H', 0),
            ('H5', 'H', 0), ('H61', 'H', 0), ('H62', 'H', 0), ('H63', 'H', 0),
            ('HO1', 'H', 0), ('HO2', 'H', 0), ('HO3', 'H', 0), ('HO4', 'H', 0),
        ]
        fuc_bonds = [
            ('C1', 'C2', 'SING', 'N'), ('C1', 'O1', 'SING', 'N'), ('C1', 'O5', 'SING', 'N'),
            ('C2', 'C3', 'SING', 'N'), ('C2', 'O2', 'SING', 'N'), ('C3', 'C4', 'SING', 'N'),
            ('C3', 'O3', 'SING', 'N'), ('C4', 'C5', 'SING', 'N'), ('C4', 'O4', 'SING', 'N'),
            ('C5', 'C6', 'SING', 'N'), ('C5', 'O5', 'SING', 'N'),
            ('C1', 'H1', 'SING', 'N'), ('C2', 'H2', 'SING', 'N'), ('C3', 'H3', 'SING', 'N'),
            ('C4', 'H4', 'SING', 'N'), ('C5', 'H5', 'SING', 'N'), ('C6', 'H61', 'SING', 'N'),
            ('C6', 'H62', 'SING', 'N'), ('C6', 'H63', 'SING', 'N'), ('O1', 'HO1', 'SING', 'N'),
            ('O2', 'HO2', 'SING', 'N'), ('O3', 'HO3', 'SING', 'N'), ('O4', 'HO4', 'SING', 'N'),
        ]
        index = {}
        for name, atoms, bonds in (('NAG', nag_atoms, nag_bonds),
                                   ('BMA', bma_atoms, bma_bonds),
                                   ('FUC', fuc_atoms, fuc_bonds)):
            raw = _mini_cif(name, atoms, bonds)
            (root / 'ccd' / f'{name}.cif').write_bytes(raw)
            index[name] = dict(name=name, sha256=hashlib.sha256(raw).hexdigest())
        (root / 'ccd.json').write_text(json.dumps(index), encoding='utf-8')
        return root

    def test_checked_ccd_and_real_meeko_residue_templates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._write_ccd_root(tmp)
            ccd_map = {n: glycan.ccd_sugar(root, n) for n in ('NAG', 'BMA', 'FUC')}

            # Single NAG, disaccharide, and 4-sugar branched tree
            for tree, expected_heavy_count, expected_polar_h_count in (
                (('NAG', ()), 22, 6),
                (('NAG', (('O4', ('NAG', ())),)), 36, 9),
                (('NAG', (('O4', ('NAG', (('O4', ('BMA', ())),))), ('O6', ('FUC', ())))), 57, 14),
            ):
                tpl, heavy, bonds, polar_h = glycan.build_template(tree, ccd_map)
                self.assertEqual(len(heavy), expected_heavy_count)
                self.assertEqual(len(polar_h), expected_polar_h_count)
                self.assertEqual(set(tpl.link_labels.values()), {'C-term', 'N-term'})
                self.assertEqual(len(tpl.atom_names), tpl.mol.GetNumAtoms())

            # Tampered CCD file must fail sha256 verification
            (root / 'ccd' / 'NAG.cif').write_bytes(b'data_NAG\n')
            with self.assertRaisesRegex(ValueError, 'sha256 mismatch'):
                glycan.ccd_sugar(root, 'NAG')
            with self.assertRaisesRegex(ValueError, 'local CCD directory required'):
                glycan.ccd_sugar(None, 'NAG')


if __name__ == '__main__':
    unittest.main()
