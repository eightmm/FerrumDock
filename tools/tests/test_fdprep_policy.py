import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdprep_policy import filter_pdb, selection_policy
from fdprep_names import normalize
from fdprep_cli import _histidine_overrides, _verify_hip, _ions, heavy_atom_map, retained_heavy_map, arguments


def atom(i, name, residue, pos, element, n=1, het=False, charge='  '):
    return (f'{"HETATM" if het else "ATOM  "}{i:5} {name:>4} {residue:>3} A{n:4}    '
            f'{pos:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00          {element:>2}{charge}\n').encode()


class Filter(unittest.TestCase):
    protein = atom(1, 'CA', 'ALA', 0, 'C')
    water = atom(2, 'O', 'HOH', 10, 'O', 2, True)
    sodium = atom(3, 'NA', 'NA', 12.5, 'Na', 3, True, '1+')

    def test_link_trimmed_at_second_residue_number(self):
        link = b'LINK  '.ljust(21) + b'A   1 '.ljust(30) + b'A   2'
        self.assertEqual(len(link), 56)
        for ending in (b'', b'\n', b'\r\n', b' \n'):
            with self.assertRaisesRegex(ValueError, 'LINK involving'):
                filter_pdb(self.protein + self.water + link + ending, 'standard')

    def test_selection_and_explicit_keep(self):
        src = self.protein + self.water
        self.assertEqual(filter_pdb(src, 'preserve'), (src, []))
        self.assertEqual(filter_pdb(src, 'standard', ['HOH']), (src, []))
        kept, removed = filter_pdb(src, 'standard')
        self.assertEqual(kept, self.protein)
        self.assertEqual(removed[0]['serials'], [2])
        self.assertEqual(filter_pdb(src, 'protein-metal')[0], kept)

    def test_named_presets_are_distinct(self):
        na = atom(3, 'NA', 'NA', 20, 'Na', 3, True, '1+')
        gol = atom(4, 'C1', 'GOL', 30, 'C', 4, True)
        fad = atom(5, 'C1', 'FAD', 40, 'C', 5, True)
        src = self.protein + self.water + na + gol + fad
        for mode, extra in [('protein-only', b''), ('protein-ions', na), ('biological', na + fad),
                            ('crystal-dry', na + gol + fad), ('crystal', self.water + na + gol + fad),
                            ('custom', self.water + na + gol + fad)]:
            with self.subTest(mode=mode):
                kept, removed = filter_pdb(src, mode)
                self.assertEqual(kept, self.protein + extra)
                self.assertEqual(sum(len(r['atoms']) for r in removed) + len(kept.splitlines()), 5)
        self.assertEqual(filter_pdb(src, 'custom', remove=['GOL', 'NA'])[0], self.protein + self.water + fad)
        self.assertEqual(filter_pdb(src, 'biological', keep=['GOL', 'HOH'])[0], src)
        self.assertEqual(selection_policy(), selection_policy('standard'))
        self.assertNotEqual(selection_policy('custom')['sha256'], selection_policy('custom', remove=['GOL'])['sha256'])

    def test_water_sphere_is_inclusive_and_site_scoped(self):
        h = atom(7, 'H1', 'HOH', 11, 'H', 2, True)
        far = atom(8, 'O', 'WAT', 17, 'O', 4, True)
        src = self.protein + self.water + h + far
        args = arguments(['receptor', 'x.pdb', '-o', 'out', '--preset', 'custom', '--water', 'pocket',
                          '--water-center', '8', '0', '0', '--water-radius', '2'])
        kept, removed = filter_pdb(src, args.preset, water=args.water, center=args.water_center,
                                   radius=args.water_radius)
        self.assertEqual(kept, self.protein + self.water + h)
        self.assertEqual(removed[0]['serials'], [8])
        for kw in [dict(water='pocket'), dict(radius=3), dict(water='pocket', center=[0]*3, radius=float('nan')),
                   dict(water='none', keep=['HOH']), dict(keep=['WAT'], remove=['WAT']), dict(remove=['ALA'])]:
            with self.assertRaises(ValueError):
                filter_pdb(src, 'custom', **kw)

    def test_no_implicit_detachment_or_unresolved_exclusion(self):
        for mode in ('protein-only', 'protein-ions', 'crystal-dry'):
            with self.assertRaisesRegex(ValueError, 'contact'):
                filter_pdb(self.protein + self.water + self.sodium, mode)
        for mode in ('protein-only', 'protein-ions'):
            for record in [atom(2, 'C1', 'UNK', 10, 'C', 2, True), atom(2, 'N', 'NA', 10, 'N', 2, True),
                           atom(2, 'FE', 'HEM', 10, 'Fe', 2, True), atom(2, 'C', 'UDP', 10, 'C', 2)]:
                with self.assertRaises(ValueError):
                    filter_pdb(self.protein + record, mode)
        with self.assertRaisesRegex(ValueError, 'CONECT'):
            filter_pdb(self.protein + self.sodium + b'CONECT    3    1\n', 'protein-only')
        with self.assertRaisesRegex(ValueError, 'contact'):
            filter_pdb(self.protein + atom(2, 'ZN', 'ZN', 3, 'Zn', 2, True), 'protein-only')
        with self.assertRaisesRegex(ValueError, 'water composition'):
            filter_pdb(self.protein + atom(2, 'O', 'HOH', 8, 'O', 2, True, '1-'), 'crystal')

    def test_retained_mapping_survives_renumbering_but_not_loss(self):
        typed = 'ATOM     12' + self.protein[11:66].decode() + '    +0.000 C\n'
        self.assertEqual(retained_heavy_map(self.protein, typed, {9: 12}), {1: 12})
        with self.assertRaisesRegex(ValueError, 'missing or changed'):
            retained_heavy_map(self.protein + self.water, typed, {9: 12})

    def test_coordination_and_connectivity(self):
        src = self.protein + self.water + self.sodium
        self.assertEqual(filter_pdb(src, 'standard'), (src, []))
        contacts = []
        self.assertEqual(filter_pdb(src, 'biological', protected_contacts=contacts), (src, []))
        self.assertEqual(contacts, [dict(residue='A   2 ', name='HOH', serial=2, other_residue='A   3 ',
                                         other_element='NA', distance_A=2.5, cutoff_A=3.5)])
        with self.assertRaisesRegex(ValueError, 'metal contact'):
            filter_pdb(src, 'biological', water='none')
        with self.assertRaisesRegex(ValueError, 'metal contact'):
            filter_pdb(src, 'protein-metal')
        for extra in (b'CONECT    1    2\n', b'CONECT    2    1\n', b'LINK  ' + b' '*15 + b'A   2 ' + b' '*35 + b'\n'):
            with self.assertRaises(ValueError):
                filter_pdb(self.protein + self.water + extra, 'standard')
        with self.assertRaises(ValueError):
            filter_pdb(self.protein + self.protein, 'standard')
        with self.assertRaises(ValueError):
            filter_pdb(self.protein + atom(2, 'FE', 'HEM', 9, 'Fe', 2, True), 'protein-metal')

    def test_fixed_column_selection_preserves_order_and_insertion_codes(self):
        first = self.protein.replace(b'   1    ', b'   1A   ')
        water = self.water.replace(b'A   2 ', b'A   1B')
        ion = atom(7, 'CA', 'CA', 25, 'Ca', 7, True, '2+')
        src = (first + water + ion).replace(b'\n', b'\r\n')
        self.assertEqual(filter_pdb(src, 'preserve'), (src, []))
        retained, omitted = filter_pdb(src, 'protein-metal')
        self.assertEqual(retained, (first + ion).replace(b'\n', b'\r\n'))
        self.assertEqual(omitted[0]['residue'], 'A   1B')
        self.assertEqual(omitted[0]['serials'], [2])

    def test_invalid_model_altloc_or_element_rejected_before_selection(self):
        for src in (b'MODEL        1\n' + self.protein, self.protein + self.water[:76] + b'    \n',
                    self.protein + self.water[:16] + b'A' + self.water[17:], self.protein * 2):
            for preset in ('preserve', 'standard', 'protein-metal'):
                with self.subTest(preset=preset, src=src), self.assertRaises(ValueError):
                    filter_pdb(src, preset)

    def test_removal_leaves_no_internal_connectivity_or_anisou(self):
        oxygen = atom(2, 'O', 'HOH', 10, 'O', 2, True)
        hydrogen = atom(3, 'H1', 'HOH', 11, 'H', 2, True)
        src = (self.protein + oxygen + oxygen.replace(b'HETATM', b'ANISOU') + hydrogen
               + b'CONECT    2    3\nCONECT    3    2\n')
        retained, omitted = filter_pdb(src, 'standard')
        self.assertEqual(retained, self.protein)
        self.assertEqual(omitted[0]['serials'], [2, 3])
        with self.assertRaisesRegex(ValueError, 'unresolved CONECT'):
            filter_pdb(src + b'CONECT    1  999\n', 'standard')

    def test_orphan_hydrogen_is_opt_in_and_site_scoped(self):
        h = atom(5, 'H1', 'UOE', 12, 'H', 3, True)
        src = self.protein + h
        self.assertEqual(filter_pdb(src, 'preserve'), (src, []))
        with self.assertRaisesRegex(ValueError, 'hydrogen-only'):
            filter_pdb(src, 'standard')
        kept, removed = filter_pdb(src, 'standard', drop_orphan_h=True)
        self.assertEqual(kept, self.protein)
        self.assertEqual(removed[0]['atoms'][0]['serial'], 5)
        intact = src + atom(6, 'C1', 'UOE', 13, 'C', 3, True)
        self.assertEqual(filter_pdb(intact, 'standard', drop_orphan_h=True), (intact, []))
        for bad in (src + b'CONECT    5    1\n', self.protein + atom(5, 'H1', 'UOE', 1, 'H', 3, True),
                    self.protein + atom(5, 'H1', 'UOE', 10, 'H', 3, True, '1+')):
            with self.assertRaises(ValueError):
                filter_pdb(bad, 'standard', drop_orphan_h=True)

    def test_additive_name_does_not_override_charge_or_element(self):
        for element, charge in [('C', '  '), ('O', '1-')]:
            with self.assertRaisesRegex(ValueError, 'additive composition'):
                filter_pdb(self.protein + atom(3, 'O', 'HOH', 9, element, 2, True, charge), 'standard')

    def test_atom_field_distinguishes_na_from_acceptor_nitrogen(self):
        nitrogen = atom(8, 'N', 'HIS', -4, 'N')
        def typed(line, serial, ad):
            return (f'ATOM  {serial:5}' + line[11:66].decode() + f'    +0.000 {ad}\n')
        text = typed(nitrogen, 1, 'NA') + typed(self.sodium, 2, 'Na')
        raw = nitrogen + self.sodium
        meta = {1: (0, 0), 2: (1, 0)}
        self.assertEqual(heavy_atom_map(raw, text, meta), ({8: 1, 3: 2}, []))
        for bad in (text.replace('Na', 'NA'), text.replace('NA', 'Na'), text.splitlines()[0]):
            with self.assertRaises(ValueError):
                heavy_atom_map(raw, bad, meta)
        with self.assertRaisesRegex(ValueError, 'metal charge'):
            heavy_atom_map(raw, text, {1: (0, 0), 2: (0, 0)})
        self.assertEqual(heavy_atom_map(raw.replace(b'1+', b'  '), text, meta)[1][0]['serial'], 3)

    def test_ion_contract(self):
        src = self.protein + self.sodium
        self.assertEqual(_ions(src, True), (self.protein, [self.sodium.decode()]))
        for bad in (src.replace(b'1+', b'  '), src + b'CONECT    1    3\n'):
            with self.assertRaises(ValueError):
                _ions(bad, True)

    def test_ion_sites_and_link_scope(self):
        k = atom(4, 'K', 'K', 20, 'K', 4, True, '1+')
        co = atom(5, 'CO', 'B12', 30, 'Co', 301, True, '2+')
        b12 = co + atom(6, 'N', 'B12', 32, 'N', 301, True) + b'CONECT    5    6\n'
        with self.assertRaisesRegex(ValueError, 'embedded metal.*Co at B12 A 301'):
            _ions(k + b12, True)
        pair = b'LINK  '.ljust(21) + b'A   1 '.ljust(30) + b'A   2\n'
        self.assertEqual(_ions(self.protein + self.water + k + pair, True),
                         (self.protein + self.water + pair, [k.decode()]))
        for site in (b'A   1', b'A   2'):
            with self.assertRaisesRegex(ValueError, 'review of LINK'):
                _ions(self.protein + self.water + k + pair.replace(site, b'A   4'), True)
        with self.assertRaisesRegex(ValueError, 'malformed LINK'):
            _ions(k + b'LINK  bad\n', True)

    def test_ion_contacts_and_source_order(self):
        potassium = atom(4, 'K', 'K', 14.001, 'K', 4, True, '1+')
        src = self.sodium + self.protein + potassium
        self.assertEqual(_ions(src, True), (self.protein, [self.sodium.decode(), potassium.decode()]))
        self.assertEqual(_ions(src, False), (src, []))
        for distance in (0, 1.5, 12.5, 14.0):
            with self.subTest(distance=distance), self.assertRaisesRegex(ValueError, 'contact'):
                _ions(self.sodium + self.protein + atom(4, 'K', 'K', distance, 'K', 4, True, '1+'), True)
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            _ions(src + atom(5, 'O', 'HOH', 30, 'O', 3, True), True)

    def test_scoped_aliases(self):
        src = atom(1, 'C', 'ALA', 0, 'C') + atom(2, 'OT1', 'ALA', 1.22, 'O')
        normalized, changes, _ = normalize(src)
        self.assertEqual(changes[0]['after'], ['ALA', 'O'])
        self.assertEqual(normalized.splitlines()[1][16:], src.splitlines()[1][16:])
        with self.assertRaisesRegex(ValueError, 'collision'):
            normalize(src + atom(3, 'O', 'ALA', 1.22, 'O'))
        other = atom(1, 'O1', 'FME', 3, 'O')
        self.assertEqual(normalize(other), (other, [], {}))
        with self.assertRaisesRegex(ValueError, 'parent'):
            normalize(atom(1, 'CD', 'ILE', 0, 'C'))

    def test_manual_histidine_requires_both_nitrogens_after_repair(self):
        nd = atom(1, 'ND1', 'HIS', 0, 'N', 0)
        ne = atom(2, 'NE2', 'HIS', 2, 'N', 0)
        ring = nd + ne
        for state in ('HID', 'HIE'):
            assignment = ['A:0=' + state]
            self.assertEqual(_histidine_overrides(ring, assignment, {}), {'A:0': state})
            for data in (nd, ne, nd.replace(b'N  \n', b'N1+\n') + ne,
                         ring + atom(3, 'HD1' if state == 'HIE' else 'HE2', 'HIS', 3, 'H', 0)):
                with self.assertRaisesRegex(ValueError, 'conflicting histidine'):
                    _histidine_overrides(data, assignment, {})
            with self.assertRaisesRegex(ValueError, 'unique'):
                _histidine_overrides(ring, assignment * 2, {})
        self.assertEqual(_histidine_overrides(ring, [], {}), {})

    def test_hip_charge_and_polar_hydrogen_readback(self):
        nd = atom(1, 'ND1', 'HIS', 0, 'N', charge='1+')
        ne = atom(2, 'NE2', 'HIS', 2, 'N')
        ring = nd + ne
        for invalid in (ring.replace(b'1+', b'1-'), ring.replace(b'1+', b'2+'),
                        nd + ne.replace(b'N  \n', b'N1+\n'), ring + nd):
            with self.assertRaises(ValueError):
                _histidine_overrides(invalid, ['A:1=HIP'], {})
        self.assertEqual(_histidine_overrides(ring, ['A:1=HIP'], {}), {'A:1': 'HIP'})
        text = ''.join(atom(i, name, 'HIS', pos, 'H').decode()[:77] + 'HD\n'
                       for i, name, pos in [(3, 'HD1', -1), (4, 'HE2', 3)])
        def check(q1=1, q2=0, parents=None):
            _verify_hip(ring, ring, 'A:1', {1: 1, 2: 2}, {1: (q1, 0), 2: (q2, 0)},
                        parents if parents is not None else {3: 1, 4: 2}, text)
        check()
        with self.assertRaisesRegex(ValueError, 'formal charge'):
            check(0, 1)
        with self.assertRaisesRegex(ValueError, 'ring charge'):
            check(1, 1)
        for parents in ({3: 1}, {3: 2, 4: 1}):
            with self.assertRaisesRegex(ValueError, 'polar hydrogen'):
                check(parents=parents)

    def test_histidine_is_not_defaulted(self):
        self.assertEqual(normalize(atom(1, 'ND1', 'HIS', 1, 'N'))[2], {})
        self.assertEqual(normalize(atom(1, 'ND1', 'HSD', 1, 'N'))[2], {'A:1': 'HID'})
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            normalize(atom(1, 'HE2', 'HSD', 1, 'H'))
