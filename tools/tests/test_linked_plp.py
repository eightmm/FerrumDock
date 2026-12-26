"""Synthetic graph guards; no CCD downloads or PB2 files in the test suite."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import linked_plp as plp


class LinkedPlp(unittest.TestCase):
    def setUp(self):
        # Minimal artificial cofactor only for testing assembly. The real
        # template() independently verifies both complete CCD graphs.
        names = 'N CA C O CB CG CD CE NZ C4A C4 O3 O2P O3P'.split()
        self.ids = {name: i for i, name in enumerate(names, 1)}
        self.elements = {name: name[0] for name in names}
        self.orders = {plp.edge('NZ', 'C4A'): 'double', plp.edge('C4A', 'C4'): 'single',
                       plp.edge('C4', 'O3'): 'single', plp.edge('C4', 'O2P'): 'single',
                       plp.edge('C4', 'O3P'): 'single'}
        lines = []
        for name, i in self.ids.items():
            record, res, num = ('ATOM  ', 'LYS', 41) if name in plp.LYS else ('HETATM', 'PLP', 401)
            charge = '1+' if name == 'NZ' else '  '
            lines.append(f'{record}{i:5} {name:>4} {res} A{num:4}    {i*1.32:8.3f}{0:8.3f}{0:8.3f}'
                         f'  1.00 10.00          {name[0]:>2}{charge}\n')
        lines.extend(f'CONECT{self.ids[a]:5}{self.ids[b]:5}\n' for a, b in self.orders)
        self.data = ''.join(lines).encode()

    def test_composite_is_an_internal_view_only(self):
        with patch.object(plp, 'template', return_value=(None, self.elements, self.orders)):
            view, _, sites, _ = plp.assemble(self.data, None)
            self.assertEqual(sites[0]['serials'], self.ids)
            self.assertEqual(sites[0]['plp'], 'PLP A 401 ')
            self.assertEqual(view.count(b'LLP'), len(self.ids))
            for original, line in zip(self.data.splitlines(), view.splitlines(), strict=True):
                self.assertEqual(original[6:17], line[6:17])
                self.assertEqual(original[27:], line[27:])
            for bad in (self.data.replace(b'1+', b'  '), self.data + b'CONECT   11    8\n',
                        self.data.replace(b'CONECT   10    9\n', b''),
                        self.data.replace(b' C4A ', b' O4A '), self.data.replace(b'  13.200', b'  18.200')):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    plp.assemble(bad, None)

    def test_export_rejects_wrong_bond_charge_hydrogen_or_external_link(self):
        sites = [{'serials': self.ids}]
        serial_map = {i: i for i in self.ids.values()}
        bonds = {plp.edge(self.ids[a], self.ids[b]): (v, False) for (a, b), v in self.orders.items()}
        bonds.update({(1, 40): ('single', False), (3, 41): ('single', False)})
        meta = {i: ({'NZ': 1, 'O2P': -1, 'O3P': -1}.get(name, 0), 0) for name, i in self.ids.items()}
        parents = {20: 1, 21: 9, 22: 12}
        plp.validate(sites, self.orders, serial_map, bonds, meta, parents)
        for b, m, p in (({**bonds, (9, 10): ('single', False)}, meta, parents),
                        ({**bonds, (10, 45): ('single', False)}, meta, parents),
                        (bonds, {**meta, 9: (0, 0)}, parents),
                        (bonds, meta, {**parents, 23: 9})):
            with self.assertRaises(ValueError):
                plp.validate(sites, self.orders, serial_map, b, m, p)
