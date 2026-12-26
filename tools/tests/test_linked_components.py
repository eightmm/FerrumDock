"""Checks independent of PB2 data; live Meeko optional."""
import sys
import unittest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import linked_components as lc

try:
    pinned = all(version(k) == v for k, v in lc.pi.PINNED.items())
except PackageNotFoundError:
    pinned = False


def atom(i, n, name, xyz):
    return (f'ATOM  {i:5d} {n:>4} {name:>3} B   1    ' + ''.join(f'{x:8.3f}' for x in xyz)
            + f'  1.00 20.00          {n[0]:>2}  \n').encode()


GLY = b''.join(atom(i, name, 'GLY', point) for i, (name, point) in enumerate([
    ('N', (0, 0, 0)), ('CA', (1.48, 0, 0)), ('C', (2.0, 1.41, 0)),
    ('O', (3.21, 1.66, 0)), ('OXT', (1.14, 2.32, 0))], 1))


class TemplatePolicy(unittest.TestCase):
    def test_terminal_glycine_never_reclassified_if_neighbor_close(self):
        neighboring = atom(9, 'C', 'ALA', (-1.33, 0, 0)).replace(b'B   1', b'B   0')
        src = neighboring + GLY
        self.assertEqual(lc.assemble(src, None), (src, {}, []))

    def test_reject_permuted_phosphonate_orders_even_if_edge_set_matches(self):
        rec = dict(site='FFQ A 502', serials={'P1': 1, 'O2': 2, 'O3': 3},
                   orders=[('P1', 'O2', 'single'), ('P1', 'O3', 'double')])
        swapped = {(11, 12): ('double', False), (11, 13): ('single', False)}
        with self.assertRaisesRegex(ValueError, 'FFQ A 502.*O2.*O3'):
            lc.validate([rec], {1: 11, 2: 12, 3: 13}, swapped, {}, {})

    def test_sulfotyrosine_is_internal_and_requires_sulfate_proton(self):
        rec = dict(site='TYS I 526', parent='TYS I 526', tag='XTY',
                   serials={'N': 1, 'C': 2, 'O3': 3}, orders=[], formal={}, polar=['N', 'O3'])
        serials = {i: i for i in (1, 2, 3)}
        meta = {i: (0, 0) for i in serials}
        bonds = {(1, 4): ('single', False), (2, 5): ('single', False)}
        with self.assertRaisesRegex(ValueError, 'external'):
            lc.validate([rec], serials, {}, meta, {6: 1, 7: 3})
        with self.assertRaisesRegex(ValueError, 'hydrogen'):
            lc.validate([rec], serials, bonds, meta, {6: 1})

    def test_reject_wrong_adduct_site(self):
        src = GLY + atom(6, 'S1', 'SGM', (5, 1, 0)).replace(b'ATOM  ', b'HETATM') + b'CONECT    6    1\n'
        with self.assertRaisesRegex(ValueError, 'invalid adduct parent'):
            lc.assemble(src, None)

    @unittest.skipUnless(pinned, 'requires pinned RDKit and Meeko')
    def test_free_zwitterion_graph_and_rejection_of_new_link(self):
        lc.pi.load_backend()
        view, templates, decisions = lc.assemble(GLY, None)
        self.assertEqual(view.count(b'XGL'), 5)
        self.assertEqual(set(templates), {'XGL'})
        self.assertEqual(decisions[0]['formal'], {'N': 1, 'OXT': -1})
        serials = {n: n for n in range(1, 6)}
        meta = {1: (1, 0), 2: (0, 0), 3: (0, 0), 4: (0, 0), 5: (-1, 0)}
        parents = {6: 1, 7: 1, 8: 1}
        bonds = {(1, 2): ('single', False), (2, 3): ('single', False),
                 (3, 4): ('double', False), (3, 5): ('single', False)}
        lc.validate(decisions, serials, bonds, meta, parents)
        with self.assertRaisesRegex(ValueError, 'external'):
            lc.validate(decisions, serials, {**bonds, (3, 20): ('single', False)}, meta, parents)
