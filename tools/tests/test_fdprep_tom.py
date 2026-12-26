from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import scipy.spatial  # noqa: F401
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_tom as tom
import fdprep_cli as cli


def _pdb_line(serial, name, res, chain, resseq, xyz, elem, tag='ATOM  ', charge=''):
    nm = f' {name:<3}' if len(name) < 4 else name[:4]
    return (f'{tag:<6}{serial:5d} {nm} {res:>3} {chain}{resseq:4d}    '
            f'{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {elem:>2}{charge:>2}')


def _pdbqt_line(serial, name, res, chain, resseq, xyz, ad, tag='ATOM  ', q=0.0):
    nm = f' {name:<3}' if len(name) < 4 else name[:4]
    return (f'{tag:<6}{serial:5d} {nm} {res:>3} {chain}{resseq:4d}    '
            f'{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00    {q:+6.3f} {ad:<2}')


class TomTests(unittest.TestCase):
    def test_no_unpinned_inputs(self):
        with self.assertRaisesRegex(ValueError, 'unverified source'):
            tom.prepare(b'', 'absent', '060-300', None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'header'
            path.write_bytes(b'HEADER 7TOM\n')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                tom._pinned(path, tom.HEADER)

    def test_charge_and_donor_states_are_not_interchangeable(self):
        for residue, atoms, charges, hydrogens in (
            ('ARG', {'NH1':1, 'NH2':2, 'NE':3}, {1:(1,0), 2:(0,0), 3:(0,0)}, {1:2, 2:2, 3:1}),
            ('HIS', {'ND1':1, 'NE2':2}, {1:(0,0), 2:(0,0)}, {2:1}),
        ):
            tom._check_state(residue, atoms, charges, Counter(hydrogens))
            with self.assertRaisesRegex(ValueError, 'charge'):
                tom._check_state(residue, atoms, {**charges, 1:(1-charges[1][0],0)}, Counter(hydrogens))
            with self.assertRaisesRegex(ValueError, 'polar H'):
                tom._check_state(residue, atoms, charges, Counter({1:1,2:1}))

    def test_check_donor_sites_verifies_exact_chain_residue_and_atom(self):
        src = {}
        links = []
        fe_serial = 1
        src[fe_serial] = _pdb_line(fe_serial, 'FE1', 'SF4', 'A', 602, (0.0, 0.0, 0.0), 'Fe', tag='HETATM')
        serial = 2
        for resseq in tom.CYS:
            src[serial] = _pdb_line(serial, 'SG', 'CYS', 'A', resseq, (2.3, 0.0, 0.0), 'S')
            links.append({'source_serials': [fe_serial, serial]})
            serial += 1
        for resseq in (36, 83):
            src[serial] = _pdb_line(serial, 'ND1', 'HIS', 'A', resseq, (2.1, 0.0, 0.0), 'N')
            links.append({'source_serials': [fe_serial, serial]})
            serial += 1
        # Non-CYS/HIS links (e.g. MET/SCN) are ignored by _check_donor_sites.
        src[serial] = _pdb_line(serial, 'N', 'MET', 'A', 606, (2.2, 0.0, 0.0), 'N', tag='HETATM')
        links.append({'source_serials': [fe_serial, serial]})
        tom._check_donor_sites(src, links)

        # Missing one CYS donor fails.
        with self.assertRaisesRegex(ValueError, 'coordination sites'):
            tom._check_donor_sites(src, links[1:])
        # Wrong chain (B instead of A) on a CYS donor fails.
        wrong_chain = dict(src)
        wrong_chain[2] = _pdb_line(2, 'SG', 'CYS', 'B', tom.CYS[0], (2.3, 0.0, 0.0), 'S')
        with self.assertRaisesRegex(ValueError, 'coordination sites'):
            tom._check_donor_sites(wrong_chain, links)
        # Wrong atom name (NE2 instead of ND1) on HIS fails.
        wrong_atom = dict(src)
        his_serial = 2 + len(tom.CYS)
        wrong_atom[his_serial] = _pdb_line(his_serial, 'NE2', 'HIS', 'A', 36, (2.1, 0.0, 0.0), 'N')
        with self.assertRaisesRegex(ValueError, 'coordination sites'):
            tom._check_donor_sites(wrong_atom, links)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_amine_places_tetrahedral_hydrogens_and_checks_anchor_angle(self):
        theta = math.radians(110.2)
        n_xyz = (0.0, 0.0, 0.0)
        ca_xyz = (1.46, 0.0, 0.0)
        fe_xyz = (2.1 * math.cos(theta), 2.1 * math.sin(theta), 0.0)
        atoms = {
            3985: _pdb_line(3985, 'N', 'MET', 'A', 606, n_xyz, 'N', tag='HETATM'),
            3986: _pdb_line(3986, 'CA', 'MET', 'A', 606, ca_xyz, 'C', tag='HETATM'),
            3964: _pdb_line(3964, 'FE4', 'SF4', 'A', 604, fe_xyz, 'Fe', tag='HETATM'),
        }
        hs = tom._amine(atoms)
        self.assertEqual(len(hs), 2)
        for h in hs:
            self.assertAlmostEqual(math.dist(n_xyz, h), 1.02, delta=0.005)
            # Symmetric across the z=0 plane formed by N, CA, FE4.
            self.assertGreater(abs(h[2]), 0.7)
            self.assertGreater(math.dist(fe_xyz, h), 2.4)
        self.assertAlmostEqual(hs[0][2], -hs[1][2], delta=0.002)
        self.assertAlmostEqual(math.dist(hs[0], hs[1]), 1.665, delta=0.02)

        # Anchor angle outside (105, 115) deg must fail.
        bad = dict(atoms)
        bad[3964] = _pdb_line(3964, 'FE4', 'SF4', 'A', 604, (0.0, 2.1, 0.0), 'Fe', tag='HETATM')
        with self.assertRaisesRegex(ValueError, 'invalid amine anchors'):
            tom._amine(bad)

    @unittest.skipUnless(HAS_NUMPY, 'numpy required')
    def test_tail_builds_c43_c44_and_rejects_bad_geometry_or_clash(self):
        # Construct a clean zig-zag 42-atom LPP chain (C1..C42) plus 44-atom ideal template.
        ideal = {}
        atoms = {}
        bond = 1.52
        half = math.radians(111.0 / 2.0)
        dx, dy = bond * math.sin(half), bond * math.cos(half)
        for idx in range(1, 45):
            pt = np.array([idx * dx, (idx % 2) * dy, 0.0])
            ideal[f'C{idx}'] = pt
            if idx <= 42:
                atoms[4040 + idx] = _pdb_line(
                    4040 + idx, f'C{idx}', 'LPP', 'A', 609, pt.tolist(), 'C', tag='HETATM'
                )
        for branch, angles in tom.BRANCHES.items():
            additions = tom._tail(atoms, ideal, angles)
            self.assertEqual([a['name'] for a in additions], ['C43', 'C44'])
            self.assertEqual([a['serial'] for a in additions], [4083, 4084])
            c42 = ideal['C42'].tolist()
            self.assertAlmostEqual(math.dist(c42, additions[0]['xyz']), bond, delta=0.003)
            self.assertAlmostEqual(math.dist(additions[0]['xyz'], additions[1]['xyz']), bond, delta=0.003)
            self.assertGreater(additions[0]['nearest_A'], 2.5)
            self.assertGreater(additions[1]['nearest_A'], 2.5)

        # Composition mismatch fails.
        with self.assertRaisesRegex(ValueError, 'unexpected lipid composition'):
            tom._tail({k: v for k, v in atoms.items() if k != 4082}, ideal, tom.BRANCHES['060-300'])

        # Bad CCD bond length fails.
        bad_ideal = dict(ideal)
        bad_ideal['C43'] = ideal['C42'] + np.array([2.2, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, 'lipid CCD geometry'):
            tom._tail(atoms, bad_ideal, tom.BRANCHES['060-300'])

        # Steric clash (an external atom placed right at C43) fails.
        c43_xyz = tom._tail(atoms, ideal, tom.BRANCHES['060-300'])[0]['xyz']
        clashing = dict(atoms)
        clashing[1] = _pdb_line(1, 'CA', 'ALA', 'A', 1, c43_xyz, 'C')
        with self.assertRaisesRegex(ValueError, 'lipid tail overlap'):
            tom._tail(clashing, ideal, tom.BRANCHES['060-300'])

    @unittest.skipUnless(HAS_NUMPY and HAS_SCIPY, 'numpy and scipy required')
    def test_resolve_hydroxyls_rotates_oh_and_rejects_unresolvable_clashes(self):
        # Serine-like CB(1)-OG(2)-HG(3) clashing with a fixed amide N(4)-HN(5).
        # OG is at origin, CB at (-1.42, 0, 0), HG at (0.33, 0.94, 0) (~109 deg).
        # Fixed HN sits at (0.33, 1.50, 0) -> 0.56 A from HG!
        lines = [
            _pdbqt_line(1, 'CB', 'SER', 'A', 10, (-1.420, 0.000, 0.000), 'C'),
            _pdbqt_line(2, 'OG', 'SER', 'A', 10, (0.000, 0.000, 0.000), 'OA'),
            _pdbqt_line(3, 'HG', 'SER', 'A', 10, (0.330, 0.940, 0.000), 'HD'),
            _pdbqt_line(4, 'N', 'ALA', 'A', 11, (0.330, 2.500, 0.000), 'N'),
            _pdbqt_line(5, 'HN', 'ALA', 'A', 11, (0.330, 1.500, 0.000), 'HD'),
        ]
        text = '\n'.join(lines) + '\n'
        bonds = {(1, 2): ('single', False), (2, 3): ('single', False), (4, 5): ('single', False)}
        parents = {3: 2, 5: 4}
        rec = {}
        updated = tom.resolve_hydroxyls(text, bonds, parents, rec)
        self.assertEqual(len(rec['modeled_oh_moves']), 1)
        move = rec['modeled_oh_moves'][0]
        self.assertEqual(move['serial'], 3)
        self.assertEqual(move['parent'], 2)
        out = tom._atoms(updated)
        self.assertEqual(out[1], lines[0])
        self.assertEqual(out[2], lines[1])
        self.assertEqual(out[4], lines[3])
        self.assertEqual(out[5], lines[4])
        self.assertGreaterEqual(math.dist(tom.pi.xyz(out[3]), tom.pi.xyz(out[5])), 1.60)
        self.assertAlmostEqual(math.dist(tom.pi.xyz(out[2]), tom.pi.xyz(out[3])),
                               math.dist(tom.pi.xyz(lines[1]), tom.pi.xyz(lines[2])), delta=0.005)

        # Two non-OH polar H clashing must raise 'unresolved short polar H pair'.
        non_oh = '\n'.join([
            _pdbqt_line(1, 'N', 'ALA', 'A', 10, (0.000, 0.000, 0.000), 'N'),
            _pdbqt_line(2, 'H', 'ALA', 'A', 10, (0.000, 1.000, 0.000), 'HD'),
            _pdbqt_line(3, 'N', 'ALA', 'A', 11, (0.000, 2.500, 0.000), 'N'),
            _pdbqt_line(4, 'H', 'ALA', 'A', 11, (0.000, 1.500, 0.000), 'HD'),
        ]) + '\n'
        with self.assertRaisesRegex(ValueError, 'unresolved short polar H pair'):
            tom.resolve_hydroxyls(non_oh, {(1, 2): ('single', False), (3, 4): ('single', False)},
                                  {2: 1, 4: 3}, {})

        # Surround the OH rotation cone with blocking carbons so no angle clears.
        blocked_lines = list(lines)
        serial = 6
        for deg in (0, 60, -60, 120, -120, 180):
            rad = math.radians(deg)
            pt = (0.330, 0.940 * math.cos(rad), 0.940 * math.sin(rad))
            blocked_lines.append(_pdbqt_line(serial, 'C', 'ALA', 'B', serial, pt, 'C'))
            serial += 1
        with self.assertRaisesRegex(ValueError, 'no clear modeled hydroxyl orientation'):
            tom.resolve_hydroxyls('\n'.join(blocked_lines) + '\n', bonds, parents, {})

    def test_validate_synthetic_full_graph_and_chain_scoped_cys_guard(self):
        """Build a minimal 4084-heavy-atom synthetic fixture covering validate()."""
        src_lines = []
        out_lines = []
        sm = {}
        bonds = {}
        meta = {}
        parents = {}
        next_h = 5000

        def add_heavy(serial, name, res, chain, resseq, xyz, elem, ad, fc=0, tag='ATOM  ', charge=''):
            src_lines.append(_pdb_line(serial, name, res, chain, resseq, xyz, elem, tag=tag, charge=charge))
            out_lines.append(_pdbqt_line(serial, name, res, chain, resseq, xyz, ad, tag=tag))
            sm[serial] = serial
            meta[serial] = (fc, 0)

        def add_h(parent_serial, res, chain, resseq, xyz, tag='ATOM  '):
            nonlocal next_h
            h = next_h
            next_h += 1
            out_lines.append(_pdbqt_line(h, 'H', res, chain, resseq, xyz, 'HD', tag=tag))
            meta[h] = (0, 0)
            parents[h] = parent_serial
            bonds[tuple(sorted((parent_serial, h)))] = ('single', False)
            return h

        serial = 1
        # 19 ARG residues (one with source charge annotation on NH2 to test charge_differences).
        for idx in range(1, 20):
            x = 200.0 + idx * 5.0
            add_heavy(serial, 'NH1', 'ARG', 'A', 1000 + idx, (x, 0.0, 0.0), 'N', 'N', fc=1)
            add_h(serial, 'ARG', 'A', 1000 + idx, (x, 1.0, 0.0))
            add_h(serial, 'ARG', 'A', 1000 + idx, (x, -1.0, 0.0))
            nh2_charge = '1+' if idx == 1 else ''
            add_heavy(serial + 1, 'NH2', 'ARG', 'A', 1000 + idx, (x + 1.0, 0.0, 0.0), 'N', 'N', fc=0, charge=nh2_charge)
            add_h(serial + 1, 'ARG', 'A', 1000 + idx, (x + 1.0, 1.0, 0.0))
            add_h(serial + 1, 'ARG', 'A', 1000 + idx, (x + 1.0, -1.0, 0.0))
            add_heavy(serial + 2, 'NE', 'ARG', 'A', 1000 + idx, (x + 2.0, 0.0, 0.0), 'N', 'N', fc=0)
            add_h(serial + 2, 'ARG', 'A', 1000 + idx, (x + 2.0, 1.0, 0.0))
            serial += 3

        # 12 HIS residues (including coordinating A36 and A83).
        his_nums = [36, 83] + [1100 + i for i in range(10)]
        his_nd1_serial = {}
        for idx, resseq in enumerate(his_nums):
            x = 400.0 + idx * 5.0
            add_heavy(serial, 'ND1', 'HIS', 'A', resseq, (x, 0.0, 0.0), 'N', 'NA', fc=0)
            his_nd1_serial[resseq] = serial
            add_heavy(serial + 1, 'NE2', 'HIS', 'A', resseq, (x + 1.0, 0.0, 0.0), 'N', 'N', fc=0)
            add_h(serial + 1, 'HIS', 'A', resseq, (x + 1.0, 1.0, 0.0))
            serial += 2

        # 12 coordinating CYS on chain A (thiolate: fc=-1, 0 H).
        cys_sg_serial = {}
        for idx, resseq in enumerate(tom.CYS):
            add_heavy(serial, 'SG', 'CYS', 'A', resseq, (600.0 + idx * 5.0, 0.0, 0.0), 'S', 'S', fc=-1)
            cys_sg_serial[resseq] = serial
            serial += 1

        # One non-coordinating CYS on chain A (neutral thiol: fc=0, 1 H).
        add_heavy(serial, 'SG', 'CYS', 'A', 999, (700.0, 0.0, 0.0), 'S', 'SA', fc=0)
        add_h(serial, 'CYS', 'A', 999, (700.0, 1.3, 0.0))
        serial += 1

        # One CYS on chain B sharing resseq=9 with a bound chain-A CYS: MUST be treated as unbound!
        cys_b9 = serial
        add_heavy(cys_b9, 'SG', 'CYS', 'B', tom.CYS[0], (710.0, 0.0, 0.0), 'S', 'SA', fc=0)
        cys_b9_h = add_h(cys_b9, 'CYS', 'B', tom.CYS[0], (710.0, 1.3, 0.0))
        serial += 1

        # Cofactors at serials >= 3960 and filler ALA atoms to reach exact count 4084.
        # Reserve serials: 3960..3965 (3 SF4), 3966..3967 (MET), 3968..3971 (2 SCN), 4082..4084 (LPP).
        cofactor_serials = {3960, 3961, 3962, 3963, 3964, 3965, 3966, 3967, 3968, 3969, 3970, 3971, 4082, 4083, 4084}
        while len(sm) + len(cofactor_serials) < 4084:
            if serial in cofactor_serials:
                serial += 1
                continue
            add_heavy(serial, 'CA', 'ALA', 'A', 2000 + (serial % 5000), (1000.0 + serial * 0.1, 10.0, 0.0), 'C', 'C', fc=0)
            serial += 1

        # Three SF4 clusters (602, 603, 604) with 1 FE + 1 S each; serial 3964 is FE4.
        for idx, (resseq, fe_s, s_s) in enumerate(((602, 3960, 3961), (603, 3962, 3963), (604, 3964, 3965))):
            x = 10.0 + idx * 10.0
            add_heavy(fe_s, 'FE4', 'SF4', 'A', resseq, (x, 0.0, 0.0), 'Fe', 'Fe', fc=None, tag='HETATM')
            add_heavy(s_s, 'S1', 'SF4', 'A', resseq, (x + 2.3, 0.0, 0.0), 'S', 'S', fc=-2, tag='HETATM')
            bonds[(fe_s, s_s)] = ('single', False)

        # MET A 606 (N + OXT) with 2 amine H >= 2.4 A from FE4 (3964 at x=30.0).
        add_heavy(3966, 'N', 'MET', 'A', 606, (30.0, 3.0, 0.0), 'N', 'N', fc=0, tag='HETATM')
        add_heavy(3967, 'OXT', 'MET', 'A', 606, (31.5, 3.0, 0.0), 'O', 'OA', fc=-1, tag='HETATM')
        bonds[(3966, 3967)] = ('single', False)
        amine = [[30.0, 4.0, 0.5], [30.0, 4.0, -0.5]]
        for h_xyz in amine:
            add_h(3966, 'MET', 'A', 606, h_xyz, tag='HETATM')

        # SCN A 607 and A 608.
        for idx, (resseq, c_s, s_s) in enumerate(((607, 3968, 3969), (608, 3970, 3971))):
            y = 20.0 + idx * 10.0
            add_heavy(c_s, 'C', 'SCN', 'A', resseq, (0.0, y, 0.0), 'C', 'C', fc=0, tag='HETATM')
            add_heavy(s_s, 'S', 'SCN', 'A', resseq, (1.6, y, 0.0), 'S', 'S', fc=-1, tag='HETATM')
            bonds[(c_s, s_s)] = ('single', False)

        # LPP A 609 with O2 (-1), C43 (4083), C44 (4084).
        add_heavy(4082, 'O2', 'LPP', 'A', 609, (50.0, 50.0, 0.0), 'O', 'OA', fc=-1, tag='HETATM')
        add_heavy(4083, 'C43', 'LPP', 'A', 609, (51.52, 50.0, 0.0), 'C', 'C', fc=0, tag='HETATM')
        add_heavy(4084, 'C44', 'LPP', 'A', 609, (53.04, 50.0, 0.0), 'C', 'C', fc=0, tag='HETATM')
        bonds[(4082, 4083)] = ('single', False)
        bonds[(4083, 4084)] = ('single', False)

        orders = {
            'SF4': {('FE4', 'S1'): 'single'},
            'MET': {('N', 'OXT'): 'single'},
            'SCN': {('C', 'S'): 'single'},
            'LPP': {('C43', 'O2'): 'single', ('C43', 'C44'): 'single'},
        }
        links = [{'source_serials': [3960, cys_sg_serial[r]]} for r in tom.CYS]
        links += [{'source_serials': [3962, his_nd1_serial[r]]} for r in (36, 83)]
        links += [{'source_serials': [3964, 3966]}]
        rec = {
            'coordination': links,
            'amine': amine,
            'tail': [
                {'serial': 4083, 'xyz': [51.52, 50.0, 0.0]},
                {'serial': 4084, 'xyz': [53.04, 50.0, 0.0]},
            ],
        }
        full = ('\n'.join(src_lines) + '\n').encode('ascii')
        text = '\n'.join(out_lines) + '\n'

        tom.validate(full, text, sm, bonds, meta, parents, orders, rec)
        self.assertEqual(len(rec['charge_differences']), 1)
        self.assertEqual(rec['charge_differences'][0]['annotation'], '1+')
        self.assertTrue(all('exported_serials' in l for l in rec['coordination']))

        # Chain-B CYS9 must fail if erroneously modeled as thiolate (fc=-1, 0 H).
        meta[cys_b9] = (-1, 0)
        del parents[cys_b9_h]
        with self.assertRaisesRegex(ValueError, 'thiolate state'):
            tom.validate(full, text, sm, bonds, meta, parents, orders, rec)
        meta[cys_b9] = (0, 0)
        parents[cys_b9_h] = cys_b9

        # Spurious covalent bond on a coordination link must fail.
        coord_edge = tuple(sorted((3964, 3966)))
        bonds[coord_edge] = ('single', False)
        with self.assertRaisesRegex(ValueError, 'CCD bonds|spurious covalent coordination'):
            tom.validate(full, text, sm, bonds, meta, parents, orders, rec)
        del bonds[coord_edge]

        # Non-neutral polar H must fail.
        meta[cys_b9_h] = (1, 0)
        with self.assertRaisesRegex(ValueError, 'non-neutral polar H'):
            tom.validate(full, text, sm, bonds, meta, parents, orders, rec)
        meta[cys_b9_h] = (0, 0)

        # Bad lipid tail bond length must fail.
        bad_tail = dict(rec, tail=[{'serial': 4083, 'xyz': [51.52, 50.0, 0.0]}, {'serial': 4084, 'xyz': [55.0, 50.0, 0.0]}])
        with self.assertRaisesRegex(ValueError, 'lipid tail geometry'):
            tom.validate(full, text, sm, bonds, meta, parents, orders, bad_tail)

    def test_cluster_restore_keeps_names_graph_and_unknown_fe(self):
        cluster = {10:'HETATM   10 FE1  SF4 A 602       1.000   2.000   3.000  1.00 14.00          Fe  ',
                   11:'HETATM   11  S2  SF4 A 602       2.000   4.000   3.000  1.00 14.00           S  '}
        bonds, meta = {}, {}
        text = tom.restore('', bonds, meta, cluster, [(10,11)])
        self.assertEqual(meta, {1:(None,0), 2:(-2,0)})
        self.assertEqual(bonds, {(1,2):('single',False)})
        self.assertEqual(tom._atoms(text)[1][12:27], cluster[10][12:27])

    def test_unknown_formal_charge_is_not_zero(self):
        with patch.object(tom.pi, 'version', return_value='test'):
            text = tom.pi.manifest_text('test', 'receptor', b'', 'test', {}, {(1,2):('single',False)},
                                        {1:(None,0), 2:(-2,0), 3:(0,0)})
        self.assertNotIn('atom 1', text)
        self.assertIn('atom 2 formal_charge=-2', text)
        self.assertIn('atom 3 formal_charge=0', text)
        self.assertIn('bond 1 2 single', text)

    @unittest.skipUnless(os.getenv('FDPREP_TOM_ROOT'), 'pinned PB2 and chemistry environment required')
    def test_both_tail_states_and_negative_controls(self):
        root = Path(os.environ['FDPREP_TOM_ROOT'])
        raw = (root/'source/inputs/7TOM_5AD/7TOM_5AD_protein.pdb').read_bytes()
        header = root/'research09/7TOM.pdb'
        ccd = root/'gap09/resources'
        binary = os.environ['FDPREP_BINARY']
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder/'raw.pdb'
            src.write_bytes(raw)
            def args(output, *extra):
                return cli.arguments(['receptor', str(src), '-o', str(folder/output), '--binary', binary,
                                      '--preset', 'biological', '--ccd', str(ccd), *extra])
            with self.assertRaisesRegex(ValueError, 'unverified source'):
                cli.run(args('bad', '--pb2-tom-model', str(header), '000-000'))
            self.assertFalse((folder/'bad').exists())
            with self.assertRaises(ValueError):
                cli.run(args('strict'))
            self.assertFalse((folder/'strict').exists())
            for branch in tom.BRANCHES:
                f = cli.run(args(branch, '--pb2-tom-model', str(header), branch))
                m = json.loads((f/'receipt.json').read_text())
                self.assertEqual((f/'source.pdb').read_bytes(), raw)
                full = (f/'modeled.pdb').read_bytes()
                self.assertEqual(b''.join(l for l in full.splitlines(True) if not l.startswith((b'ATOM  ', b'HETATM'))
                                          or int(l[6:11])<=4082), raw)
                self.assertEqual(m['retained_heavy_atoms'], 4082)
                self.assertEqual(m['modeled_heavy_atoms'], 2)
                self.assertEqual(len(m['unassigned_metal_charges']), 12)
                self.assertFalse(m['omitted_residues'])
                self.assertEqual(len(m['tom_model']['coordination']), 18)
                text = (f/'receptor.pdbqt').read_text()
                out = tom._atoms(text)
                sm = {int(k):v for k,v in m['heavy_serial_map'].items()}
                self.assertTrue(all(math.dist(tom.pi.xyz(out[sm[3964]]), p)>2.4 for p in m['tom_model']['amine']))
                lines = (f/'receptor.fdmol').read_text().splitlines()
                meta = {s:(None,0) for s in out}
                bonds, parents = {}, {}
                for line in lines:
                    a = line.split()
                    if line.startswith('atom '):
                        fields = dict(token.split('=',1) for token in a[2:])
                        charge = fields.get('formal_charge')
                        meta[int(a[1])] = (None if charge is None else int(charge), int(fields.get('isotope',0)))
                        if 'retained_parent' in fields:
                            parents[int(a[1])] = int(fields['retained_parent'])
                    if line.startswith('bond '):
                        bonds[int(a[1]),int(a[2])] = (a[3],False)
                orders = tom.prepare(raw,header,branch,ccd)[-2]
                def check(view=text):
                    tom.validate(full,view,sm,bonds,meta,parents,orders,m['tom_model'])
                check()
                swapped = text.replace(out[sm[3964]], out[sm[3964]].replace('FE4', 'FE3'))
                self.assertNotEqual(swapped, text)
                with self.assertRaisesRegex(ValueError, 'cofactor identity'):
                    check(swapped)
                meta[9999] = (0,0)
                parents[9999] = sm[90]
                with self.assertRaisesRegex(ValueError, 'thiolate'):
                    check()
                del parents[9999]
                meta[sm[3965]] = (1,0)
                with self.assertRaisesRegex(ValueError, 'formal charge'):
                    check()
                meta[sm[3965]] = (-2,0)
                bonds[tuple(sorted((sm[3997],sm[3999])))] = ('single',False)
                with self.assertRaisesRegex(ValueError, 'CCD bonds'):
                    check()
