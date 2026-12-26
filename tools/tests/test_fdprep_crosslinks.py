"""Unit, negative-control, and real strict-Meeko tests for tools/fdprep_crosslinks.py."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fdprep_crosslinks as xl
import meeko_offline as pi

_HAS_CHEM = all(importlib.util.find_spec(m) is not None for m in ('gemmi', 'rdkit', 'meeko'))

# Locate clean local PB2 snapshot (either in this workspace or original read-only repo).
_CANDIDATE_PB2 = [
    Path(__file__).resolve().parents[2] / 'data/local/pb2-308-v1',
]
_PB2_ROOT = next((p for p in _CANDIDATE_PB2 if (p / 'source/inputs').is_dir() and (p / 'resources/ccd.json').is_file()), None)
_FIXER_PY = Path.home() / '.local/share/mamba/envs/unidock2/bin/python'


def _atom_line(rec, serial, name, resname, chain, resseq, x, y, z, elem, occ=1.0, charge='  '):
    aname = f' {name:<3}' if len(name) <= 3 else name
    return (
        f'{rec:<6}{serial:5} {aname} {resname:>3} {chain}{resseq:4}    '
        f'{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f} 20.00          {elem:>2}{charge}\n'
    )


def _stub_jwg_ccd():
    heavy = {
        'C1': 'C', 'C2': 'C', 'C3': 'C', 'C4': 'C', 'C5': 'C', 'C6': 'C', 'C7': 'C',
        'N1': 'N', 'O1': 'O', 'O2': 'O', 'O3': 'O', 'O4': 'O',
    }
    bonds = {
        xl.edge('O1', 'C1'): 'double',
        xl.edge('C1', 'C2'): 'single',
        xl.edge('C2', 'C3'): 'single',
        xl.edge('C3', 'N1'): 'single',
        xl.edge('N1', 'C4'): 'single',
        xl.edge('C4', 'O2'): 'double',
        xl.edge('C4', 'C5'): 'single',
        xl.edge('C5', 'C6'): 'single',
        xl.edge('C6', 'C7'): 'single',
        xl.edge('C7', 'O3'): 'double',
        xl.edge('C7', 'O4'): 'single',
    }
    h_parent = {
        'H1': 'C5', 'H2': 'C5', 'H3': 'C6', 'H4': 'C6', 'H5': 'N1',
        'H6': 'C2', 'H7': 'C2', 'H8': 'C3', 'H9': 'C3', 'H10': 'O4',
    }
    max_h = {'C5': 1, 'C6': 2, 'N1': 1, 'C2': 2, 'C3': 2, 'O4': 1}
    return dict(name='JWG', sha256=xl.CCD_FINGERPRINTS['JWG'], heavy=heavy, bonds=bonds, h_parent=h_parent, max_h=max_h)


def _stub_rf6_ccd():
    heavy = {
        'C': 'C', 'C1': 'C', 'C2': 'C', 'C3': 'C', 'C4': 'C', 'C5': 'C', 'C6': 'C', 'C7': 'C',
        'N': 'N', 'N1': 'N', 'N2': 'N',
    }
    bonds = {
        xl.edge('N2', 'C3'): 'single',
        xl.edge('N', 'C3'): 'aromatic',
        xl.edge('N', 'C2'): 'aromatic',
        xl.edge('C1', 'C2'): 'single',
        xl.edge('C1', 'C'): 'single',
        xl.edge('C3', 'N1'): 'aromatic',
        xl.edge('C2', 'C5'): 'aromatic',
        xl.edge('N1', 'C4'): 'aromatic',
        xl.edge('C7', 'C6'): 'single',
        xl.edge('C5', 'C4'): 'aromatic',
        xl.edge('C4', 'C6'): 'single',
    }
    h_parent = {
        'H1': 'C6', 'H2': 'C6', 'H3': 'C7', 'H4': 'C7', 'H5': 'C7',
        'H6': 'N2', 'H7': 'N2', 'H8': 'C', 'H9': 'C', 'H10': 'C',
        'H11': 'C1', 'H12': 'C1', 'H13': 'C5',
    }
    max_h = {'C6': 2, 'C7': 2, 'N2': 2, 'C': 2, 'C1': 2, 'C5': 1}
    return dict(name='RF6', sha256=xl.CCD_FINGERPRINTS['RF6'], heavy=heavy, bonds=bonds, h_parent=h_parent, max_h=max_h)


class _StubTpl:
    def __init__(self, label, atom_names):
        self.label = label
        self.atom_names = atom_names


def _stub_build_jwg(ccd):
    names = 'O1 C1 C2 C3 N1 C4 O2 C5 C6 C7 O3 O4'.split()
    return _StubTpl('JWG', names), dict(ccd['heavy']), dict(ccd['bonds']), {}, ['N1', 'O4']


def _stub_build_rf6(ccd):
    names = 'N2 C3 N C2 C1 C C5 C4 C6 C7 N1'.split()
    return _StubTpl('RF6', names), dict(ccd['heavy']), dict(ccd['bonds']), {}, ['N2', 'N2']


def _stub_build_cys(terminal, sg_label):
    heavy = dict(xl.CYS_HEAVY)
    orders = {
        xl.edge('C', 'O'): 'double',
        xl.edge('C', 'CA'): 'single',
        xl.edge('CA', 'N'): 'single',
        xl.edge('CA', 'CB'): 'single',
        xl.edge('CB', 'SG'): 'single',
    }
    formal = {}
    polar = ['N']
    if terminal == 'nterm':
        formal = {'N': 1}
        polar = ['N', 'N', 'N']
    elif terminal == 'cterm':
        heavy['OXT'] = 'O'
        orders[xl.edge('C', 'OXT')] = 'single'
        formal = {'OXT': -1}
    return _StubTpl(f'CYS:{terminal}:{sg_label}', list(heavy)), heavy, orders, formal, polar


def _stub_build_lys(terminal, nz_label):
    heavy = dict(xl.LYS_HEAVY)
    orders = {
        xl.edge('C', 'O'): 'double',
        xl.edge('C', 'CA'): 'single',
        xl.edge('CA', 'N'): 'single',
        xl.edge('CA', 'CB'): 'single',
        xl.edge('CB', 'CG'): 'single',
        xl.edge('CG', 'CD'): 'single',
        xl.edge('CD', 'CE'): 'single',
        xl.edge('CE', 'NZ'): 'single',
    }
    formal = {}
    polar = ['N', 'NZ']
    if terminal == 'nterm':
        formal = {'N': 1}
        polar = ['N', 'N', 'N', 'NZ']
    elif terminal == 'cterm':
        heavy['OXT'] = 'O'
        orders[xl.edge('C', 'OXT')] = 'single'
        formal = {'OXT': -1}
    return _StubTpl(f'LYS:{terminal}:{nz_label}', list(heavy)), heavy, orders, formal, polar


def _build_synthetic_jwg_pdb(
    *,
    c5_dist=1.81,
    c1_dist=1.32,
    nz_charge='1+',
    jwg_o4_charge='  ',
    add_cys_hg=False,
    lys_hz_count=0,
    add_jwg_both_c5_h=False,
    drop_lys_conect=False,
    swap_o3_o4=False,
    extra_header='',
):
    lines = []
    if extra_header:
        lines.append(extra_header)
    serial = 1
    ids = {}

    def add(rec, tag, name, resn, ch, rseq, x, y, z, elem, charge='  '):
        nonlocal serial
        s = serial
        serial += 1
        ids[(tag, name)] = s
        lines.append(_atom_line(rec, s, name, resn, ch, rseq, x, y, z, elem, charge=charge))
        return s

    # Chain A: GLY 338 -- CYS 339 -- GLY 340
    add('ATOM  ', 'a_prev', 'N', 'GLY', 'A', 338, -3.0, 0.0, 0.0, 'N')
    add('ATOM  ', 'a_prev', 'CA', 'GLY', 'A', 338, -2.0, 0.0, 0.0, 'C')
    add('ATOM  ', 'a_prev', 'C', 'GLY', 'A', 338, -1.33, 0.0, 0.0, 'C')
    add('ATOM  ', 'a_prev', 'O', 'GLY', 'A', 338, -1.33, 1.23, 0.0, 'O')

    add('ATOM  ', 'cys', 'N', 'CYS', 'A', 339, 0.0, 0.0, 0.0, 'N')
    add('ATOM  ', 'cys', 'CA', 'CYS', 'A', 339, 1.45, 0.0, 0.0, 'C')
    add('ATOM  ', 'cys', 'C', 'CYS', 'A', 339, 2.95, 0.0, 0.0, 'C')
    add('ATOM  ', 'cys', 'O', 'CYS', 'A', 339, 2.95, 1.23, 0.0, 'O')
    add('ATOM  ', 'cys', 'CB', 'CYS', 'A', 339, 1.45, -1.52, 0.0, 'C')
    add('ATOM  ', 'cys', 'SG', 'CYS', 'A', 339, 1.45, -3.32, 0.0, 'S')
    if add_cys_hg:
        add('ATOM  ', 'cys', 'HG', 'CYS', 'A', 339, 2.45, -3.32, 0.0, 'H')

    add('ATOM  ', 'a_next', 'N', 'GLY', 'A', 340, 4.28, 0.0, 0.0, 'N')
    add('ATOM  ', 'a_next', 'CA', 'GLY', 'A', 340, 5.73, 0.0, 0.0, 'C')
    add('ATOM  ', 'a_next', 'C', 'GLY', 'A', 340, 7.23, 0.0, 0.0, 'C')
    add('ATOM  ', 'a_next', 'O', 'GLY', 'A', 340, 7.23, 1.23, 0.0, 'O')
    lines.append('TER\n')

    # Chain B: GLY 84 -- LYS 85 -- GLY 86 (place LYS NZ relative to JWG C1 so internal JWG geometry is fixed)
    y_c5 = -3.32 - c5_dist
    y_c1 = y_c5 - 7.30  # C5 -> C4(-1.5) -> N1(-2.85) -> C3(-4.30) -> C2(-5.80) -> C1(-7.30)
    y_nz = y_c1 - c1_dist
    y_b = y_nz - 7.50
    add('ATOM  ', 'b_prev', 'N', 'GLY', 'B', 84, -3.0, y_b, 0.0, 'N')
    add('ATOM  ', 'b_prev', 'CA', 'GLY', 'B', 84, -2.0, y_b, 0.0, 'C')
    add('ATOM  ', 'b_prev', 'C', 'GLY', 'B', 84, -1.33, y_b, 0.0, 'C')
    add('ATOM  ', 'b_prev', 'O', 'GLY', 'B', 84, -1.33, y_b - 1.23, 0.0, 'O')

    add('ATOM  ', 'lys', 'N', 'LYS', 'B', 85, 0.0, y_b, 0.0, 'N')
    add('ATOM  ', 'lys', 'CA', 'LYS', 'B', 85, 1.45, y_b, 0.0, 'C')
    add('ATOM  ', 'lys', 'C', 'LYS', 'B', 85, 2.95, y_b, 0.0, 'C')
    add('ATOM  ', 'lys', 'O', 'LYS', 'B', 85, 2.95, y_b - 1.23, 0.0, 'O')
    add('ATOM  ', 'lys', 'CB', 'LYS', 'B', 85, 1.45, y_b + 1.50, 0.0, 'C')
    add('ATOM  ', 'lys', 'CG', 'LYS', 'B', 85, 1.45, y_b + 3.00, 0.0, 'C')
    add('ATOM  ', 'lys', 'CD', 'LYS', 'B', 85, 1.45, y_b + 4.50, 0.0, 'C')
    add('ATOM  ', 'lys', 'CE', 'LYS', 'B', 85, 1.45, y_b + 6.00, 0.0, 'C')
    add('ATOM  ', 'lys', 'NZ', 'LYS', 'B', 85, 1.45, y_nz, 0.0, 'N', charge=nz_charge)
    for k in range(1, lys_hz_count + 1):
        add('ATOM  ', 'lys', f'HZ{k}', 'LYS', 'B', 85, 1.45 + 0.5 * k, y_nz, 0.8, 'H')

    add('ATOM  ', 'b_next', 'N', 'GLY', 'B', 86, 4.28, y_b, 0.0, 'N')
    add('ATOM  ', 'b_next', 'CA', 'GLY', 'B', 86, 5.73, y_b, 0.0, 'C')
    add('ATOM  ', 'b_next', 'C', 'GLY', 'B', 86, 7.23, y_b, 0.0, 'C')
    add('ATOM  ', 'b_next', 'O', 'GLY', 'B', 86, 7.23, y_b - 1.23, 0.0, 'O')
    lines.append('TER\n')

    # JWG B 101 with valid internal bond lengths (1.23-1.50 A)
    jwg_atoms = [
        ('C5', (1.45, y_c5, 0.0), 'C', '  '),
        ('C6', (2.95, y_c5, 0.0), 'C', '  '),
        ('C7', (4.45, y_c5, 0.0), 'C', '  '),
        ('O3', (5.70, y_c5 + 0.5, 0.0), 'O', '  '),
        ('O4', (5.70, y_c5 - 0.5, 0.0), 'O', jwg_o4_charge),
        ('C4', (1.45, y_c5 - 1.50, 0.0), 'C', '  '),
        ('O2', (0.22, y_c5 - 1.50, 0.0), 'O', '  '),
        ('N1', (1.45, y_c5 - 2.85, 0.0), 'N', '  '),
        ('C3', (1.45, y_c5 - 4.30, 0.0), 'C', '  '),
        ('C2', (1.45, y_c5 - 5.80, 0.0), 'C', '  '),
        ('C1', (1.45, y_c1, 0.0), 'C', '  '),
        ('O1', (0.22, y_c1, 0.0), 'O', '  '),
    ]
    if swap_o3_o4:
        jwg_atoms[3], jwg_atoms[4] = jwg_atoms[4], jwg_atoms[3]
    for name, (x, y, z), elem, chg in jwg_atoms:
        add('HETATM', 'jwg', name, 'JWG', 'B', 101, x, y, z, elem, charge=chg)
    if add_jwg_both_c5_h:
        add('HETATM', 'jwg', 'H1', 'JWG', 'B', 101, 1.45, y_c5, 1.09, 'H')
        add('HETATM', 'jwg', 'H2', 'JWG', 'B', 101, 1.45, y_c5, -1.09, 'H')

    ccd = _stub_jwg_ccd()
    conects = [(ids[('jwg', a)], ids[('jwg', b)]) for a, b in ccd['bonds']]
    conects.append((ids[('cys', 'SG')], ids[('jwg', 'C5')]))
    if not drop_lys_conect:
        conects.append((ids[('lys', 'NZ')], ids[('jwg', 'C1')]))
    for a, b in conects:
        lines.append(f'CONECT{a:5}{b:5}\n')
    lines.append('END\n')
    return ''.join(lines).encode('ascii'), ids


def _build_synthetic_rf6_pdb(*, same_cys=False, c_dist=1.82, c7_dist=1.78):
    lines = []
    serial = 1
    ids = {}

    def add(rec, tag, name, resn, ch, rseq, x, y, z, elem):
        nonlocal serial
        s = serial
        serial += 1
        ids[(tag, name)] = s
        lines.append(_atom_line(rec, s, name, resn, ch, rseq, x, y, z, elem))
        return s

    # Chain B: N-term CYS 2055 -- GLY 2056 ... GLY 1233 -- internal CYS 1234 -- GLY 1235
    add('ATOM  ', 'cys1', 'N', 'CYS', 'B', 2055, 0.0, 0.0, 0.0, 'N')
    add('ATOM  ', 'cys1', 'CA', 'CYS', 'B', 2055, 1.45, 0.0, 0.0, 'C')
    add('ATOM  ', 'cys1', 'C', 'CYS', 'B', 2055, 2.95, 0.0, 0.0, 'C')
    add('ATOM  ', 'cys1', 'O', 'CYS', 'B', 2055, 2.95, 1.23, 0.0, 'O')
    add('ATOM  ', 'cys1', 'CB', 'CYS', 'B', 2055, 1.45, -1.52, 0.0, 'C')
    add('ATOM  ', 'cys1', 'SG', 'CYS', 'B', 2055, 1.45, -3.32, 0.0, 'S')

    add('ATOM  ', 'b1_next', 'N', 'GLY', 'B', 2056, 4.28, 0.0, 0.0, 'N')
    add('ATOM  ', 'b1_next', 'CA', 'GLY', 'B', 2056, 5.73, 0.0, 0.0, 'C')
    add('ATOM  ', 'b1_next', 'C', 'GLY', 'B', 2056, 7.23, 0.0, 0.0, 'C')
    add('ATOM  ', 'b1_next', 'O', 'GLY', 'B', 2056, 7.23, 1.23, 0.0, 'O')

    # Break in coordinates before 1233 (same chain, >1.9 A away)
    add('ATOM  ', 'b2_prev', 'N', 'GLY', 'B', 1233, 20.0, 0.0, 0.0, 'N')
    add('ATOM  ', 'b2_prev', 'CA', 'GLY', 'B', 1233, 21.45, 0.0, 0.0, 'C')
    add('ATOM  ', 'b2_prev', 'C', 'GLY', 'B', 1233, 22.95, 0.0, 0.0, 'C')
    add('ATOM  ', 'b2_prev', 'O', 'GLY', 'B', 1233, 22.95, 1.23, 0.0, 'O')

    # RF6 B 2301 with valid internal bond lengths (1.35-1.50 A)
    x0 = 1.45 + c_dist
    rf6_coords = {
        'C': (x0, -3.32, 0.0),
        'C1': (x0 + 1.50, -3.32, 0.0),
        'C2': (x0 + 3.00, -3.32, 0.0),
        'N': (x0 + 3.70, -4.50, 0.0),
        'C3': (x0 + 5.05, -4.50, 0.0),
        'N2': (x0 + 5.75, -5.70, 0.0),
        'N1': (x0 + 5.75, -3.32, 0.0),
        'C5': (x0 + 3.70, -2.14, 0.0),
        'C4': (x0 + 5.05, -2.14, 0.0),
        'C6': (x0 + 5.75, -0.84, 0.0),
        'C7': (x0 + 7.25, -0.84, 0.0),
    }
    x_sg2, y_sg2 = x0 + 7.25 + c7_dist, -0.84

    add('ATOM  ', 'cys2', 'N', 'CYS', 'B', 1234, 24.28, 0.0, 0.0, 'N')
    add('ATOM  ', 'cys2', 'CA', 'CYS', 'B', 1234, 25.73, 0.0, 0.0, 'C')
    add('ATOM  ', 'cys2', 'C', 'CYS', 'B', 1234, 27.23, 0.0, 0.0, 'C')
    add('ATOM  ', 'cys2', 'O', 'CYS', 'B', 1234, 27.23, 1.23, 0.0, 'O')
    add('ATOM  ', 'cys2', 'CB', 'CYS', 'B', 1234, 25.73, -1.52, 0.0, 'C')
    add('ATOM  ', 'cys2', 'SG', 'CYS', 'B', 1234, x_sg2, y_sg2, 0.0, 'S')

    add('ATOM  ', 'b2_next', 'N', 'GLY', 'B', 1235, 28.56, 0.0, 0.0, 'N')
    add('ATOM  ', 'b2_next', 'CA', 'GLY', 'B', 1235, 30.01, 0.0, 0.0, 'C')
    add('ATOM  ', 'b2_next', 'C', 'GLY', 'B', 1235, 31.51, 0.0, 0.0, 'C')
    add('ATOM  ', 'b2_next', 'O', 'GLY', 'B', 1235, 31.51, 1.23, 0.0, 'O')
    lines.append('TER\n')

    ccd = _stub_rf6_ccd()
    for name, (x, y, z) in rf6_coords.items():
        add('HETATM', 'rf6', name, 'RF6', 'B', 2301, x, y, z, ccd['heavy'][name])

    conects = [(ids[('rf6', a)], ids[('rf6', b)]) for a, b in ccd['bonds']]
    conects.append((ids[('cys1', 'SG')], ids[('rf6', 'C')]))
    if same_cys:
        conects.append((ids[('cys1', 'SG')], ids[('rf6', 'C7')]))
    else:
        conects.append((ids[('cys2', 'SG')], ids[('rf6', 'C7')]))
    for a, b in conects:
        lines.append(f'CONECT{a:5}{b:5}\n')
    lines.append('END\n')
    return ''.join(lines).encode('ascii'), ids


def _stub_patches():
    ccd_map = {'JWG': _stub_jwg_ccd(), 'RF6': _stub_rf6_ccd()}
    return (
        patch.object(xl, 'ccd_linker', side_effect=lambda root, name: ccd_map[name]),
        patch.object(xl, '_reserved_resnames', side_effect=lambda used: set(used)),
        patch.object(xl, '_build_jwg_template', side_effect=_stub_build_jwg),
        patch.object(xl, '_build_rf6_template', side_effect=_stub_build_rf6),
        patch.object(xl, '_build_cys_template', side_effect=_stub_build_cys),
        patch.object(xl, '_build_lys_template', side_effect=_stub_build_lys),
    )


class CrosslinkUnitTests(unittest.TestCase):
    def test_noop_when_no_supported_linker_present(self):
        pdb = (
            _atom_line('ATOM  ', 1, 'N', 'ALA', 'A', 1, 0.0, 0.0, 0.0, 'N')
            + _atom_line('ATOM  ', 2, 'CA', 'ALA', 'A', 1, 1.45, 0.0, 0.0, 'C')
            + 'END\n'
        ).encode('ascii')
        view, templates, decisions = xl.assemble(pdb, None)
        self.assertEqual(view, pdb)
        self.assertEqual(templates, {})
        self.assertEqual(decisions, [])

    def test_checked_assembly_blocks_neutralization_of_explicit_lys_charge(self):
        p1, p2, p3, p4, p5, p6 = _stub_patches()
        with p1, p2, p3, p4, p5, p6:
            with self.assertRaisesRegex(ValueError, 'explicit charge'):
                xl.assemble_checked(_build_synthetic_jwg_pdb()[0], Path('/unused'))
            _, _, accepted = xl.assemble_checked(_build_synthetic_jwg_pdb(nz_charge='  ')[0], Path('/unused'))
            self.assertEqual(len(accepted), 1)

    def test_assemble_jwg_preserves_separate_monomers_and_reorders_o3_o4(self):
        pdb, ids = _build_synthetic_jwg_pdb(swap_o3_o4=True)
        p1, p2, p3, p4, p5, p6 = _stub_patches()
        with p1, p2, p3, p4, p5, p6:
            view, templates, decisions = xl.assemble(pdb, Path('/unused'))
        self.assertEqual(len(decisions), 1)
        dec = decisions[0]
        self.assertEqual(dec['policy'], xl.POLICY)
        self.assertEqual(dec['linker']['resname'], 'JWG')
        self.assertEqual(len(dec['partners']), 2)
        self.assertEqual({p['resname'] for p in dec['partners']}, {'CYS', 'LYS'})
        # Each protein residue and linker gets its own template code.
        tags = {dec['linker']['tag'], *(p['tag'] for p in dec['partners'])}
        self.assertEqual(len(tags), 3)
        self.assertEqual(set(templates), tags)
        # Stock LYS NZ 1+ is recorded without mutating formal charge to +1.
        lys_dec = next(p for p in dec['partners'] if p['resname'] == 'LYS')
        self.assertEqual(lys_dec['formal'], {})
        self.assertEqual(lys_dec['source_charge_annotations'], {'NZ': '1+'})
        # O3 precedes O4 in the emitted Meeko view despite swapped input order.
        view_lines = view.decode('ascii').splitlines()
        jwg_tag = dec['linker']['tag']
        jwg_names = [l[12:16].strip() for l in view_lines if l.startswith('HETATM') and l[17:20] == jwg_tag]
        self.assertLess(jwg_names.index('O3'), jwg_names.index('O4'))

    def test_assemble_rf6_handles_nterm_and_internal_cys(self):
        pdb, ids = _build_synthetic_rf6_pdb()
        p1, p2, p3, p4, p5, p6 = _stub_patches()
        with p1, p2, p3, p4, p5, p6:
            view, templates, decisions = xl.assemble(pdb, Path('/unused'))
        self.assertEqual(len(decisions), 1)
        dec = decisions[0]
        self.assertEqual(dec['linker']['resname'], 'RF6')
        terminals = {p['site']: p['terminal'] for p in dec['partners']}
        self.assertEqual(terminals, {'CYS B2055 ': 'nterm', 'CYS B1234 ': 'internal'})
        tags = {dec['linker']['tag'], *(p['tag'] for p in dec['partners'])}
        self.assertEqual(len(tags), 3)
        self.assertEqual(set(templates), tags)

    def test_rejects_conflicting_hydrogens_charges_and_links(self):
        cases = [
            ('observed HG on CYS', _build_synthetic_jwg_pdb(add_cys_hg=True)[0], 'HG'),
            ('excess HZ on LYS NZ', _build_synthetic_jwg_pdb(lys_hz_count=2)[0], 'excess observed hydrogens'),
            ('excess H1/H2 on JWG C5', _build_synthetic_jwg_pdb(add_jwg_both_c5_h=True)[0], 'excess observed hydrogen'),
            ('unexpected charge on JWG O4', _build_synthetic_jwg_pdb(jwg_o4_charge='1-')[0], 'charge'),
            ('unexpected charge on LYS NZ', _build_synthetic_jwg_pdb(nz_charge='2+')[0], 'formal charge'),
            ('missing LYS CONECT', _build_synthetic_jwg_pdb(drop_lys_conect=True)[0], 'two-point CONECTs'),
            ('bad C5-SG distance', _build_synthetic_jwg_pdb(c5_dist=2.40)[0], 'bond length'),
            ('bad C1-NZ distance', _build_synthetic_jwg_pdb(c1_dist=1.80)[0], 'bond length'),
            ('extra LINK record', _build_synthetic_jwg_pdb(extra_header='LINK  dummy\n')[0], 'metadata'),
            ('RF6 linked twice to same CYS', _build_synthetic_rf6_pdb(same_cys=True)[0], 'unexpected external CONECT on SG'),
            ('RF6 bad SG-C distance', _build_synthetic_rf6_pdb(c_dist=2.50)[0], 'bond length'),
        ]
        for label, pdb, pattern in cases:
            with self.subTest(label=label):
                p1, p2, p3, p4, p5, p6 = _stub_patches()
                with p1, p2, p3, p4, p5, p6:
                    with self.assertRaisesRegex(ValueError, pattern):
                        xl.assemble(pdb, Path('/unused'))

    def test_validate_accepts_exact_export_and_rejects_mutations(self):
        pdb, ids = _build_synthetic_jwg_pdb()
        p1, p2, p3, p4, p5, p6 = _stub_patches()
        with p1, p2, p3, p4, p5, p6:
            _, _, decisions = xl.assemble(pdb, Path('/unused'))

        dec = decisions[0]
        serial_map = {s: s for s in ids.values()}
        bonds = {}
        metadata = {s: (0, 0) for s in ids.values()}
        parents = {}
        next_h = 1000

        def add_monomer(rec):
            nonlocal next_h
            for a, b, order in rec['orders']:
                bonds[xl.edge(rec['serials'][a], rec['serials'][b])] = (order, False)
            for p_name in rec['polar']:
                parents[next_h] = rec['serials'][p_name]
                metadata[next_h] = (0, 0)
                next_h += 1

        add_monomer(dec['linker'])
        for partner in dec['partners']:
            add_monomer(partner)
            if partner['prev_c_serial'] is not None:
                bonds[xl.edge(partner['serials']['N'], partner['prev_c_serial'])] = ('single', False)
            if partner['next_n_serial'] is not None:
                bonds[xl.edge(partner['serials']['C'], partner['next_n_serial'])] = ('single', False)
        for lk in dec['links']:
            bonds[xl.edge(lk['partner_serial'], lk['linker_serial'])] = ('single', False)

        # Exact graph passes.
        xl.validate(decisions, serial_map, bonds, metadata, parents)

        # Swapping C7=O3 and C7-O4 bond orders fails.
        bad_bonds = dict(bonds)
        bad_bonds[xl.edge(ids[('jwg', 'C7')], ids[('jwg', 'O3')])] = ('single', False)
        bad_bonds[xl.edge(ids[('jwg', 'C7')], ids[('jwg', 'O4')])] = ('double', False)
        with self.assertRaisesRegex(ValueError, 'internal heavy bond mismatch'):
            xl.validate(decisions, serial_map, bad_bonds, metadata, parents)

        # Dropping a peptide neighbor bond fails.
        bad_pep = dict(bonds)
        del bad_pep[xl.edge(ids[('cys', 'N')], ids[('a_prev', 'C')])]
        with self.assertRaisesRegex(ValueError, 'external heavy bond mismatch'):
            xl.validate(decisions, serial_map, bad_pep, metadata, parents)

        # Dropping a crosslink edge fails.
        bad_xl = dict(bonds)
        del bad_xl[xl.edge(ids[('lys', 'NZ')], ids[('jwg', 'C1')])]
        with self.assertRaisesRegex(ValueError, 'external heavy bond mismatch'):
            xl.validate(decisions, serial_map, bad_xl, metadata, parents)

        # Unexpected formal charge on LYS NZ fails.
        bad_meta = dict(metadata)
        bad_meta[ids[('lys', 'NZ')]] = (1, 0)
        with self.assertRaisesRegex(ValueError, 'formal charge mismatch'):
            xl.validate(decisions, serial_map, bonds, bad_meta, parents)

        # Missing polar H on JWG O4 fails.
        bad_parents = {h: p for h, p in parents.items() if p != ids[('jwg', 'O4')]}
        with self.assertRaisesRegex(ValueError, 'polar hydrogen'):
            xl.validate(decisions, serial_map, bonds, metadata, bad_parents)


def _strict_meeko_export(view_bytes, extra_templates, scoped_padders, ccd_root):
    from meeko import chemtempgen

    pi.load_backend()
    templates = pi.ResidueChemTemplates.create_from_defaults()
    for key, padder in scoped_padders.items():
        if key in templates.padders:
            raise ValueError(f'scoped padder collides with stock padder: {key}')
        templates.padders[key] = padder
    for name, tpl in extra_templates.items():
        if name in templates.residue_templates or name in templates.ambiguous:
            raise ValueError(f'reserved template name: {name}')
        templates.residue_templates[name] = tpl

    def local_ccd(component, **kwargs):
        return str(ccd_root / 'ccd' / f'{component}.cif')

    with patch.object(chemtempgen, 'fetch_from_pdb', local_ccd):
        poly = pi.Polymer.from_pdb_string(
            view_bytes.decode('ascii'),
            templates,
            pi.MoleculePreparation(rigid_macrocycles=True),
            allow_bad_res=False,
        )
    monomers = poly.get_valid_monomers()
    if len(monomers) != len(poly.monomers):
        raise ValueError('strict Meeko rejected one or more monomers')
    output, flexible = pi.PDBQTWriterLegacy.write_from_polymer(poly)
    if flexible:
        raise ValueError('unexpected flexible residue')

    chem = pi.Chem
    offsets, mol = {}, chem.Mol()
    for key, m in monomers.items():
        offsets[key] = mol.GetNumAtoms()
        mol = chem.CombineMols(mol, m.rdkit_mol)
    editable = chem.RWMol(mol)
    for (first, second), pairs in poly.bonds.items():
        for raw_a, raw_b in pairs:
            a = monomers[first].mapidx_from_raw[raw_a]
            b = monomers[second].mapidx_from_raw[raw_b]
            editable.AddBond(offsets[first] + a, offsets[second] + b, chem.BondType.SINGLE)
    serial_of = {}
    for key, m in monomers.items():
        for idx, atom in enumerate(m.molsetup.atoms):
            if atom.is_ignore:
                continue
            local_idx = m.molsetup_mapidx[idx]
            serial_of[offsets[key] + local_idx] = len(serial_of) + 1
    bonds, parents = pi.graph_from(editable, serial_of)
    metadata = {
        s: (editable.GetAtomWithIdx(i).GetFormalCharge(), editable.GetAtomWithIdx(i).GetIsotope())
        for i, s in serial_of.items()
    }
    return output, bonds, parents, metadata, poly


@unittest.skipUnless(_HAS_CHEM and _PB2_ROOT is not None, 'requires pinned chem-venv and clean PB2 snapshot')
class CrosslinkLiveMeekoTests(unittest.TestCase):
    def test_padders_are_uniquely_scoped(self):
        pi.load_backend()
        stock = set(pi.ResidueChemTemplates.create_from_defaults().padders)
        scoped = xl.padders()
        self.assertTrue(scoped)
        self.assertEqual(stock & set(scoped), set())
        for key, padder in scoped.items():
            self.assertTrue(key.startswith('xlink_'))
            self.assertIsInstance(padder, pi.Polymer.from_pdb_string.__globals__['ResiduePadder'])

    def test_ccd_linker_verifies_pinned_jwg_and_rf6_and_rejects_tampered_hash(self):
        ccd_root = _PB2_ROOT / 'resources'
        jwg = xl.ccd_linker(ccd_root, 'JWG')
        rf6 = xl.ccd_linker(ccd_root, 'RF6')
        self.assertEqual(len(jwg['heavy']), 12)
        self.assertNotIn('O5', jwg['heavy'])
        self.assertEqual(len(rf6['heavy']), 11)

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            (troot / 'ccd').mkdir()
            (troot / 'ccd/RF6.cif').write_bytes((ccd_root / 'ccd/RF6.cif').read_bytes())
            (troot / 'ccd.json').write_text(json.dumps({'RF6': {'name': 'RF6', 'sha256': '0' * 64}}))
            with self.assertRaisesRegex(ValueError, 'sha256'):
                xl.ccd_linker(troot, 'RF6')

    def test_8c3n_adp_full_strict_meeko_and_validate(self):
        from fdprep_cli import heavy_atom_map
        from fdprep_names import normalize
        from fdprep_policy import filter_pdb

        ccd_root = _PB2_ROOT / 'resources'
        raw = (_PB2_ROOT / 'source/inputs/8C3N_ADP/8C3N_ADP_protein.pdb').read_bytes()
        selected, _ = filter_pdb(raw, 'standard', [], drop_orphan_h=True)
        norm, _, _ = normalize(selected)

        view, templates, decisions = xl.assemble(norm, ccd_root)
        self.assertEqual(len(decisions), 1)
        out, bonds, parents, metadata, poly = _strict_meeko_export(view, templates, xl.padders(), ccd_root)
        serial_map, _ = heavy_atom_map(norm, out, metadata)
        xl.validate(decisions, serial_map, bonds, metadata, parents)

        self.assertEqual(len(poly.monomers), 244)
        self.assertEqual(len(poly.get_valid_monomers()), 244)
        # Verify N-terminal CYS B2055 and internal CYS B1234 remained distinct monomers.
        dec = decisions[0]
        self.assertEqual({p['site']: p['terminal'] for p in dec['partners']},
                         {'CYS B2055 ': 'nterm', 'CYS B1234 ': 'internal'})

    def test_7ztl_bcn_clean_slice_strict_meeko_with_tpo_and_swapped_o3_o4(self):
        """Exercise clean 7ZTL_BCN coordinates for JWG, CYS A339, LYS B85, and TPO A288."""
        from fdprep_cli import heavy_atom_map

        ccd_root = _PB2_ROOT / 'resources'
        raw_lines = (_PB2_ROOT / 'source/inputs/7ZTL_BCN/7ZTL_BCN_protein.pdb').read_text().splitlines(True)
        # Extract contiguous tripeptide slices around TPO A288, CYS A339, LYS B85 plus JWG B101.
        keep_sites = {
            'THR A 287 ', 'TPO A 288 ', 'LEU A 289 ',
            'TYR A 338 ', 'CYS A 339 ', 'GLY A 340 ',  # ARG A340 has missing sidechain in raw PDB
            'GLU B  84 ', 'LYS B  85 ', 'ALA B  86 ',
            'JWG B 101 ',
        }
        # For ARG A340 and GLU B86 (missing sidechain atoms in raw PDB), keep only backbone GLY-like atoms
        # by relabeling them to GLY in this minimal tripeptide slice, while keeping TPO/CYS/LYS/JWG 100% verbatim.
        slice_lines = []
        kept_serials = set()
        for line in raw_lines:
            if line.startswith(('ATOM  ', 'HETATM')):
                site = line[17:27]
                aname = line[12:16].strip()
                if site in {'THR A 287 ', 'TPO A 288 ', 'LEU A 289 ', 'TYR A 338 ', 'CYS A 339 ',
                            'GLU B  84 ', 'LYS B  85 ', 'JWG B 101 '}:
                    slice_lines.append(line)
                    kept_serials.add(int(line[6:11]))
                elif site in {'ARG A 340 ', 'GLU B  86 '} and aname in ('N', 'CA', 'C', 'O'):
                    slice_lines.append(line[:17] + 'GLY' + line[20:])
                    kept_serials.add(int(line[6:11]))
            elif line.startswith('CONECT'):
                ids = [int(line[i:i + 5]) for i in range(6, len(line.rstrip()), 5) if line[i:i + 5].strip()]
                if all(i in kept_serials for i in ids):
                    slice_lines.append(line)
        # Insert TER between disconnected tripeptide fragments.
        final_lines = []
        prev_site = None
        breaks = {('LEU A 289 ', 'TYR A 338 '), ('GLY A 340 ', 'GLU B  84 '), ('GLY B  86 ', 'JWG B 101 ')}
        for line in slice_lines:
            if line.startswith(('ATOM  ', 'HETATM')):
                cur = line[17:27]
                if prev_site is not None and (prev_site, cur) in breaks:
                    final_lines.append('TER\n')
                prev_site = cur
            final_lines.append(line)
        final_lines.append('END\n')
        slice_bytes = ''.join(final_lines).encode('ascii')

        view, templates, decisions = xl.assemble(slice_bytes, ccd_root)
        out, bonds, parents, metadata, poly = _strict_meeko_export(view, templates, xl.padders(), ccd_root)
        serial_map, _ = heavy_atom_map(slice_bytes, out, metadata)
        xl.validate(decisions, serial_map, bonds, metadata, parents)
        self.assertEqual(poly.monomers['A:288'].residue_template_key, 'TPO')
        self.assertIn(('A:287', 'A:288'), poly.bonds)
        self.assertIn(('A:288', 'A:289'), poly.bonds)

        # Swapping JWG O3 and O4 line order in input must still pass exact bond/polar-H validation.
        swapped = list(final_lines)
        i_o3 = next(i for i, l in enumerate(swapped) if l.startswith('HETATM') and l[17:20] == 'JWG' and l[12:16].strip() == 'O3')
        i_o4 = next(i for i, l in enumerate(swapped) if l.startswith('HETATM') and l[17:20] == 'JWG' and l[12:16].strip() == 'O4')
        swapped[i_o3], swapped[i_o4] = swapped[i_o4], swapped[i_o3]
        swapped_bytes = ''.join(swapped).encode('ascii')
        view2, tpl2, dec2 = xl.assemble(swapped_bytes, ccd_root)
        out2, bonds2, parents2, meta2, _ = _strict_meeko_export(view2, tpl2, xl.padders(), ccd_root)
        smap2, _ = heavy_atom_map(swapped_bytes, out2, meta2)
        xl.validate(dec2, smap2, bonds2, meta2, parents2)

    @unittest.skipUnless(_FIXER_PY.is_file(), 'requires OpenMM/PDBFixer repair python')
    def test_7ztl_bcn_full_repaired_strict_meeko_and_validate(self):
        from fdprep_cli import _ions, heavy_atom_map
        from fdprep_names import normalize
        from fdprep_policy import filter_pdb

        ccd_root = _PB2_ROOT / 'resources'
        raw = (_PB2_ROOT / 'source/inputs/7ZTL_BCN/7ZTL_BCN_protein.pdb').read_bytes()
        selected, _ = filter_pdb(raw, 'standard', [], drop_orphan_h=True)
        norm, _, _ = normalize(selected)
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            (tpath / 'in.pdb').write_bytes(norm)
            subprocess.run(
                [str(_FIXER_PY), str(Path(__file__).resolve().parents[1] / 'fdprep_model.py'),
                 str(tpath / 'in.pdb'), str(tpath / 'out.pdb'), '--free-thiol'],
                check=True,
                capture_output=True,
            )
            modeled = (tpath / 'out.pdb').read_bytes()
        poly_in, ions = _ions(modeled, enabled=True)
        self.assertEqual(len(ions), 1)
        view, templates, decisions = xl.assemble(poly_in, ccd_root)
        out, bonds, parents, metadata, poly = _strict_meeko_export(view, templates, xl.padders(), ccd_root)
        serial_map, _ = heavy_atom_map(poly_in, out, metadata)
        xl.validate(decisions, serial_map, bonds, metadata, parents)
        self.assertEqual(len(poly.monomers), 286)
        self.assertEqual(poly.monomers['A:288'].residue_template_key, 'TPO')

    def test_live_negative_controls_and_noop_on_non_crosslink_pb2(self):
        ccd_root = _PB2_ROOT / 'resources'
        # Non-crosslink PB2 receptor is a strict no-op.
        other = (_PB2_ROOT / 'source/inputs/6Z4N_Q7B/6Z4N_Q7B_protein.pdb').read_bytes()
        v, t, d = xl.assemble(other, ccd_root)
        self.assertEqual(v, other)
        self.assertEqual(t, {})
        self.assertEqual(d, [])

        # Adding observed HG to CYS B2055 SG in 8C3N_ADP must reject without removing H.
        lines8 = (_PB2_ROOT / 'source/inputs/8C3N_ADP/8C3N_ADP_protein.pdb').read_text().splitlines(True)
        idx_sg = next(i for i, l in enumerate(lines8) if l.startswith('ATOM  ') and l[17:27] == 'CYS B2055 ' and l[12:16].strip() == 'SG')
        sg_x, sg_y, sg_z = pi.xyz(lines8[idx_sg])
        lines8.insert(idx_sg + 1, _atom_line('ATOM  ', 9999, 'HG', 'CYS', 'B', 2055, sg_x + 1.0, sg_y, sg_z, 'H'))
        with self.assertRaisesRegex(ValueError, 'HG'):
            xl.assemble(''.join(lines8).encode('ascii'), ccd_root)


if __name__ == '__main__':
    unittest.main()
