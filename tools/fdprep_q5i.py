"""Pinned experimental 7Q5I_I0F two-branch receptor model (CYS A783 -- BME A905 + LLP A680).

In 7Q5I, CYS A783 SG and BME A905 S2 are 2.251 A apart with NO _struct_conn
disulfide record in 7Q5I.cif and NO SG--S2 CONECT in the raw PDB, while
CYS A783 HG has occupancy 0.00 and BME A905 HS2 has occupancy 1.00.
Because the covalent state is ambiguous, this module NEVER guesses silently; it
requires an explicit branch selection:
- 'disulfide': explicit covalent CYS A783 SG -- BME A905 S2 single bond (mixed
  disulfide hypothesis; HG and HS2 excluded only in the Meeko parser view).
- 'thiol': explicit non-bonded reduced thiol hypothesis (CYS A783 retains HG,
  BME A905 retains HS2 and HO1, zero SG--S2 covalent bond, short 2.251 A S...S
  contact explicitly disclosed).

Also validates LLP A680 and CO3 A902/A903/A904 against pinned local CCDs,
resolves the 1.389 A clash of zero-occupancy HIS A459 HD1 against unit-occupancy
backbone VAL A455 H (explicit HIE hypothesis), and rotates only zero-occupancy
hydroxyl hydrogens in < 1.60 A H--H pairs. Never alters any positive-occupancy
source hydrogen or heavy coordinate.
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import meeko_offline as pi

POLICY = 'pb2-7q5i-cys783-bme905-v1'
SOURCE = '24a742568ecd51318664cbf6112cfd900148a01c436791e458cf4daa7f529692'
HEADER = 'a5357a3c280c5db46301102ded7829ffd78c3687f36bf85938fb3bfe7baf24fb'
CCD = {
    'BME': '1d3a30c958cc58f73a0e17b7d705251209d404decfdb830e3239fb7fc56fb294',
    'LLP': '3e414b697f7ed70d6f1e2e82563c9c7983e0112c40beffb6fc1d5cb2e74b83a0',
    'CO3': '4e3fc088657d04922e683aef8197a51b3cb2cd827a27370b05cee6142fbd0d60',
}
BRANCHES = ('disulfide', 'thiol')

CYS783_SITE = 'CYS A 783 '
BME905_SITE = 'BME A 905 '
LLP680_SITE = 'LLP A 680 '
HIS459_SITE = 'HIS A 459 '
CO3_SITES = ('CO3 A 902 ', 'CO3 A 903 ', 'CO3 A 904 ')

CYS783_SG_SERIAL = 12251
CYS783_HG_SERIAL = 12256
BME905_S2_SERIAL = 13151
BME905_HO1_SERIAL = 13156
BME905_HS2_SERIAL = 13157
HIS459_HD1_SERIAL = 6948


def _check(condition, message):
    if not condition:
        raise ValueError('7Q5I: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(len(data) <= 2_000_000 and pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data


def _read_cif_header(path, digest):
    import gemmi
    raw = _pinned(path, digest).decode('utf-8')
    lines = raw.splitlines()
    while lines and lines[-1].strip() in ('', '#', 'loop_'):
        lines.pop()
    return gemmi.cif.read_string('\n'.join(lines) + '\n').sole_block()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _coords(x):
    return ''.join(f'{v:8.3f}' for v in x)


def _unit(v):
    import numpy as np
    n = float(np.linalg.norm(v))
    _check(n > 1e-8, 'degenerate vector')
    return v / n


def _angle_deg(a, b, c):
    import numpy as np
    return float(np.degrees(np.arccos(np.clip(float(_unit(a - b) @ _unit(c - b)), -1.0, 1.0))))


def _dihedral_deg(a, b, c, d):
    import numpy as np
    b0, b1, b2 = -(b - a), c - b, d - c
    b1 = _unit(b1)
    v = b0 - float(b0 @ b1) * b1
    w = b2 - float(b2 @ b1) * b1
    return float(np.degrees(np.arctan2(float(np.cross(b1, v) @ w), float(v @ w))))


def _ccd_graph(root, name, *, drop_oxt=False):
    import gemmi
    root = Path(root)
    index_path = root / 'ccd.json'
    cif_path = root / 'ccd' / f'{name}.cif'
    _check(index_path.is_file() and cif_path.is_file(), f'missing local CCD files for {name}')
    raw = _pinned(cif_path, CCD[name])
    entry = json.loads(index_path.read_text(encoding='utf-8')).get(name)
    _check(isinstance(entry, dict) and entry.get('sha256') == CCD[name], f'ccd.json mismatch for {name}')
    block = gemmi.cif.read_string(raw.decode('utf-8')).sole_block()
    _check(gemmi.cif.as_string(block.find_value('_chem_comp.id') or '') == name, f'CCD id mismatch: {name}')
    heavy, hydrogens = {}, set()
    for row in block.find('_chem_comp_atom.', ['atom_id', 'type_symbol']):
        aid, sym = gemmi.cif.as_string(row[0]), gemmi.cif.as_string(row[1]).upper()
        if drop_oxt and aid == 'OXT':
            continue
        if sym == 'H':
            hydrogens.add(aid)
        else:
            heavy[aid] = sym
    order_map = {'SING': 'single', 'DOUB': 'double', 'TRIP': 'triple'}
    heavy_bonds, h_parent = {}, {}
    for row in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order', 'pdbx_aromatic_flag']):
        a, b = gemmi.cif.as_string(row[0]), gemmi.cif.as_string(row[1])
        if a in heavy and b in heavy:
            order = 'aromatic' if gemmi.cif.as_string(row[3]) == 'Y' else order_map[gemmi.cif.as_string(row[2])]
            heavy_bonds[tuple(sorted((a, b)))] = order
        elif (a in heavy) != (b in heavy):
            ha, pa = (a, b) if a in hydrogens else (b, a)
            if pa in heavy:
                h_parent[ha] = pa
    return dict(heavy=heavy, bonds=heavy_bonds, h_parent=h_parent)


def _scoped_disulfide_padders():
    from rdkit import Chem
    from meeko.polymer import NoAtomMapWarning, ResiduePadder, rdkit_logger, react_and_map

    class ScopedDisulfidePadder(ResiduePadder):
        def __call__(
            self,
            target_mol,
            adjacent_mol=None,
            target_required_atom_index=None,
            adjacent_required_atom_index=None,
        ):
            _check(adjacent_mol is not None and target_required_atom_index is not None
                   and adjacent_required_atom_index is not None, 'scoped disulfide padder requires explicit indices')
            hits = [
                h for h in adjacent_mol.GetSubstructMatches(self.adjacent_smartsmol)
                if adjacent_required_atom_index in h
            ]
            _check(len(hits) == 1, f'expected 1 disulfide adjacent match, got {len(hits)}')
            hit = hits[0]
            filtr = NoAtomMapWarning()
            rdkit_logger.addFilter(filtr)
            try:
                outcomes = react_and_map((target_mol,), self.rxn)
            finally:
                rdkit_logger.removeFilter(filtr)
            _check(len(outcomes) == 1, f'expected 1 disulfide padding outcome, got {len(outcomes)}')
            padded_mol, idxmap = outcomes[0]
            mapidx = idxmap['atom_idx']
            padding_heavy = [
                i for i, j in enumerate(mapidx)
                if j is None and padded_mol.GetAtomWithIdx(i).GetAtomicNum() != 1
            ]
            adj_coords = adjacent_mol.GetConformer().GetPositions()
            for atom in self.adjacent_smartsmol.GetAtoms():
                if not atom.HasProp('molAtomMapNumber'):
                    continue
                j = atom.GetIntProp('molAtomMapNumber')
                k = idxmap['new_atom_label'].index(j)
                l = self.adjacent_smartsmol_mapidx[j]
                padded_mol.GetConformer().SetAtomPosition(k, adj_coords[hit[l]])
            padded_mol.UpdatePropertyCache()
            Chem.SanitizeMol(padded_mol)
            return Chem.AddHs(padded_mol, onlyOnAtoms=padding_heavy, addCoords=True), mapidx

    return {
        'q5i_cys_bme_sg': ScopedDisulfidePadder('[C:1][S&h1:2]>>[C:1][S:2][S:11][C:12]', '[S&h1:11][C:12]', auto_blunt=False),
        'q5i_cys_bme_s2': ScopedDisulfidePadder('[C:1][S&h1:2]>>[C:1][S:2][S:11][C:12]', '[S&h1:11][C:12]', auto_blunt=False),
    }


def _disulfide_templates(bme_ccd):
    from meeko.polymer import ResidueTemplate
    xc8 = ResidueTemplate(
        'C(=O)C([H])(N[H])C([H])([H])S',
        {0: 'C-term', 4: 'N-term', 9: 'q5i_cys_bme_sg'},
        'C O CA HA N H CB HB2 HB3 SG'.split(),
    )
    xbm = ResidueTemplate(
        'O([H])C([H])([H])C([H])([H])S',
        {8: 'q5i_cys_bme_s2'},
        'O1 HO1 C1 H11 H12 C2 H21 H22 S2'.split(),
    )
    actual_bme = {xbm.atom_names[a.GetIdx()]: a.GetSymbol() for a in xbm.mol.GetAtoms() if a.GetAtomicNum() != 1}
    _check(actual_bme == bme_ccd['heavy'], 'XBM disulfide template disagrees with BME CCD')
    return {'XC8': xc8, 'XBM': xbm}


def prepare(data, header_path, branch, ccd_root):
    """Audit raw 7Q5I, mmCIF header, and CCDs; build branch-specific Meeko view without editing source."""
    _check(pi.sha256(data) == SOURCE and branch in BRANCHES, 'unverified source or branch')
    import gemmi
    import numpy as np

    ccd_graphs = {
        'BME': _ccd_graph(ccd_root, 'BME'),
        'LLP': _ccd_graph(ccd_root, 'LLP', drop_oxt=True),
        'CO3': _ccd_graph(ccd_root, 'CO3'),
    }
    _check(len(ccd_graphs['BME']['heavy']) == 4 and len(ccd_graphs['LLP']['heavy']) == 24
           and len(ccd_graphs['CO3']['heavy']) == 4, 'unexpected CCD heavy cardinality')

    block = _read_cif_header(header_path, HEADER)
    conns = [
        [gemmi.cif.as_string(x) for x in row]
        for row in block.find(
            '_struct_conn.',
            ['id', 'conn_type_id', 'ptnr1_auth_asym_id', 'ptnr1_auth_seq_id', 'ptnr1_auth_comp_id', 'ptnr1_label_atom_id',
             'ptnr2_auth_asym_id', 'ptnr2_auth_seq_id', 'ptnr2_auth_comp_id', 'ptnr2_label_atom_id', 'pdbx_dist_value'],
        )
    ]
    _check(len(conns) == 2 and {c[0] for c in conns} == {'covale1', 'covale2'},
           f'unexpected _struct_conn entries in 7Q5I.cif: {[c[0] for c in conns]}')
    _check(not any('BME' in c or '783' in c for c in conns),
           'header unexpectedly declares a CYS 783 -- BME 905 link')

    lines = data.decode('ascii').splitlines(True)
    atoms = _atoms(data.decode('ascii'))
    edges = {
        (int(l[6:11]), int(l[k:k + 5]))
        for l in lines if l.startswith('CONECT')
        for k in range(11, len(l.rstrip('\r\n')), 5) if l[k:k + 5].strip()
    }
    _check((CYS783_SG_SERIAL, BME905_S2_SERIAL) not in edges and (BME905_S2_SERIAL, CYS783_SG_SERIAL) not in edges,
           'unexpected raw CONECT between CYS A783 SG and BME A905 S2')

    # Audit CYS A783 and BME A905 geometry and occupancies.
    cys_map = {l[12:16].strip(): s for s, l in atoms.items() if l[17:27] == CYS783_SITE}
    bme_map = {l[12:16].strip(): s for s, l in atoms.items() if l[17:27] == BME905_SITE}
    _check(cys_map.get('SG') == CYS783_SG_SERIAL and cys_map.get('HG') == CYS783_HG_SERIAL
           and bme_map.get('S2') == BME905_S2_SERIAL and bme_map.get('HS2') == BME905_HS2_SERIAL
           and bme_map.get('HO1') == BME905_HO1_SERIAL, 'unexpected CYS A783 or BME A905 serials')
    hg_occ = float(atoms[CYS783_HG_SERIAL][54:60])
    hs2_occ = float(atoms[BME905_HS2_SERIAL][54:60])
    ho1_occ = float(atoms[BME905_HO1_SERIAL][54:60])
    _check(hg_occ == 0.0 and hs2_occ == 1.0 and ho1_occ == 0.0, 'unexpected CYS/BME thiol/hydroxyl occupancies')

    cb = np.array(pi.xyz(atoms[cys_map['CB']]))
    sg = np.array(pi.xyz(atoms[CYS783_SG_SERIAL]))
    s2 = np.array(pi.xyz(atoms[BME905_S2_SERIAL]))
    c2 = np.array(pi.xyz(atoms[bme_map['C2']]))
    d_ss = float(np.linalg.norm(sg - s2))
    ang_cb_sg_s2 = _angle_deg(cb, sg, s2)
    ang_sg_s2_c2 = _angle_deg(sg, s2, c2)
    dih_ss = _dihedral_deg(cb, sg, s2, c2)
    _check(2.24 < d_ss < 2.26, f'unexpected SG--S2 distance: {d_ss:.4f} A')

    # Verify BME internal CONECTs match CCD BME (heavy + H) with zero external edges.
    bme_ids = set(bme_map.values())
    bme_rev = {s: n for n, s in bme_map.items()}
    exp_bme_edges = set(ccd_graphs['BME']['bonds']) | {tuple(sorted((h, p))) for h, p in ccd_graphs['BME']['h_parent'].items()}
    obs_bme_edges = {
        tuple(sorted((bme_rev[a], bme_rev[b])))
        for a, b in edges if a in bme_ids and b in bme_ids
    }
    _check(obs_bme_edges == exp_bme_edges and not any((a in bme_ids) != (b in bme_ids) for a, b in edges),
           'BME A905 CONECT graph mismatch')

    # Audit LLP A680 peptide geometry and Schiff base.
    llp_map = {l[12:16].strip(): s for s, l in atoms.items() if l[17:27] == LLP680_SITE}
    _check(set(ccd_graphs['LLP']['heavy']) < set(llp_map), 'incomplete LLP A680 heavy atoms')
    met679_c = next(s for s, l in atoms.items() if l[12:27] == ' C   MET A 679 ')
    phe681_n = next(s for s, l in atoms.items() if l[12:27] == ' N   PHE A 681 ')
    d_met_llp = math.dist(pi.xyz(atoms[met679_c]), pi.xyz(atoms[llp_map['N']]))
    d_llp_phe = math.dist(pi.xyz(atoms[llp_map['C']]), pi.xyz(atoms[phe681_n]))
    d_nz_c4 = math.dist(pi.xyz(atoms[llp_map['NZ']]), pi.xyz(atoms[llp_map["C4'"]]))
    _check(abs(d_met_llp - 1.341) < 0.005 and abs(d_llp_phe - 1.342) < 0.005 and 1.24 < d_nz_c4 < 1.34,
           'LLP A680 peptide or Schiff-base geometry mismatch')

    # Audit HIS A459 zero-occupancy HD1 clash with unit-occupancy backbone VAL A455 H.
    his459_hd1 = atoms.get(HIS459_HD1_SERIAL)
    val455_h = next(l for l in atoms.values() if l[12:27] == ' H   VAL A 455 ')
    _check(his459_hd1 is not None and his459_hd1[12:27] == ' HD1 HIS A 459 '
           and float(his459_hd1[54:60]) == 0.0 and float(val455_h[54:60]) == 1.0,
           'unexpected HIS A459 HD1 or VAL A455 H record')
    d_his459_clash = math.dist(pi.xyz(his459_hd1), pi.xyz(val455_h))
    _check(d_his459_clash < 1.45, f'expected HIS A459 HD1 clash, got {d_his459_clash:.4f} A')

    # Build branch-specific Meeko parser view (raw source remains untouched).
    bme_lines = [l for l in lines if l.startswith('HETATM') and l[17:27] == BME905_SITE]
    _check(len(bme_lines) == 10, f'expected 10 BME A905 atom lines, got {len(bme_lines)}')

    if branch == 'disulfide':
        drop_serials = {CYS783_HG_SERIAL, BME905_HS2_SERIAL, HIS459_HD1_SERIAL}
        templates = _disulfide_templates(ccd_graphs['BME'])
        scoped_padders = _scoped_disulfide_padders()
    else:
        drop_serials = bme_ids | {HIS459_HD1_SERIAL}
        templates = {}
        scoped_padders = {}

    view_lines = []
    for l in lines:
        if l.startswith(('ATOM  ', 'HETATM')):
            s = int(l[6:11])
            if s in drop_serials:
                continue
            if branch == 'disulfide':
                if l[17:27] == CYS783_SITE:
                    l = l[:17] + 'XC8' + l[20:]
                elif l[17:27] == BME905_SITE:
                    l = l[:17] + 'XBM' + l[20:]
        elif l.startswith('CONECT'):
            ids = [int(l[k:k + 5]) for k in range(6, len(l.rstrip('\r\n')), 5) if l[k:k + 5].strip()]
            if ids[0] in drop_serials:
                continue
            kept = [ids[0]] + [x for x in ids[1:] if x not in drop_serials]
            if len(kept) < 2:
                continue
            l = 'CONECT' + ''.join(f'{x:5d}' for x in kept) + '\n'
        view_lines.append(l)
    view = ''.join(view_lines).encode('ascii')

    variants = {'A:459': 'HIE'}
    record = dict(
        policy=POLICY,
        branch=branch,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        ccd=dict(CCD),
        view_sha256=pi.sha256(view),
        cys783_bme905_audit=dict(
            header_struct_conn_present=False,
            source_conect_present=False,
            SG_S2_distance_A=round(d_ss, 4),
            CB_SG_S2_deg=round(ang_cb_sg_s2, 2),
            SG_S2_C2_deg=round(ang_sg_s2_c2, 2),
            CB_SG_S2_C2_deg=round(dih_ss, 2),
            CYS783_HG_occupancy=hg_occ,
            BME905_HS2_occupancy=hs2_occ,
            BME905_HO1_occupancy=ho1_occ,
            branch_hypothesis=(
                'Covalent mixed disulfide CYS A783 SG -- BME A905 S2 (2.251 A); HG (occ=0) and HS2 (occ=1) excluded in model'
                if branch == 'disulfide' else
                'Non-bonded reduced thiols CYS A783 SH and BME A905 HS2; zero SG--S2 bond; 2.251 A S...S contact disclosed'
            ),
        ),
        llp_a680_audit=dict(
            MET679_C_to_LLP680_N_A=round(d_met_llp, 4),
            LLP680_C_to_PHE681_N_A=round(d_llp_phe, 4),
            NZ_to_C4prime_A=round(d_nz_c4, 4),
        ),
        his_a459_hypothesis=dict(
            site=HIS459_SITE,
            state='HIE',
            excluded_zero_occ_HD1_serial=HIS459_HD1_SERIAL,
            clash_to_VAL_A455_H_A=round(d_his459_clash, 4),
        ),
        limitations=(
            'Experimental receptor branch for ambiguous CYS A783 -- BME A905 (2.251 A, no header LINK/CONECT, '
            'HG occ=0, HS2 occ=1). Zero-occupancy riding H clashes resolved only on occ=0.00 atoms; '
            'not a crystallographic occupancy refit or pKa prediction.'
        ),
    )
    return view, templates, scoped_padders, variants, (None if branch == 'disulfide' else bme_lines), ccd_graphs, record


def _format_atom_name(name):
    return f' {name:<3}' if len(name) <= 3 else name[:4]


def restore_thiol(text, bonds, parents, metadata, bme_lines, ccd_graphs, record):
    """Parameterize free BME A905 independently with Meeko and append with ZERO SG--S2 bond."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    _check(record['branch'] == 'thiol' and bme_lines is not None, 'restore_thiol called outside thiol branch')
    bme_ccd = ccd_graphs['BME']
    by_name = {l[12:16].strip(): l for l in bme_lines}
    _check(set(bme_ccd['heavy']) <= set(by_name) and {'HO1', 'HS2'} <= set(by_name), 'incomplete BME A905 records')

    btypes = {'single': Chem.BondType.SINGLE, 'double': Chem.BondType.DOUBLE, 'triple': Chem.BondType.TRIPLE}
    rw = Chem.RWMol()
    idx = {}
    for name in sorted(bme_ccd['heavy']):
        idx[name] = rw.AddAtom(Chem.Atom(bme_ccd['heavy'][name]))
    for hname in sorted(bme_ccd['h_parent']):
        idx[hname] = rw.AddAtom(Chem.Atom('H'))
    for (a, b), order in sorted(bme_ccd['bonds'].items()):
        rw.AddBond(idx[a], idx[b], btypes[order])
    for hname, pname in sorted(bme_ccd['h_parent'].items()):
        rw.AddBond(idx[hname], idx[pname], Chem.BondType.SINGLE)

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for name, ai in idx.items():
        conf.SetAtomPosition(ai, Point3D(*pi.xyz(by_name[name])))
    mol.AddConformer(conf, assignId=True)

    setups = pi.MoleculePreparation(rigid_macrocycles=True).prepare(mol)
    _check(len(setups) == 1, 'expected single Meeko setup for free BME A905')
    setup = setups[0]
    info = {}
    for atom in setup.atoms:
        if atom.is_ignore:
            continue
        info[atom.index] = dict(ad_type=atom.atom_type, charge=float(atom.charge))

    lines = [text.rstrip('\n')]
    heavy_out = {}
    for name in sorted(bme_ccd['heavy']):
        s = len(metadata) + 1
        heavy_out[name] = s
        raw_l = by_name[name]
        ai = idx[name]
        _check(ai in info, f'BME heavy atom {name} dropped by Meeko')
        lines.append(
            f'HETATM{s:5d} {_format_atom_name(name)} {BME905_SITE}   '
            f'{raw_l[30:54]}  1.00  0.00    {info[ai]["charge"]:+6.3f} {info[ai]["ad_type"]:<2}'
        )
        metadata[s] = (0, 0)

    for hname, pname in (('HO1', 'O1'), ('HS2', 'S2')):
        ai = idx[hname]
        _check(ai in info and info[ai]['ad_type'] == 'HD', f'BME polar hydrogen {hname} missing or untyped')
        s = len(metadata) + 1
        raw_l = by_name[hname]
        lines.append(
            f'HETATM{s:5d} {_format_atom_name(hname)} {BME905_SITE}   '
            f'{raw_l[30:54]}  1.00  0.00    {info[ai]["charge"]:+6.3f} {info[ai]["ad_type"]:<2}'
        )
        metadata[s] = (0, 0)
        parents[s] = heavy_out[pname]
        bonds[tuple(sorted((s, heavy_out[pname])))] = ('single', False)

    for (a, b), order in sorted(bme_ccd['bonds'].items()):
        bonds[tuple(sorted((heavy_out[a], heavy_out[b])))] = (order, False)

    return '\n'.join(lines) + '\n', 4, 1


def resolve_zero_occ_hydroxyls(text, bonds, parents, raw_data, record):
    """Rotate ONLY zero-occupancy (occ=0.00) hydroxyl hydrogens in short (<1.60 A) H--H pairs."""
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    raw_zero_occ = {
        (l[17:27], l[12:16].strip())
        for l in raw_data.decode('ascii').splitlines()
        if l.startswith(('ATOM  ', 'HETATM')) and l[76:78].strip() == 'H' and float(l[54:60]) == 0.0
    }
    out = _atoms(text)
    ids = list(out)
    xyz = np.array([pi.xyz(out[s]) for s in ids])
    tree = cKDTree(xyz.copy())
    moves = []
    for i, j in sorted(tree.query_pairs(1.60)):
        if (ids[i] not in parents or ids[j] not in parents
                or parents[ids[i]] == parents[ids[j]] or math.dist(xyz[i], xyz[j]) >= 1.60):
            continue
        candidates = [
            k for k in (i, j)
            if out[parents[ids[k]]][12:16].strip() in ('OG', 'OG1', 'OH')
            and (out[ids[k]][17:27], out[ids[k]][12:16].strip()) in raw_zero_occ
        ]
        _check(len(candidates) >= 1,
               f'unresolved positive-occupancy polar H clash: {out[ids[i]][12:27]} / {out[ids[j]][12:27]}')
        k = candidates[0]
        h = ids[k]
        o = parents[h]
        carbon = [s for pair in bonds if o in pair for s in pair if s not in (h, o)]
        _check(len(carbon) == 1 and out[carbon[0]][77:].strip() in ('C', 'A'), f'invalid hydroxyl axis on {o}')
        center = np.array(pi.xyz(out[o]))
        axis = _unit(center - np.array(pi.xyz(out[carbon[0]])))
        near = [
            m for m in np.flatnonzero(np.linalg.norm(xyz - center, axis=1) < 4.5)
            if ids[m] not in (h, o, carbon[0])
        ]

        def limit(m):
            if ids[m] in parents:
                return 1.60
            return 1.50 if out[ids[m]][77:].strip() in ('OA', 'NA') else 2.0

        for degree in (60, -60, 120, -120, 180):
            point = np.round(center + Rotation.from_rotvec(axis * math.radians(degree)).apply(xyz[k] - center), 3)
            if all(math.dist(point, xyz[m]) >= limit(m) for m in near):
                moves.append(dict(
                    serial=h,
                    parent=o,
                    site=out[h][12:27].strip(),
                    source_occupancy=0.0,
                    degrees=degree,
                    before=xyz[k].tolist(),
                    after=point.tolist(),
                ))
                xyz[k] = point
                out[h] = out[h][:30] + _coords(point) + out[h][54:]
                break
        else:
            raise ValueError(f'7Q5I: no clear zero-occupancy hydroxyl orientation for {out[h][12:27].strip()}')

    h_idx = [m for m, s in enumerate(ids) if s in parents]
    h_xyz = xyz[h_idx]
    h_serials = [ids[m] for m in h_idx]
    short_non_geminal = [
        math.dist(h_xyz[a], h_xyz[b])
        for a, b in cKDTree(h_xyz).query_pairs(1.60)
        if parents[h_serials[a]] != parents[h_serials[b]]
    ]
    if short_non_geminal:
        raise ValueError(f'7Q5I: residual non-geminal polar H--H clash ({min(short_non_geminal):.4f} A)')
    # Measure exact minimum non-geminal polar H--H distance.
    near_non_geminal = [
        math.dist(h_xyz[a], h_xyz[b])
        for a, b in cKDTree(h_xyz).query_pairs(3.50)
        if parents[h_serials[a]] != parents[h_serials[b]]
    ]
    min_hh = min(near_non_geminal) if near_non_geminal else float(cKDTree(h_xyz).query(h_xyz, k=2)[0][:, 1].min())
    record['zero_occ_oh_moves'] = moves
    record['min_non_geminal_polar_H_H_A'] = round(min_hh, 4)
    return ''.join((out[int(l[6:11])] if l.startswith(('ATOM  ', 'HETATM')) else l) + '\n' for l in text.splitlines())


def validate(raw_data, text, serial_map, bonds, metadata, parents, ccd_graphs, record):
    """Independently verify 6,603 heavy bijection, branch S-S/thiol state, LLP A680, CO3, HIS A459, and clashes."""
    _check(pi.sha256(raw_data) == SOURCE, 'raw source identity mismatch during validation')
    branch = record['branch']
    _check(branch in BRANCHES, 'invalid branch in receipt')
    import numpy as np
    from scipy.spatial import cKDTree
    raw = _atoms(raw_data.decode('ascii'))
    out = _atoms(text)

    # 1. Exact 6,603 observed heavy-atom bijection (zero modeled heavy atoms, zero coordinate changes).
    raw_heavy = {s: l for s, l in raw.items() if l[76:78].strip() != 'H'}
    _check(len(raw_heavy) == 6603 and set(serial_map) == set(raw_heavy) and len(set(serial_map.values())) == 6603,
           'heavy atom bijection mismatch')
    for s, raw_line in raw_heavy.items():
        os_id = serial_map[s]
        out_line = out[os_id]
        elem = {'A': 'C', 'NA': 'N', 'OA': 'O', 'SA': 'S'}.get(out_line[77:].strip(), out_line[77:].strip())
        _check(raw_line[76:78].strip().title() == elem and pi.xyz(out_line) == pi.xyz(raw_line),
               f'element or coordinate mismatch at raw serial {s}')

    counts = Counter(parents.values())

    # 2. Verify CYS A783 and BME A905 branch invariants strictly.
    sg_out = serial_map[CYS783_SG_SERIAL]
    s2_out = serial_map[BME905_S2_SERIAL]
    bme_out = {raw[s][12:16].strip(): serial_map[s] for s in raw_heavy if raw[s][17:27] == BME905_SITE}
    cys_out = {raw[s][12:16].strip(): serial_map[s] for s in raw_heavy if raw[s][17:27] == CYS783_SITE}
    _check(len(bme_out) == 4 and len(cys_out) == 6, 'CYS A783 or BME A905 heavy count mismatch')
    bme_set = set(bme_out.values())
    exp_bme = {tuple(sorted((bme_out[a], bme_out[b]))): (o, False) for (a, b), o in ccd_graphs['BME']['bonds'].items()}
    obs_bme = {e: v for e, v in bonds.items() if set(e) <= bme_set}
    _check(obs_bme == exp_bme, 'BME A905 internal heavy bond mismatch')
    _check(all(metadata[s] == (0, 0) for s in bme_set | set(cys_out.values())), 'non-neutral CYS A783 or BME A905')
    _check(counts[bme_out['O1']] == 1, 'BME A905 O1 must carry 1 hydroxyl H')

    ss_edge = tuple(sorted((sg_out, s2_out)))
    bme_ext = [
        e for e in bonds
        if (e[0] in bme_set) != (e[1] in bme_set) and e[0] not in parents and e[1] not in parents
    ]
    if branch == 'disulfide':
        _check(bonds.get(ss_edge) == ('single', False) and bme_ext == [ss_edge],
               'disulfide branch must have exact single SG--S2 bond and no other BME external heavy bond')
        _check(counts[sg_out] == 0 and counts[s2_out] == 0,
               'disulfide branch must have zero polar H on CYS A783 SG and BME A905 S2')
    else:
        _check(ss_edge not in bonds and not bme_ext,
               'thiol branch must have ZERO covalent bond between CYS A783 SG and BME A905 S2')
        _check(counts[sg_out] == 1 and counts[s2_out] == 1,
               'thiol branch must retain 1 thiol H on CYS A783 SG and 1 thiol H on BME A905 S2')

    # Verify CYS A783 peptide links to A:782 C and A:784 N.
    prev_c = serial_map[next(s for s, l in raw_heavy.items() if l[21:27] == 'A 782 ' and l[12:16].strip() == 'C')]
    next_n = serial_map[next(s for s, l in raw_heavy.items() if l[21:27] == 'A 784 ' and l[12:16].strip() == 'N')]
    _check(bonds.get(tuple(sorted((prev_c, cys_out['N'])))) == ('single', False)
           and bonds.get(tuple(sorted((cys_out['C'], next_n)))) == ('single', False),
           'CYS A783 peptide link mismatch')
    record['cys783_bme905_audit']['exported_serials'] = [sg_out, s2_out]

    # 3. Verify LLP A680 graph, peptide links, formal charges, and polar H state.
    llp_out = {raw[s][12:16].strip(): serial_map[s] for s in raw_heavy if raw[s][17:27] == LLP680_SITE}
    _check(len(llp_out) == 24, 'LLP A680 heavy count mismatch')
    llp_set = set(llp_out.values())
    exp_llp = {tuple(sorted((llp_out[a], llp_out[b]))): (o, False) for (a, b), o in ccd_graphs['LLP']['bonds'].items()}
    obs_llp = {e: v for e, v in bonds.items() if set(e) <= llp_set}
    _check(obs_llp == exp_llp, 'LLP A680 heavy bond graph mismatch')
    met679_c = serial_map[next(s for s, l in raw_heavy.items() if l[12:27] == ' C   MET A 679 ')]
    phe681_n = serial_map[next(s for s, l in raw_heavy.items() if l[12:27] == ' N   PHE A 681 ')]
    llp_ext = sorted(
        (a if a in llp_set else b)
        for (a, b), v in bonds.items()
        if (a in llp_set) != (b in llp_set) and a not in parents and b not in parents
    )
    _check(llp_ext == sorted((llp_out['N'], llp_out['C']))
           and bonds.get(tuple(sorted((met679_c, llp_out['N'])))) == ('single', False)
           and bonds.get(tuple(sorted((llp_out['C'], phe681_n)))) == ('single', False),
           'LLP A680 peptide link mismatch')
    llp_neg = {n for n, s in llp_out.items() if metadata[s] == (-1, 0)}
    _check(llp_neg == {'OP2', 'OP3'}
           and all(metadata[s] == (0, 0) for n, s in llp_out.items() if n not in llp_neg),
           f'LLP A680 formal charge mismatch: {llp_neg}')
    _check(sorted(n for n, s in llp_out.items() for _ in range(counts[s])) == ['N', 'O3'],
           'LLP A680 polar H state mismatch')

    # 4. Verify CO3 A902/A903/A904 against pinned CO3.cif.
    for co3_site in CO3_SITES:
        co3_out = {raw[s][12:16].strip(): serial_map[s] for s in raw_heavy if raw[s][17:27] == co3_site}
        _check(len(co3_out) == 4, f'incomplete {co3_site.strip()}')
        cset = set(co3_out.values())
        exp_c = {tuple(sorted((co3_out[a], co3_out[b]))): (o, False) for (a, b), o in ccd_graphs['CO3']['bonds'].items()}
        obs_c = {e: v for e, v in bonds.items() if set(e) <= cset}
        _check(obs_c == exp_c, f'{co3_site.strip()} bond graph mismatch')
        _check(not any((a in cset) != (b in cset) for a, b in bonds), f'external bond on {co3_site.strip()}')
        neg = {n for n, s in co3_out.items() if metadata[s] == (-1, 0)}
        _check(len(neg) == 2 and neg <= {'O1', 'O2', 'O3'}
               and all(metadata[s] == (0, 0) for n, s in co3_out.items() if n not in neg),
               f'{co3_site.strip()} formal charge mismatch')

    # 5. Verify HIS A459 exported as neutral HIE.
    his459 = {raw[s][12:16].strip(): serial_map[s] for s in raw_heavy if raw[s][17:27] == HIS459_SITE}
    _check(metadata[his459['ND1']] == (0, 0) and metadata[his459['NE2']] == (0, 0)
           and counts[his459['ND1']] == 0 and counts[his459['NE2']] == 1,
           'HIS A459 must export as neutral HIE')

    # 6. Record all source charge differences (ARG, HIS, CO3 resonance only).
    diffs = []
    for s, raw_line in sorted(raw_heavy.items()):
        q = raw_line[78:80].strip()
        if not q:
            continue
        src_q = int(q[::-1])
        out_s = serial_map[s]
        mod_q = metadata[out_s][0]
        if src_q != mod_q:
            _check(raw_line[17:20] in ('ARG', 'HIS', 'CO3'),
                   f'unexpected charge conflict at raw serial {s} ({raw_line[12:27].strip()})')
            diffs.append(dict(
                source_serial=s,
                exported_serial=out_s,
                site=raw_line[12:27].strip(),
                source=q,
                model=mod_q,
            ))
    record['charge_differences'] = diffs

    # 7. Global non-geminal polar H--H clash clearance (>= 1.60 A).
    h_ids = sorted(parents)
    _check(all(metadata[h] == (0, 0) for h in h_ids), 'non-neutral polar hydrogen')
    h_xyz = np.array([pi.xyz(out[h]) for h in h_ids])
    short_non_geminal = [
        math.dist(h_xyz[a], h_xyz[b])
        for a, b in cKDTree(h_xyz).query_pairs(1.60)
        if parents[h_ids[a]] != parents[h_ids[b]]
    ]
    if short_non_geminal:
        raise ValueError(f'7Q5I: global non-geminal polar H--H clash ({min(short_non_geminal):.4f} A)')
    near_non_geminal = [
        math.dist(h_xyz[a], h_xyz[b])
        for a, b in cKDTree(h_xyz).query_pairs(3.50)
        if parents[h_ids[a]] != parents[h_ids[b]]
    ]
    min_hh = min(near_non_geminal) if near_non_geminal else float(cKDTree(h_xyz).query(h_xyz, k=2)[0][:, 1].min())
    record['min_non_geminal_polar_H_H_A'] = round(min_hh, 4)
