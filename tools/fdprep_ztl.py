"""Pinned experimental 7ZTL_BCN Vina receptor model (JWG crosslink + GLN A335 flip).

Preserves the raw source PDB untouched (written separately as source.pdb).
Explicitly models:
- LYS B85 NZ -- JWG B101 C1 as a neutral secondary amide (overriding stock PDB
  1+ annotation on LYS B85 NZ, verified by header LINK, reciprocal CONECT,
  absent leaving O5, and planar 1.324 A trans-amide geometry).
- GLN A335 amide rotated 180 deg around CG--CD (chi3 + 180 deg) to resolve the
  0.983 A LYS B85 HZ -- GLN A335 HE21 steric clash while preserving exact
  CD-OE1 (1.230 A) and CD-NE2 (1.317 A) bond lengths.
- HIS A306 assigned HID (resolving the 1.088 A HIS A306 HE2 -- ARG A255 HH11
  clash).
- Four generated hydroxyl hydrogens rotated to clear < 1.60 A polar H--H pairs.

Never alters global fdprep_crosslinks.assemble_checked or invents unverified bonds.
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import meeko_offline as pi

POLICY = 'pb2-7ztl-crosslink-gln335-flip-v1'
SOURCE = '8e212893671d1d2d9b2a63fd8f745c8af7c841b7e5c0666d3d460758be9ddca0'
HEADER = '65a9b09c9588f4310032817c53b38cc002fe8efef71c63d023a96f30b17ee088'
CCD = {
    'JWG': '74421475af2faa9455a26a96674e64533d899e29a2547a682058faf53501edcf',
    'ADP': 'fa9eabb464c85c7c5a44146d492b907acd3151a250a4598001cc6abba8da84af',
}
TPO_BONDS = {
    ('C', 'CA'): 'single',
    ('C', 'O'): 'double',
    ('CA', 'CB'): 'single',
    ('CA', 'N'): 'single',
    ('CB', 'CG2'): 'single',
    ('CB', 'OG1'): 'single',
    ('O1P', 'P'): 'double',
    ('O2P', 'P'): 'single',
    ('O3P', 'P'): 'single',
    ('OG1', 'P'): 'single',
}
EXPECTED_COVALENT_LINKS = (
    (' C   THR A 287 ', ' N   TPO A 288 ', 1.33),
    (' C   TPO A 288 ', ' N   LEU A 289 ', 1.34),
    (' SG  CYS A 339 ', ' C5  JWG B 101 ', 1.81),
    (' NZ  LYS B  85 ', ' C1  JWG B 101 ', 1.32),
)
REMOVED_GOL = frozenset({'GOL A 504 ', 'GOL A 505 ', 'GOL A 507 '})


def _check(condition, message):
    if not condition:
        raise ValueError('7ZTL: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(len(data) <= 2_000_000 and pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data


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


def _ccd_heavy_graph(root, name):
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
    heavy = {}
    for row in block.find('_chem_comp_atom.', ['atom_id', 'type_symbol']):
        aid, sym = gemmi.cif.as_string(row[0]), gemmi.cif.as_string(row[1]).upper()
        if sym != 'H':
            heavy[aid] = sym
    order_map = {'SING': 'single', 'DOUB': 'double', 'TRIP': 'triple'}
    bonds = {}
    for row in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order', 'pdbx_aromatic_flag']):
        a, b = gemmi.cif.as_string(row[0]), gemmi.cif.as_string(row[1])
        if a in heavy and b in heavy:
            order = 'aromatic' if gemmi.cif.as_string(row[3]) == 'Y' else order_map[gemmi.cif.as_string(row[2])]
            bonds[tuple(sorted((a, b)))] = order
    return heavy, bonds


def _gln335_flip(atoms):
    """Rigid 180-deg rotation of GLN A335 OE1/NE2 around CG--CD."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    for ser, name in ((1682, 'CG'), (1683, 'CD'), (1684, 'OE1'), (1685, 'NE2')):
        line = atoms.get(ser)
        _check(line is not None and line[12:16].strip() == name and line[17:27] == 'GLN A 335 ',
               f'unexpected GLN A335 atom at serial {ser}')
    cg = np.array(pi.xyz(atoms[1682]))
    cd = np.array(pi.xyz(atoms[1683]))
    oe1 = np.array(pi.xyz(atoms[1684]))
    ne2 = np.array(pi.xyz(atoms[1685]))
    orig_ne2_nz = math.dist(ne2, pi.xyz(atoms[2235]))
    _check(orig_ne2_nz < 3.0, 'expected close GLN A335 NE2 -- LYS B85 NZ contact in raw source')

    axis = _unit(cd - cg)
    rot = Rotation.from_rotvec(axis * math.pi)
    new_oe1 = np.round(cd + rot.apply(oe1 - cd), 3)
    new_ne2 = np.round(cd + rot.apply(ne2 - cd), 3)
    d_co = float(np.linalg.norm(new_oe1 - cd))
    d_cn = float(np.linalg.norm(new_ne2 - cd))
    _check(1.20 < d_co < 1.26 and 1.28 < d_cn < 1.35, 'flipped GLN A335 bond geometry out of range')
    for label, pos in (('OE1', new_oe1), ('NE2', new_ne2)):
        nearest = min(
            math.dist(pos, pi.xyz(l)) for s, l in atoms.items()
            if l[17:27] != 'GLN A 335 '
        )
        _check(nearest > 2.5, f'flipped GLN A335 {label} heavy clash ({nearest:.3f} A)')
    return dict(
        method='rigid-chi3-180deg-about-CG-CD',
        residue='GLN A 335 ',
        raw_NE2_to_LYS_B85_NZ_A=round(orig_ne2_nz, 4),
        OE1=dict(serial=1684, before=oe1.tolist(), after=new_oe1.tolist(),
                 shift_from_raw_NE2_A=round(float(np.linalg.norm(new_oe1 - ne2)), 4),
                 CD_bond_A=round(d_co, 4)),
        NE2=dict(serial=1685, before=ne2.tolist(), after=new_ne2.tolist(),
                 shift_from_raw_OE1_A=round(float(np.linalg.norm(new_ne2 - oe1)), 4),
                 CD_bond_A=round(d_cn, 4)),
    )


def prepare(data, header_path, ccd_root):
    """Audit raw 7ZTL, header, and CCDs; build modeled selection_input without editing source."""
    _check(pi.sha256(data) == SOURCE, 'unverified source identity')
    header_bytes = _pinned(header_path, HEADER)
    header_lines = header_bytes.decode('ascii').splitlines()
    _check(any(l.startswith('MODRES 7ZTL TPO A  288  THR') for l in header_lines),
           'missing MODRES TPO A 288 in header')

    _ccd_heavy_graph(ccd_root, 'JWG')
    adp_heavy, adp_bonds = _ccd_heavy_graph(ccd_root, 'ADP')
    _check(len(adp_heavy) == 27 and len(adp_bonds) == 29, 'unexpected ADP CCD graph')

    lines = data.decode('ascii').splitlines(True)
    atoms = _atoms(data.decode('ascii'))
    by_key = {l[12:27]: s for s, l in atoms.items()}
    _check(len(by_key) == len(atoms), 'duplicate atom keys in raw source')

    # Verify all four covalent header LINK records against observed coordinates.
    header_links = [l for l in header_lines if l.startswith('LINK  ')]
    covalent_links = []
    for a_key, b_key, expected_d in EXPECTED_COVALENT_LINKS:
        matches = [
            l for l in header_links
            if {l[12:27], l[42:57]} == {a_key, b_key}
        ]
        _check(len(matches) == 1, f'missing header LINK for {a_key.strip()} -- {b_key.strip()}')
        hdr_d = float(matches[0][73:78])
        _check(abs(hdr_d - expected_d) < 0.015, f'header LINK distance mismatch: {hdr_d}')
        sa, sb = by_key[a_key], by_key[b_key]
        obs_d = math.dist(pi.xyz(atoms[sa]), pi.xyz(atoms[sb]))
        _check(abs(obs_d - hdr_d) < 0.011, f'observed vs header LINK mismatch: {obs_d:.4f} vs {hdr_d}')
        covalent_links.append(dict(
            atoms=[a_key.strip(), b_key.strip()],
            source_serials=[sa, sb],
            header_distance_A=hdr_d,
            observed_distance_A=round(obs_d, 4),
        ))

    # Record receptor-internal metal coordination links from header (excluding ligand BCN and HOH).
    metal_links = []
    for l in header_links:
        a_key, b_key = l[12:27], l[42:57]
        if a_key in by_key and b_key in by_key and any(k[5:8] in (' MG', ' NA') for k in (a_key, b_key)):
            sa, sb = by_key[a_key], by_key[b_key]
            obs_d = math.dist(pi.xyz(atoms[sa]), pi.xyz(atoms[sb]))
            hdr_d = float(l[73:78])
            _check(abs(obs_d - hdr_d) < 0.011, f'metal LINK mismatch: {a_key.strip()} -- {b_key.strip()}')
            metal_links.append(dict(
                atoms=[a_key.strip(), b_key.strip()],
                source_serials=[sa, sb],
                header_distance_A=hdr_d,
                observed_distance_A=round(obs_d, 4),
            ))
    _check(len(metal_links) == 7, f'expected 7 receptor Mg coordination LINKs, got {len(metal_links)}')

    # Verify reciprocal CONECTs and trans-amide planarity on LYS B85 -- JWG B101.
    edges = {
        (int(l[6:11]), int(l[k:k + 5]))
        for l in lines if l.startswith('CONECT')
        for k in range(11, len(l.rstrip('\r\n')), 5) if l[k:k + 5].strip()
    }
    _check({(1719, 2318), (2318, 1719), (2235, 2322), (2322, 2235)} <= edges,
           'missing reciprocal CYS/LYS -- JWG CONECT records')
    lys_nz_line = atoms[2235]
    _check(lys_nz_line[12:27] == ' NZ  LYS B  85 ' and lys_nz_line[78:80] == '1+',
           'unexpected raw LYS B85 NZ charge annotation')
    import numpy as np
    ce = np.array(pi.xyz(atoms[2234]))
    nz = np.array(pi.xyz(atoms[2235]))
    c1 = np.array(pi.xyz(atoms[2322]))
    c2 = np.array(pi.xyz(atoms[2323]))
    o1 = np.array(pi.xyz(atoms[2325]))
    ang_ce_nz_c1 = _angle_deg(ce, nz, c1)
    ang_sum = _angle_deg(nz, c1, o1) + _angle_deg(nz, c1, c2) + _angle_deg(o1, c1, c2)
    dih_o1 = _dihedral_deg(ce, nz, c1, o1)
    dih_c2 = _dihedral_deg(ce, nz, c1, c2)
    _check(115.0 < ang_ce_nz_c1 < 126.0 and 358.0 < ang_sum <= 360.1
           and abs(dih_o1) < 10.0 and abs(dih_c2) > 170.0,
           'LYS B85 -- JWG B101 geometry is not a planar trans-amide')

    # Verify HIS A306 NE2 -- ARG A255 NH1 proximity motivating HID hypothesis.
    his306_ne2 = by_key[' NE2 HIS A 306 ']
    arg255_nh1 = by_key[' NH1 ARG A 255 ']
    d_his_arg = math.dist(pi.xyz(atoms[his306_ne2]), pi.xyz(atoms[arg255_nh1]))
    _check(d_his_arg < 3.2, 'expected close HIS A306 NE2 -- ARG A255 NH1 contact')

    flip = _gln335_flip(atoms)
    new_xyz = {1684: flip['OE1']['after'], 1685: flip['NE2']['after']}
    out_lines = []
    for l in lines:
        if l.startswith('ATOM  '):
            s = int(l[6:11])
            if s == 2235:
                l = l[:78] + '  ' + l[80:]
            elif s in new_xyz:
                l = l[:30] + _coords(new_xyz[s]) + l[54:]
        out_lines.append(l)
    selection_input = ''.join(out_lines).encode('ascii')

    variants = {'A:306': 'HID'}
    record = dict(
        policy=POLICY,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        ccd=dict(CCD),
        model_input_sha256=pi.sha256(selection_input),
        covalent_links=covalent_links,
        metal_coordination=metal_links,
        lys_b85_amide_geometry=dict(
            CE_NZ_C1_deg=round(ang_ce_nz_c1, 2),
            C1_angle_sum_deg=round(ang_sum, 2),
            CE_NZ_C1_O1_deg=round(dih_o1, 2),
            CE_NZ_C1_C2_deg=round(dih_c2, 2),
            source_charge_override=dict(serial=2235, site='NZ  LYS B  85 ', source='1+', model=0),
        ),
        gln_a335_flip=flip,
        his_a306_hypothesis=dict(
            site='HIS A 306 ',
            state='HID',
            NE2_to_ARG_A255_NH1_A=round(d_his_arg, 4),
            rationale='NE2 accepts ARG A255 NH1 donor (3.03 A); default HIE caused 1.088 A H-H clash',
        ),
        limitations=(
            'Experimental Vina hypothesis: LYS B85 NZ source 1+ overridden to neutral amide, '
            'GLN A335 amide rotated 180 deg around CG-CD, HIS A306 set to HID, and generated OH '
            'hydrogens rotated to clear <1.60 A H-H contacts. Not AD4-qualified (--ion02 Na); '
            'not a pKa prediction or crystal-coordinate-preserving model at GLN A335.'
        ),
    )
    return selection_input, variants, adp_bonds, record


def resolve_hydroxyls(text, bonds, parents, record):
    """Rotate ONLY generated hydroxyl hydrogens in short (<1.60 A) polar H--H pairs."""
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    out = _atoms(text)
    ids = list(out)
    xyz = np.array([pi.xyz(out[s]) for s in ids])
    tree = cKDTree(xyz.copy())
    moves = []
    for i, j in sorted(tree.query_pairs(1.60)):
        if ids[i] not in parents or ids[j] not in parents or math.dist(xyz[i], xyz[j]) >= 1.60:
            continue
        candidates = [k for k in (i, j) if out[parents[ids[k]]][12:16].strip() in ('OG', 'OG1', 'OH')]
        _check(len(candidates) == 1, f'unresolved short polar H pair: {out[ids[i]][12:27]} / {out[ids[j]][12:27]}')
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
                    degrees=degree,
                    before=xyz[k].tolist(),
                    after=point.tolist(),
                ))
                xyz[k] = point
                out[h] = out[h][:30] + _coords(point) + out[h][54:]
                break
        else:
            raise ValueError(f'7ZTL: no clear modeled hydroxyl orientation for {out[h][12:27].strip()}')

    h_idx = [m for m, s in enumerate(ids) if s in parents]
    h_xyz = xyz[h_idx]
    min_hh = float(cKDTree(h_xyz).query(h_xyz, k=2)[0][:, 1].min())
    _check(min_hh >= 1.60, f'residual polar H--H clash ({min_hh:.4f} A)')
    record['modeled_oh_moves'] = moves
    record['min_polar_H_H_A'] = round(min_hh, 4)
    return ''.join((out[int(l[6:11])] if l.startswith(('ATOM  ', 'HETATM')) else l) + '\n' for l in text.splitlines())


def validate(raw_data, working_bytes, text, serial_map, bonds, metadata, parents, crosslinks, adp_bonds, record):
    """Independently verify raw heavy bijection, crosslink, GLN A335 flip, TPO, ADP, metals, and H clashes."""
    _check(pi.sha256(raw_data) == SOURCE, 'raw source identity mismatch during validation')
    import numpy as np
    from scipy.spatial import cKDTree
    raw = _atoms(raw_data.decode('ascii'))
    work = _atoms(working_bytes.decode('ascii'))
    out = _atoms(text)

    # 1. Heavy-atom bijection against raw source (excluding 3 biological GOLs) + 50 repaired atoms.
    retained_raw = {s: l for s, l in raw.items() if l[76:78].strip() != 'H' and l[17:27] not in REMOVED_GOL}
    _check(len(retained_raw) == 2310, f'expected 2310 retained raw heavy atoms, got {len(retained_raw)}')
    _check(len(serial_map) == 2360 and len(set(serial_map.values())) == 2360, 'heavy serial_map cardinality mismatch')
    flip = record['gln_a335_flip']
    flipped_expected = {1684: tuple(flip['OE1']['after']), 1685: tuple(flip['NE2']['after'])}
    for s, raw_line in retained_raw.items():
        _check(s in serial_map, f'missing retained raw heavy atom {s}')
        out_line = out[serial_map[s]]
        elem = {'A': 'C', 'NA': 'N', 'OA': 'O', 'SA': 'S'}.get(out_line[77:].strip(), out_line[77:].strip())
        _check(raw_line[76:78].strip().title() == elem, f'element mismatch at raw serial {s}')
        expected_pos = flipped_expected.get(s, pi.xyz(raw_line))
        _check(pi.xyz(out_line) == expected_pos, f'coordinate mismatch at raw serial {s}')

    # 2. Verify crosslink + LYS B85 HZ -- GLN A335 OE1 hydrogen bond & clash clearance.
    _check(len(crosslinks) == 1 and crosslinks[0]['linker']['site'] == 'JWG B 101 ', 'unexpected crosslink summary')
    lys_nz = serial_map[2235]
    jwg_c1 = serial_map[2322]
    cys_sg = serial_map[1719]
    jwg_c5 = serial_map[2318]
    _check(bonds.get(tuple(sorted((lys_nz, jwg_c1)))) == ('single', False), 'missing LYS B85 NZ -- JWG C1 bond')
    _check(bonds.get(tuple(sorted((cys_sg, jwg_c5)))) == ('single', False), 'missing CYS A339 SG -- JWG C5 bond')
    _check(metadata[lys_nz] == (0, 0), 'LYS B85 NZ must be neutral amide')
    hz_list = [h for h, p in parents.items() if p == lys_nz]
    _check(len(hz_list) == 1 and out[hz_list[0]][77:].strip() == 'HD', 'LYS B85 NZ must have exactly one polar HZ')
    hz = hz_list[0]
    gln_oe1 = serial_map[1684]
    gln_ne2 = serial_map[1685]
    he2_list = [h for h, p in parents.items() if p == gln_ne2]
    _check(len(he2_list) == 2 and all(out[h][77:].strip() == 'HD' for h in he2_list),
           'GLN A335 NE2 must carry two polar hydrogens')
    _check(not any(p == gln_oe1 for p in parents.values()), 'GLN A335 OE1 must not carry polar H')
    d_hz_oe1 = math.dist(pi.xyz(out[hz]), pi.xyz(out[gln_oe1]))
    d_hz_he2 = min(math.dist(pi.xyz(out[hz]), pi.xyz(out[h])) for h in he2_list)
    _check(1.70 < d_hz_oe1 < 2.40 and d_hz_he2 > 3.5,
           f'GLN A335 flip geometry check failed: HZ..OE1={d_hz_oe1:.3f}, HZ..HE2={d_hz_he2:.3f}')
    record['gln_a335_flip']['exported_HZ_to_OE1_A'] = round(d_hz_oe1, 4)
    record['gln_a335_flip']['exported_HZ_to_HE2_min_A'] = round(d_hz_he2, 4)

    # 3. Verify HIS A306 is HID (ND1 protonated, NE2 unprotonated, neutral).
    his306 = {raw[s][12:16].strip(): serial_map[s] for s in retained_raw if raw[s][17:27] == 'HIS A 306 '}
    counts = Counter(parents.values())
    _check(metadata[his306['ND1']] == (0, 0) and metadata[his306['NE2']] == (0, 0)
           and counts[his306['ND1']] == 1 and counts[his306['NE2']] == 0,
           'HIS A306 must export as neutral HID')

    # 4. Verify TPO A288 graph, dianionic phosphate, and peptide links.
    tpo = {raw[s][12:16].strip(): serial_map[s] for s in retained_raw if raw[s][17:27] == 'TPO A 288 '}
    _check(len(tpo) == 11, 'incomplete TPO A288 heavy atoms')
    tpo_set = set(tpo.values())
    exp_tpo = {tuple(sorted((tpo[a], tpo[b]))): (order, False) for (a, b), order in TPO_BONDS.items()}
    obs_tpo = {e: v for e, v in bonds.items() if set(e) <= tpo_set}
    _check(obs_tpo == exp_tpo, 'TPO A288 heavy bond graph mismatch')
    for name, ser in tpo.items():
        exp_q = -1 if name in ('O2P', 'O3P') else 0
        _check(metadata[ser] == (exp_q, 0), f'TPO A288 {name} charge mismatch')
    thr287_c = serial_map[next(s for s, l in retained_raw.items() if l[12:27] == ' C   THR A 287 ')]
    leu289_n = serial_map[next(s for s, l in retained_raw.items() if l[12:27] == ' N   LEU A 289 ')]
    _check(bonds.get(tuple(sorted((thr287_c, tpo['N'])))) == ('single', False)
           and bonds.get(tuple(sorted((tpo['C'], leu289_n)))) == ('single', False),
           'TPO A288 peptide bond mismatch')

    # 5. Verify ADP A501 graph and formal charges against pinned ADP.cif.
    adp = {raw[s][12:16].strip(): serial_map[s] for s in retained_raw if raw[s][17:27] == 'ADP A 501 '}
    _check(len(adp) == 27, 'incomplete ADP A501 heavy atoms')
    adp_set = set(adp.values())
    exp_adp = {tuple(sorted((adp[a], adp[b]))): (order, False) for (a, b), order in adp_bonds.items()}
    obs_adp = {e: v for e, v in bonds.items() if set(e) <= adp_set}
    _check(obs_adp == exp_adp, 'ADP A501 heavy bond graph mismatch')
    adp_neg = {n for n, s in adp.items() if metadata[s] == (-1, 0)}
    _check(adp_neg == {'O2A', 'O2B', 'O3B'}
           and all(metadata[s] == (0, 0) for n, s in adp.items() if n not in adp_neg),
           f'ADP A501 formal charge mismatch: {adp_neg}')
    _check(sorted(n for n, s in adp.items() for _ in range(counts[s])) == ['N6', 'N6', "O2'", "O3'"],
           'ADP A501 polar H state mismatch')

    # 6. Verify MG A502, MG A503, NA A508 have explicit formal charges and zero covalent bonds.
    for ser, sym, q in ((2296, 'Mg', 2), (2297, 'Mg', 2), (2316, 'Na', 1)):
        os_id = serial_map[ser]
        _check(out[os_id][77:].strip() == sym and metadata[os_id] == (q, 0),
               f'metal identity/charge mismatch at raw serial {ser}')
        _check(not any(os_id in pair for pair in bonds), f'spurious covalent bond on metal {ser}')
    for link in record['metal_coordination']:
        a, b = serial_map[link['source_serials'][0]], serial_map[link['source_serials'][1]]
        link['exported_serials'] = [a, b]
        _check(tuple(sorted((a, b))) not in bonds, 'spurious covalent metal coordination bond')

    # 7. Record all differences from raw source charge annotations (and allow only ARG/HIS/LYS B85).
    diffs = []
    for s, raw_line in sorted(retained_raw.items()):
        q = raw_line[78:80].strip()
        if not q:
            continue
        src_q = int(q[::-1])
        out_s = serial_map[s]
        mod_q = metadata[out_s][0]
        if src_q != mod_q:
            res = raw_line[17:20]
            _check(res in ('ARG', 'HIS') or s == 2235,
                   f'unexpected charge conflict at raw serial {s} ({raw_line[12:27].strip()})')
            diffs.append(dict(
                source_serial=s,
                exported_serial=out_s,
                site=raw_line[12:27].strip(),
                source=q,
                model=mod_q,
            ))
    record['charge_differences'] = diffs

    # 8. Global polar H--H clash clearance (>= 1.60 A).
    h_ids = sorted(parents)
    _check(all(metadata[h] == (0, 0) for h in h_ids), 'non-neutral polar hydrogen')
    h_xyz = np.array([pi.xyz(out[h]) for h in h_ids])
    min_hh = float(cKDTree(h_xyz).query(h_xyz, k=2)[0][:, 1].min())
    _check(min_hh >= 1.60, f'global polar H--H clash detected ({min_hh:.4f} A)')
    record['min_polar_H_H_A'] = round(min_hh, 4)
