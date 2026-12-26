"""Experimental 7O1T Vina receptor (GLU346-VAL348 tail, CYS401-FE2, SF4, no-CHAPS hypothesis).

Explicit pinned Vina-only hypothesis; never modifies untouched source.pdb.
Excludes the incomplete 23/42 crystallization detergent CPS A 408 (CHAPS),
models the missing C-terminal GLU A 346 - VAL A 348 backbone (extended or ppii)
before standard side-chain repair, models free CYS A 401 coordinating FE2 A 402,
and restores SF4 A 409 with unknown Fe formal charges under sf4-unassigned-v1.
"""
from collections import Counter, defaultdict
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = 'eb1efda8878bd4a7e673e5173c338271492f73b06b8b5cc427666e48058ac439'
HEADER = 'df94b8d8fe39e9c579a9d89aa127885b955c5d12c99e9c0c8e4a5020b6c1aa76'
CCD = {
    'SF4': 'c15afc27c7405e2ccd1fefe50e92e38360ea63ba43a443b5ceccb1d1f7a3db48',
    'FE2': '0a1b334b466f30ad67d0f1f89a1cdecfa4200db2713a270981fe0b89017d97b7',
    'CYN': '3416f4c2a50bb7d009b356647baae63617a52c86e065cd8e89c20e99258bb578',
    'PYR': 'cb79f4b4d65c6aab3d17e69acdf77bf46b79b2a9dd1457eea7ebc763f5ce88ad',
    'IOD': '7d5157596ccef504d1493d282c16a8d7a8bbcdb5c11b3310d2682aca5bf94175',
    'CPS': 'b5b6ad4435cd4943c9a0fdd18578436c5a8cea5034d61eb1ec4a57827b1e151b',
}
POLICY = 'pb2-7o1t-no-chaps-vina-v1'
DOMAIN = 'sf4-unassigned-v1'
BRANCHES = {'extended': (-120.0, 130.0), 'ppii': (-75.0, 145.0)}
SF4_CYS = (63, 67, 70)
FREE_CYS = 401
ZERO_OCC_SERIAL = 1318  # GLU A 150 CD (occ 0.00 in raw source)


def _check(condition, message):
    if not condition:
        raise ValueError('7O1T: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data.decode('ascii').splitlines()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _coords(x):
    return ''.join(f'{v:8.3f}' for v in x)


def _ccdbonds(path, digest):
    import gemmi
    _pinned(path, digest)
    doc = gemmi.cif.read(str(path))
    cc = gemmi.make_chemcomp_from_block(doc[0])
    heavy = {a.id for a in cc.atoms if a.el.name != 'H'}
    orders = {
        gemmi.BondType.Single: 'single',
        gemmi.BondType.Double: 'double',
        gemmi.BondType.Triple: 'triple',
        gemmi.BondType.Aromatic: 'aromatic',
    }
    return {tuple(sorted((b.id1.atom, b.id2.atom))): orders[b.type]
            for b in cc.rt.bonds if b.id1.atom in heavy and b.id2.atom in heavy}


def _verify_header(hdr, atoms):
    text = '\n'.join(hdr)
    for required in (
        'REMARK 465     THR A   347',
        'REMARK 465     VAL A   348',
        'REMARK 470     GLU A 346    C    O    CB   CG   CD   OE1  OE2',
        'REMARK 610     CPS A  408',
        'SEQRES  28 A  358  LYS ARG VAL PHE GLU THR VAL',
        'DBREF  7O1T A    2   348',
    ):
        _check(required in text, f'missing header record: {required}')
    names = {l[12:27]: i for i, l in atoms.items()}
    coord_links, external_links = [], []
    for l in hdr:
        if not l.startswith('LINK  '):
            continue
        k1, k2 = l[12:27], l[42:57]
        _check('CPS' not in k1 and 'CPS' not in k2, 'unexpected CPS LINK in header')
        if k1 in names and k2 in names:
            i, j = names[k1], names[k2]
            d = math.dist(pi.xyz(atoms[i]), pi.xyz(atoms[j]))
            _check(abs(d - float(l[73:78])) < 0.011, f'coordination distance mismatch: {l}')
            coord_links.append(dict(source_serials=[i, j], distance_A=d, a=k1.strip(), b=k2.strip()))
        else:
            external_links.append(dict(a=k1.strip(), b=k2.strip(), header_distance_A=float(l[73:78])))
    _check(len(coord_links) == 6 and len(external_links) == 3,
           f'unexpected LINK counts: receptor={len(coord_links)}, external={len(external_links)}')
    expected_donors = Counter([('CYS', 'A', k, 'SG') for k in SF4_CYS] +
                              [('CYS', 'A', FREE_CYS, a) for a in ('N', 'SG', 'OXT')])
    actual_donors = Counter((atoms[i][17:20], atoms[i][21], int(atoms[i][22:26]), atoms[i][12:16].strip())
                            for link in coord_links for i in link['source_serials']
                            if atoms[i][17:20] == 'CYS')
    _check(actual_donors == expected_donors, 'CYS coordination sites do not match header')
    return coord_links, external_links


def _audit_cps(atoms, edges, cps_rows):
    cps_ccd_heavy = {r[1] for r in cps_rows if len(r) >= 18 and r[0] == 'CPS' and r[3] != 'H'
                     and r[4] in ('0', '1', '-1', '2', '-2', '?')}
    _check(len(cps_ccd_heavy) == 42, 'CPS CCD heavy count')
    cps_ids = {s for s, l in atoms.items() if l[17:20] == 'CPS'}
    _check(len(cps_ids) == 23, f'unexpected CPS atom count: {len(cps_ids)}')
    obs_names = {atoms[s][12:16].strip() for s in cps_ids}
    _check(obs_names < cps_ccd_heavy and len(cps_ccd_heavy - obs_names) == 19, 'unexpected CPS heavy subset')
    _check(not any((u in cps_ids) != (v in cps_ids) for u, v in edges), 'CPS has external CONECT')
    metals = [pi.xyz(l) for l in atoms.values() if l[76:78].strip().title() == 'Fe']
    min_metal = min(math.dist(pi.xyz(atoms[s]), m) for s in cps_ids for m in metals)
    _check(min_metal > 20.0, f'CPS unexpectedly close to Fe: {min_metal:.3f}')
    non_cps = [pi.xyz(l) for s, l in atoms.items() if s not in cps_ids]
    min_protein = min(math.dist(pi.xyz(atoms[s]), p) for s in cps_ids for p in non_cps)
    removed = dict(
        name='CPS',
        residue='A 408 ',
        serials=sorted(cps_ids),
        observed_heavy=23,
        ccd_heavy=42,
        missing_atoms=sorted(cps_ccd_heavy - obs_names),
        min_fe_distance_A=min_metal,
        min_protein_distance_A=min_protein,
        reason=POLICY,
        source_records=[atoms[s] for s in sorted(cps_ids)],
    )
    return cps_ids, removed


def _build_tail(atoms, branch):
    import numpy as np
    from fdprep_gly_end import place
    phi, psi = BRANCHES[branch]
    p, n, ca = [np.array(pi.xyz(atoms[i])) for i in (2816, 2825, 2826)]
    _check(1.25 < math.dist(p, n) < 1.42 and 1.40 < math.dist(n, ca) < 1.52, 'GLU A346 anchor geometry')
    add_lines, added_meta = [], []
    prev, N, A = p, n, ca
    base = max(atoms)
    for num, aa in ((346, 'GLU'), (347, 'THR'), (348, 'VAL')):
        C = place(prev, N, A, 1.525, 111.2, phi)
        O = place(N, A, C, 1.231 if num < 348 else 1.25, 120.8 if num < 348 else 118.0, psi + 180.0)
        batch = [('C', C), ('O', O)]
        if num > 346:
            batch = [('N', N), ('CA', A)] + batch
        if num == 348:
            batch.append(('OXT', place(N, A, C, 1.25, 118.0, psi)))
        for an, pt in batch:
            pt = np.round(pt, 3)
            ser = base + 1 + len(add_lines)
            add_lines.append(
                f'ATOM  {ser:5d}  {an:<3} {aa} A{num:4d}    ' + _coords(pt) + f'  0.00  0.00          {an[0]:>2}  \n'
            )
            added_meta.append(dict(serial=ser, resname=aa, chain='A', resseq=num, atom=an, xyz=pt.tolist()))
        nn = place(N, A, C, 1.329, 116.2, psi)
        prev, N, A = C, nn, place(A, C, nn, 1.458, 121.7, 180.0)
    _check(len(add_lines) == 11, 'tail backbone atom count')
    return add_lines, added_meta


def _cys401_amine(atoms):
    import numpy as np
    from fdprep_gly_end import _unit
    n, ca, fe = [np.array(pi.xyz(atoms[i])) for i in (2827, 2828, 2834)]
    a, b = _unit(ca - n), _unit(fe - n)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))
    _check(95.0 < ang < 115.0, f'unexpected CYS A401 FE2-N-CA angle: {ang:.2f}')
    hs = [np.round(n + 1.02 * (_unit(-a - b) / math.sqrt(3.0)
                               + sign * _unit(np.cross(a, b)) * math.sqrt(2.0 / 3.0)), 3).tolist()
          for sign in (-1, 1)]
    for h in hs:
        _check(math.dist(h, fe) > 2.4, 'CYS A401 amine H too close to FE2')
        nearest = min(math.dist(h, pi.xyz(l)) for s, l in atoms.items() if s not in (2827, 2828))
        _check(nearest > 2.0, f'CYS A401 amine H clash: {nearest:.3f}')
    return hs


def prepare_backbone(data, header, branch, root):
    """Verify source/header/CCD, exclude incomplete CPS A408, and insert GLU346-VAL348 backbone."""
    _check(pi.sha256(data) == SOURCE and branch in BRANCHES, 'unverified source or branch')
    hdr = _pinned(header, HEADER)
    ccd_dir = Path(root) / 'ccd'
    orders = {k: _ccdbonds(ccd_dir / f'{k}.cif', h) for k, h in CCD.items() if k != 'CPS'}
    cps_rows = [l.split() for l in _pinned(ccd_dir / 'CPS.cif', CCD['CPS'])]
    _check(len(orders['SF4']) == 12 and len(orders['CYN']) == 1 and len(orders['PYR']) == 5,
           'CCD heavy graph cardinality')
    lines = data.decode('ascii').splitlines(True)
    atoms = _atoms(data.decode('ascii'))
    _check(len(atoms) == 2874, f'unexpected source atom count: {len(atoms)}')
    _check(float(atoms[ZERO_OCC_SERIAL][54:60]) == 0.0 and atoms[ZERO_OCC_SERIAL][12:27] == ' CD  GLU A 150 ',
           'expected GLU A 150 CD zero occupancy check')
    coord_links, ext_links = _verify_header(hdr, atoms)
    edges = {(int(l[6:11]), int(l[k:k + 5])) for l in lines if l.startswith('CONECT')
             for k in range(11, len(l), 5) if l[k:k + 5].strip()}
    cps_ids, removed_cps = _audit_cps(atoms, edges, cps_rows)
    sf4 = {i: l for i, l in atoms.items() if l[17:20] == 'SF4'}
    sf4_map = {l[12:16].strip(): i for i, l in sf4.items()}
    sf4_pairs = [(sf4_map[a], sf4_map[b]) for a, b in sorted(orders['SF4'])]
    _check(len(sf4) == 8 and set(sf4_pairs) | {(j, i) for i, j in sf4_pairs} ==
           {(u, v) for u, v in edges if u in sf4 or v in sf4}, 'SF4 CONECT mismatch')

    tail_lines, tail_meta = _build_tail(atoms, branch)
    insert_after = 2826  # GLU A 346 CA
    out_lines = []
    for l in lines:
        if l.startswith(('ATOM  ', 'HETATM')):
            s = int(l[6:11])
            if s in cps_ids:
                continue
            out_lines.append(l)
            if s == insert_after:
                out_lines.extend(tail_lines)
        elif l.startswith('CONECT'):
            u = int(l[6:11])
            if u in cps_ids:
                continue
            nbs = [int(l[k:k + 5]) for k in range(11, len(l), 5)
                   if l[k:k + 5].strip() and int(l[k:k + 5]) not in cps_ids]
            if nbs:
                out_lines.append(f'CONECT{u:5d}' + ''.join(f'{v:5d}' for v in nbs) + '\n')
        else:
            out_lines.append(l)
    backbone = ''.join(out_lines).encode('ascii')
    _check(len(_atoms(backbone.decode('ascii'))) == 2862, 'backbone atom count (2874 - 23 CPS + 11 tail)')
    record = dict(
        policy=POLICY,
        branch=branch,
        phi_psi_deg=list(BRANCHES[branch]),
        source_sha256=SOURCE,
        header_sha256=HEADER,
        ccd=CCD,
        backbone_sha256=pi.sha256(backbone),
        charge_domain=DOMAIN,
        tail_backbone=tail_meta,
        excluded_detergent=removed_cps,
        coordination=coord_links,
        external_header_links=ext_links,
        zero_occupancy_disclosed=[dict(serial=ZERO_OCC_SERIAL, site='CD  GLU A 150', occupancy=0.0)],
        SF4='S -2; Fe formal unknown; all SF4 PDBQT partial charges are zero placeholders',
        limitations='Vina only (sf4-unassigned-v1); excludes incomplete CHAPS detergent CPS A408; no Fe redox or coordination energy',
    )
    return backbone, sf4, sf4_pairs, orders, record


def _check_tail_and_pro(working, branch):
    import numpy as np
    from fdprep_gly_end import angle, dihedral
    phi, psi = BRANCHES[branch]
    atoms = _atoms(working.decode('ascii'))
    _check(len(atoms) == 2904, f'unexpected repaired atom count: {len(atoms)}')
    pts = {i: np.array(pi.xyz(l)) for i, l in atoms.items()}
    ids = {(int(l[22:26]), l[12:16].strip()): i for i, l in atoms.items() if l.startswith('ATOM  ')}
    res = {int(l[22:26]): l[17:20] for l in atoms.values() if l.startswith('ATOM  ')}
    adj = defaultdict(set)
    errs = []

    def pt(k, a):
        return pts[ids[k, a]]

    def bond(k, a, j, b, expected):
        i, h = ids[k, a], ids[j, b]
        adj[i].add(h)
        adj[h].add(i)
        errs.append(abs(math.dist(pts[i], pts[h]) - expected))

    for k in (334, 345, 346, 347, 348):
        for a, b, length in (('N', 'CA', 1.458), ('CA', 'C', 1.525),
                             ('C', 'O', 1.25 if k == 348 else 1.231), ('CA', 'CB', 1.53)):
            bond(k, a, k, b, length)
        if k >= 346:
            bond(k - 1, 'C', k, 'N', 1.329)
            N, A, C = pt(k, 'N'), pt(k, 'CA'), pt(k, 'C')
            _check(abs(abs(dihedral(pt(k - 1, 'CA'), pt(k - 1, 'C'), N, A)) - 180.0) < 15.0, f'omega at {k}')
            _check(abs(dihedral(pt(k - 1, 'C'), N, A, C) - phi) < 0.5, f'phi at {k}')
            _check(108.0 < angle(N, A, C) < 114.0, f'N-CA-C at {k}')
            if k < 348:
                _check(abs(dihedral(N, A, C, pt(k + 1, 'N')) - psi) < 0.5, f'psi at {k}')
    for k, bds in (
        (334, (('CB', 'CG', 1.52), ('CG', 'CD', 1.52), ('CD', 'N', 1.47))),
        (346, (('CB', 'CG', 1.52), ('CG', 'CD', 1.52), ('CD', 'OE1', 1.25), ('CD', 'OE2', 1.25))),
        (347, (('CB', 'OG1', 1.43), ('CB', 'CG2', 1.52))),
        (348, (('CB', 'CG1', 1.52), ('CB', 'CG2', 1.52), ('C', 'OXT', 1.25))),
    ):
        for a, b, length in bds:
            bond(k, a, k, b, length)

    def vol(k, center, aa, bb, cc):
        a, b, c = [pt(k, u) - pt(k, center) for u in (aa, bb, cc)]
        return float(np.cross(a, b) @ c)

    ca_vols = [vol(k, 'CA', 'N', 'C', 'CB') for k in (334, 346, 347, 348)]
    thr_vols = [vol(k, 'CB', 'CA', 'OG1', 'CG2') for k, v in res.items() if v == 'THR' and k != 347]
    thr347_vol = vol(347, 'CB', 'CA', 'OG1', 'CG2')
    _check(min(ca_vols) > 1.0 and thr347_vol * thr_vols[0] > 0, 'tail/PRO334 chirality check failed')
    _check(max(errs) <= 0.10, f'tail/PRO334 bond error too large: {max(errs):.4f}')
    nearest = min(
        math.dist(pts[i], x) for i in adj if i > 2874
        for j, x in pts.items()
        if j not in ({i} | adj[i] | set().union(*(adj[m] for m in adj[i])))
    )
    _check(nearest > 2.5, f'tail/PRO334 short nonbonded contact: {nearest:.3f}')
    return dict(max_bond_error_A=max(errs), closest_nonbonded_A=nearest,
                min_ca_volume_A3=min(ca_vols), thr347_cb_volume_A3=thr347_vol,
                thr347_n_ca_cb_deg=angle(pt(347, 'N'), pt(347, 'CA'), pt(347, 'CB')))


def prepare_view(working, sf4, record):
    """Validate repaired tail/PRO334, place CYS A401 amine H, and return Meeko view + templates."""
    from meeko.polymer import ResidueTemplate
    geom = _check_tail_and_pro(working, record['branch'])
    record['tail_geometry'] = geom
    record['modeled_sha256'] = pi.sha256(working)
    atoms = _atoms(working.decode('ascii'))
    amine_h = _cys401_amine(atoms)
    record['cys401_amine'] = amine_h

    lines = working.decode('ascii').splitlines(True)
    sf4_ids = set(sf4)
    max_s = max(atoms)
    view_lines = []
    for l in lines:
        if l.startswith(('ATOM  ', 'HETATM')):
            s = int(l[6:11])
            if s in sf4_ids:
                continue
            view_lines.append(l)
            if s == 2827:
                for i, h in enumerate(amine_h):
                    max_s += 1
                    view_lines.append(
                        f'ATOM  {max_s:5d}  {("H", "H2")[i]:<3} CYS A 401    {_coords(h)}  0.00  0.00           H  \n'
                    )
        elif l.startswith('CONECT'):
            u = int(l[6:11])
            if u in sf4_ids:
                continue
            nbs = [int(l[k:k + 5]) for k in range(11, len(l), 5)
                   if l[k:k + 5].strip() and int(l[k:k + 5]) not in sf4_ids]
            if nbs:
                view_lines.append(f'CONECT{u:5d}' + ''.join(f'{v:5d}' for v in nbs) + '\n')
        else:
            view_lines.append(l)
    # Only the parser view swaps symmetric VAL A348 O/OXT so OXT carries formal -1 cleanly.
    vo = next(k for k, l in enumerate(view_lines) if l.startswith('ATOM  ') and l[21] == 'A'
              and int(l[22:26]) == 348 and l[12:16].strip() == 'O')
    voxt = next(k for k, l in enumerate(view_lines) if l.startswith('ATOM  ') and l[21] == 'A'
                and int(l[22:26]) == 348 and l[12:16].strip() == 'OXT')
    view_lines[vo], view_lines[voxt] = view_lines[voxt], view_lines[vo]
    templates = {
        'XCF': ResidueTemplate('N([H])([H])C([H])(C(=O)[O-])C([H])([H])[S-]', {},
                               'N H H2 CA HA C O OXT CB HB2 HB3 SG'.split()),
        'XCY': ResidueTemplate('C(=O)C([H])(N[H])C([H])([H])[S-]', {0: 'C-term', 4: 'N-term'},
                               'C O CA HA N H CB HB2 HB3 SG'.split()),
    }
    variants = {f'A:{k}': 'XCY' for k in SF4_CYS}
    variants[f'A:{FREE_CYS}'] = 'XCF'
    variants['A:168'] = 'HID'  # ND1 donates to THR A162 O (2.95 A); NE2 accepts from ARG A172 NH1 (2.99 A)
    return ''.join(view_lines).encode('ascii'), templates, variants


def restore(text, bonds, metadata, sf4, sf4_pairs):
    """Restore SF4 A409 directly with unknown Fe formal charges and +0.000 placeholders."""
    ids = {}
    lines = ['REMARK FerrumDock charge-domain ' + DOMAIN, text.rstrip('\n')]
    for i, l in sorted(sf4.items()):
        s = len(metadata) + 1
        ids[i] = s
        symbol = l[76:78].strip().title()
        _check(s not in metadata and symbol in ('Fe', 'S'), 'SF4 atom mapping')
        metadata[s] = (None if symbol == 'Fe' else -2, 0)
        lines.append(f'HETATM{s:5}' + l[11:66] + f'    +0.000 {symbol:<2}')
    for i, j in sf4_pairs:
        bonds[tuple(sorted((ids[i], ids[j])))] = ('single', False)
    return '\n'.join(lines) + '\n'


def resolve_hydroxyls(text, bonds, parents, record):
    """Rotate generated OH hydrogens in short (<1.60 A) polar H-H pairs, never source atoms."""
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
        _check(len(candidates) == 1, 'unresolved short polar H pair')
        k = candidates[0]
        h = ids[k]
        o = parents[h]
        carbon = [s for pair in bonds if o in pair for s in pair if s not in (h, o)]
        _check(len(carbon) == 1 and out[carbon[0]][77:].strip() in ('C', 'A'), 'hydroxyl axis')
        center = np.array(pi.xyz(out[o]))
        axis = center - pi.xyz(out[carbon[0]])
        axis /= np.linalg.norm(axis)
        near = [m for m in np.flatnonzero(np.linalg.norm(xyz - center, axis=1) < 4.5)
                if ids[m] not in (h, o, carbon[0])]

        def limit(m):
            if ids[m] in parents:
                return 1.60
            return 1.50 if out[ids[m]][77:].strip() in ('OA', 'NA') else 2.0

        for degree in (60, -60, 120, -120, 180):
            point = np.round(center + Rotation.from_rotvec(axis * math.radians(degree)).apply(xyz[k] - center), 3)
            if all(math.dist(point, xyz[m]) >= limit(m) for m in near):
                moves.append(dict(serial=h, parent=o, degrees=degree, before=xyz[k].tolist(), after=point.tolist()))
                xyz[k] = point
                out[h] = out[h][:30] + _coords(point) + out[h][54:]
                break
        else:
            raise ValueError('7O1T: no clear modeled hydroxyl orientation')
    _check(not any(ids[i] in parents and ids[j] in parents for i, j in cKDTree(xyz).query_pairs(1.599999)),
           'residual polar H clash')
    record['modeled_oh_moves'] = moves
    return ''.join((out[int(l[6:11])] if l.startswith(('ATOM  ', 'HETATM')) else l) + '\n' for l in text.splitlines())


def validate(working, text, sm, bonds, meta, parents, orders, rec):
    """Independently verify heavy bijection, CYS thiolates/amine, SF4, FE2/CYN/PYR/IOD, and charges."""
    src = _atoms(working.decode('ascii'))
    out = _atoms(text)
    _check(len(sm) == 2904 and len(set(sm.values())) == 2904, 'heavy map cardinality')
    _check(f'REMARK FerrumDock charge-domain {DOMAIN}' in text.splitlines(), 'missing charge-domain remark')
    _check(all(meta[h] == (0, 0) for h in parents), 'non-neutral polar H')

    counts = Counter(parents.values())
    rec['charge_differences'] = []
    groups = defaultdict(dict)
    for i, s in sm.items():
        a = src[i]
        if a[17:20] in ('ARG', 'HIS'):
            groups[a[17:27]][a[12:16].strip()] = s
        if a[17:20] == 'CYS' and a[12:16].strip() == 'SG':
            resnum = int(a[22:26])
            bound = a[21] == 'A' and resnum in (*SF4_CYS, FREE_CYS)
            _check(meta[s] == (-int(bound), 0) and counts[s] == int(not bound), f'CYS {resnum} thiolate state')
        q = a[78:80].strip()
        if q and int(q[::-1]) != meta[s][0]:
            _check(a[17:20] in ('ARG', 'HIS'), f'unexpected charge conflict at {a[12:27]}')
            rec['charge_differences'].append(
                dict(source=i, exported=s, site=a[12:27], annotation=q, model=meta[s][0])
            )
    _check(Counter(k[:3] for k in groups) == {'ARG': 29, 'HIS': 6}, 'ARG/HIS site count')
    for label, g in groups.items():
        if label.startswith('ARG'):
            _check(meta[g['NH1']] == (1, 0) and meta[g['NH2']] == (0, 0) and meta[g['NE']] == (0, 0),
                   f'ARG charge state mismatch at {label}')
            _check(counts[g['NH1']] == 2 and counts[g['NH2']] == 2 and counts[g['NE']] == 1,
                   f'ARG polar H mismatch at {label}')
        else:
            _check(meta[g['ND1']] == (0, 0) and meta[g['NE2']] == (0, 0), f'HIS charge mismatch at {label}')
            hid = label == 'HIS A 168 '
            _check(counts[g['ND1']] == int(hid) and counts[g['NE2']] == int(not hid), f'HIS polar H mismatch at {label}')

    # Verify CYS A 401 (free cysteine coordinating FE2 A 402)
    c401_n, c401_sg, c401_oxt = sm[2827], sm[2832], sm[2833]
    _check(meta[c401_n] == (0, 0) and meta[c401_sg] == (-1, 0) and meta[c401_oxt] == (-1, 0), 'CYS A401 charges')
    hs401 = [h for h, p in parents.items() if p == c401_n]
    _check(len(hs401) == 2 and sorted(pi.xyz(out[h]) for h in hs401) == sorted(map(tuple, rec['cys401_amine'])),
           'CYS A401 amine H mapping')
    _check(all(math.dist(pi.xyz(out[h]), pi.xyz(out[sm[2834]])) > 2.4 for h in hs401), 'CYS A401 H too close to FE2')

    # Verify FE2 A 402, CYN A 405, PYR A 406, IOD A 415
    _check(out[sm[2834]][77:].strip() == 'Fe' and meta[sm[2834]] == (2, 0), 'FE2 A402 identity')
    _check(meta[sm[2835]] == (-1, 0) and meta[sm[2836]] == (0, 0)
           and bonds.get(tuple(sorted((sm[2835], sm[2836])))) == ('triple', False), 'CYN A405 graph/charge')
    _check(out[sm[2874]][77:].strip() == 'I' and meta[sm[2874]] == (-1, 0), 'IOD A415 identity')
    pyr_s = {sm[i] for i in range(2837, 2843)}
    pyr_bonds = {pair: v for pair, v in bonds.items() if pyr_s.intersection(pair) and not set(pair).intersection(parents)}
    _check(len(pyr_bonds) == 5 and sum(meta[s][0] for s in pyr_s) == -1
           and not any(p in pyr_s for p in parents.values()), 'PYR A406 graph/charge')

    # Verify SF4 A 409
    sf4_site = {src[i][12:16].strip(): (i, sm[i]) for i in range(2866, 2874)}
    expected_sf4 = {tuple(sorted((sf4_site[a][1], sf4_site[b][1]))): ('single', False) for a, b in orders['SF4']}
    sf4_members = {s for _, s in sf4_site.values()}
    actual_sf4 = {pair: v for pair, v in bonds.items()
                  if sf4_members.intersection(pair) and not set(pair).intersection(parents)}
    _check(actual_sf4 == expected_sf4, 'SF4 A409 heavy bond graph mismatch')
    for an, (src_i, s) in sf4_site.items():
        _check(out[s][12:16].strip() == an and out[s][17:20] == 'SF4'
               and out[s][21:27] == src[src_i][21:27] and out[s][30:54] == src[src_i][30:54],
               f'SF4 A409 identity mismatch at {an}')
        q = None if an.startswith('FE') else -2
        _check(meta[s] == (q, 0) and float(out[s][70:76]) == 0.0, f'SF4 A409 charge at {an}')
        _check(counts[s] == 0, f'SF4 A409 unexpected polar H at {an}')

    # Coordination LINKs must NOT be covalent bonds
    for link in rec['coordination']:
        i, j = link['source_serials']
        a, b = sm[i], sm[j]
        link['exported_serials'] = [a, b]
        _check(tuple(sorted((a, b))) not in bonds, 'spurious covalent coordination bond')

    # Tail peptide & VAL A 348 OXT check
    glu_c = sm[next(a['serial'] for a in rec['tail_backbone'] if a['resseq'] == 346 and a['atom'] == 'C')]
    thr_n = sm[next(a['serial'] for a in rec['tail_backbone'] if a['resseq'] == 347 and a['atom'] == 'N')]
    thr_c = sm[next(a['serial'] for a in rec['tail_backbone'] if a['resseq'] == 347 and a['atom'] == 'C')]
    val_n = sm[next(a['serial'] for a in rec['tail_backbone'] if a['resseq'] == 348 and a['atom'] == 'N')]
    val_oxt = sm[next(a['serial'] for a in rec['tail_backbone'] if a['resseq'] == 348 and a['atom'] == 'OXT')]
    _check(bonds.get(tuple(sorted((glu_c, thr_n)))) == ('single', False)
           and bonds.get(tuple(sorted((thr_c, val_n)))) == ('single', False)
           and meta[val_oxt] == (-1, 0) and counts[val_oxt] == 0, 'GLU346-VAL348 tail connectivity/OXT')
