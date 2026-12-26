"""Opt-in pinned 8BTI_RFO PRO A287 ring + CYS285-ALA286 local stub refit hypothesis.

Experimental and independent of strict default preparation.  In 8BTI_RFO:

1. Residues 278-284 are unobserved (REMARK 465), leaving CYS A285 (not in any
   SSBOND; B~52 A^2) and ALA A286 (B~51 A^2) as a 2-residue N-terminal stub
   immediately preceding PRO A287 (missing CG and CD, REMARK 470).
2. The deposited stub has severe peptide/backbone distortion (REMARK 500):
   CYS A285 O - PRO A287 N = 2.169 A, ALA A286 phi/psi = +31.6/+16.8 deg,
   and PRO A287 phi = +72.6 deg (incompatible with an L-proline pyrrolidine
   ring, causing generic ring closure to clash CD into ALA A286 C at 2.33 A
   with 0.15 A bond strain).
3. ASN A96 ND2 - NAG A501 C1 (1.44 A, LINK + reciprocal CONECT) is validated
   unchanged via --n-glycans.

This module preserves raw source.pdb untouched, keeps PRO A287 CA/C/O,
THR A288..end, ASN A96, NAG A501, and all other 347 residues completely
unchanged, performs a deterministic canonical-L-PRO-seeded restrained local
refit of the 13 observed heavy atoms of the unanchored CYS A285 - ALA A286
stub plus PRO A287 N/CB (moving PRO A287 N by ~0.15 A and CB by ~0.09 A), and
adds the 2 missing pyrrolidine ring atoms PRO A287 CG and CD.  Downstream
--repair-sidechains completes ARG A115, A213, A296 and THR A277.

No ligand coordinates or docking scores are read.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = 'cf93347f4ac96ef9817ae54ffd9dc2f5ad33edb1c8a1181f88225386c7e43dca'
HEADER = '0a2615d2d867060e998f63b32e445ebf63f782ab5eedd1366b5063c41d10aea9'
POLICY = 'pb2-8bti-pro287-refit-v1'
MOVE_KEYS = (
    (285, 'N'), (285, 'CA'), (285, 'CB'), (285, 'SG'), (285, 'C'), (285, 'O'),
    (286, 'N'), (286, 'CA'), (286, 'CB'), (286, 'C'), (286, 'O'),
    (287, 'N'), (287, 'CB'),
)
MIN_HEAVY_CLEARANCE = 2.50
MIN_H_CLEARANCE = 1.60


def _check(condition, message):
    if not condition:
        raise ValueError('8BTI: ' + message)


def _unit(v):
    import numpy as np
    n = float(np.linalg.norm(v))
    _check(n > 1e-9, 'degenerate geometry')
    return v / n


def _dist(a, b):
    import numpy as np
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _angle(a, b, c):
    import numpy as np
    u, v = _unit(a - b), _unit(c - b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v))))))


def _dihedral(a, b, c, d):
    import numpy as np
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return math.degrees(math.atan2(float(np.dot(np.cross(n1, n2), _unit(b2))),
                                   float(np.dot(n1, n2))))


def _plane_max_dev(points):
    import numpy as np
    pts = np.asarray(points, dtype=float)
    centered = pts - pts.mean(axis=0)
    normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
    return float(np.abs(centered @ normal).max())


def _parse_atoms(lines):
    import numpy as np
    atoms = {}
    by_res = {}
    for idx, line in enumerate(lines):
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        serial = int(line[6:11])
        _check(serial not in atoms, f'duplicate serial {serial}')
        _check(line[16] == ' ', f'alternate location at serial {serial}')
        rec = dict(
            idx=idx,
            record=line[:6].strip(),
            serial=serial,
            name=line[12:16].strip(),
            resname=line[17:20].strip(),
            chain=line[21],
            resseq=int(line[22:26]),
            icode=line[26],
            xyz=np.array(pi.xyz(line), dtype=float),
            occ=float(line[54:60]),
            element=line[76:78].strip().upper(),
            line=line,
        )
        atoms[serial] = rec
        by_res.setdefault((rec['chain'], rec['resseq'], rec['icode'], rec['resname']), {})[rec['name']] = rec
    return atoms, by_res


def _verify_header(header_bytes):
    _check(hashlib.sha256(header_bytes).hexdigest() == HEADER, 'header identity mismatch')
    lines = header_bytes.decode('ascii').splitlines()
    _check(any(l.startswith('HEADER') and l[62:66].strip() == '8BTI' for l in lines), 'HEADER entry is not 8BTI')
    _check(any(l.startswith('REMARK 465') and 'THR A   284' in l for l in lines), 'missing REMARK 465 loop break 278-284')
    _check(any(l.startswith('REMARK 470') and 'PRO A 287    CG   CD' in l for l in lines), 'missing REMARK 470 PRO A287')
    _check(any(l.startswith('REMARK 500') and 'O    CYS A   285' in l and 'N    PRO A   287' in l for l in lines),
           'missing REMARK 500 CYS A285 O - PRO A287 N close contact')
    _check(any(l.startswith('LINK  ') and 'ND2 ASN A  96' in l and 'C1  NAG A 501' in l for l in lines),
           'missing ASN A96 - NAG A501 LINK')
    for l in lines:
        if l.startswith('SSBOND'):
            _check('285' not in l[17:36], 'CYS A285 unexpectedly appears in SSBOND')


def _refit_stub_and_pro(by_res, atoms):
    import numpy as np
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    r285 = {k: v['xyz'] for k, v in by_res[('A', 285, ' ', 'CYS')].items()}
    r286 = {k: v['xyz'] for k, v in by_res[('A', 286, ' ', 'ALA')].items()}
    r287 = {k: v['xyz'] for k, v in by_res[('A', 287, ' ', 'PRO')].items()}
    r288 = {k: v['xyz'] for k, v in by_res[('A', 288, ' ', 'THR')].items()}
    # Seed canonical L-PRO geometry from observed well-ordered PRO A106 (phi=-62.4 deg) in the same structure.
    k105 = [k for k in by_res if k[0] == 'A' and k[1] == 105][0]
    r105 = {k: v['xyz'] for k, v in by_res[k105].items()}
    r106 = {k: v['xyz'] for k, v in by_res[('A', 106, ' ', 'PRO')].items()}

    x_ref = np.array([r106['CA'], r106['C'], r106['O']])
    x_tgt = np.array([r287['CA'], r287['C'], r287['O']])
    u, _, vt = np.linalg.svd((x_ref - x_ref.mean(0)).T @ (x_tgt - x_tgt.mean(0)))
    rot_align = u @ np.diag([1.0, 1.0, float(np.linalg.det(u @ vt))]) @ vt

    def map106(pt):
        return (pt - x_ref.mean(0)) @ rot_align + x_tgt.mean(0)

    ax_cac = _unit(r287['C'] - r287['CA'])
    best_dpsi = min(
        range(-180, 180, 1),
        key=lambda deg: abs(_dihedral(
            r287['CA'] + Rotation.from_rotvec(ax_cac * math.radians(deg)).apply(map106(r106['N']) - r287['CA']),
            r287['CA'], r287['C'], r288['N']) - (-40.0)),
    )
    rot0 = Rotation.from_rotvec(ax_cac * math.radians(best_dpsi))

    def mp(pt):
        return r287['CA'] + rot0.apply(map106(pt) - r287['CA'])

    n87_0, cb87_0, cg87_0, cd87_0 = map(mp, (r106['N'], r106['CB'], r106['CG'], r106['CD']))
    c86_0, o86_0, ca86_0, n86_0, cb86_0 = map(mp, (r105['C'], r105['O'], r105['CA'], r105['N'], r105['CB']))

    ca287, c287, o287 = r287['CA'], r287['C'], r287['O']
    move_set = set(MOVE_KEYS)
    center = 0.5 * (r286['CA'] + r287['CA'])
    fixed_near = [a for a in atoms.values()
                  if a['element'] != 'H' and _dist(a['xyz'], center) < 8.5
                  and (a['resseq'], a['name']) not in move_set]
    mnames = ['N85', 'CA85', 'CB85', 'SG85', 'C85', 'O85',
              'N86', 'CA86', 'CB86', 'C86', 'O86',
              'N87', 'CB87', 'CG87', 'CD87']
    excl_f = {
        'N87': {(287, 'CA'), (287, 'C'), (287, 'O')},
        'CB87': {(287, 'CA'), (287, 'C')},
        'CG87': {(287, 'CA'), (287, 'C')},
        'CD87': {(287, 'CA'), (287, 'C')},
        'C86': {(287, 'CA')},
        'O86': {(287, 'CA')},
    }
    env_arrs = [np.array([a['xyz'] for a in fixed_near if (a['resseq'], a['name']) not in excl_f.get(nm, set())]).reshape(-1, 3)
                for nm in mnames]
    bonds_m = {
        ('N85', 'CA85'), ('CA85', 'CB85'), ('CB85', 'SG85'), ('CA85', 'C85'), ('C85', 'O85'), ('C85', 'N86'),
        ('N86', 'CA86'), ('CA86', 'CB86'), ('CA86', 'C86'), ('C86', 'O86'), ('C86', 'N87'),
        ('N87', 'CD87'), ('CD87', 'CG87'), ('CG87', 'CB87'),
    }
    adj = defaultdict(set)
    for a, b in bonds_m:
        adj[a].add(b)
        adj[b].add(a)
    skip13 = set(bonds_m) | {('N87', 'CB87')}
    for a in list(adj):
        for b in adj[a]:
            for c in adj[b]:
                if a != c:
                    skip13.add(tuple(sorted((a, c))))
    nb_pairs = [(i, j) for i in range(15) for j in range(i + 1, 15)
                if (mnames[i], mnames[j]) not in skip13 and (mnames[j], mnames[i]) not in skip13
                and tuple(sorted((mnames[i], mnames[j]))) not in skip13]
    nb_i = np.array([p[0] for p in nb_pairs])
    nb_j = np.array([p[1] for p in nb_pairs])
    orig_arr = np.array([
        r285['N'], r285['CA'], r285['CB'], r285['SG'], r285['C'], r285['O'],
        r286['N'], r286['CA'], r286['CB'], r286['C'], r286['O'],
        r287['N'], r287['CB'],
    ])

    def residual(vec):
        X = vec.reshape(15, 3)
        n85, ca85, cb85, sg85, c85, o85, n86, ca86, cb86, c86, o86, n87, cb87, cg87, cd87 = X
        terms = [
            (_dist(n85, ca85) - 1.458) / 0.01, (_dist(ca85, cb85) - 1.530) / 0.01, (_dist(cb85, sg85) - 1.808) / 0.01,
            (_dist(ca85, c85) - 1.525) / 0.01, (_dist(c85, o85) - 1.231) / 0.01, (_dist(c85, n86) - 1.335) / 0.01,
            (_dist(n86, ca86) - 1.458) / 0.01, (_dist(ca86, cb86) - 1.521) / 0.01, (_dist(ca86, c86) - 1.525) / 0.01,
            (_dist(c86, o86) - 1.231) / 0.01, (_dist(c86, n87) - 1.335) / 0.01, (_dist(n87, ca287) - 1.466) / 0.01,
            (_dist(ca287, cb87) - 1.530) / 0.01, (_dist(n87, cd87) - 1.473) / 0.01, (_dist(cd87, cg87) - 1.503) / 0.01,
            (_dist(cg87, cb87) - 1.518) / 0.01,
            (_angle(n85, ca85, cb85) - 110.5) / 1.5, (_angle(ca85, cb85, sg85) - 114.2) / 1.5,
            (_angle(n85, ca85, c85) - 111.2) / 1.5, (_angle(cb85, ca85, c85) - 110.5) / 1.5,
            (_angle(ca85, c85, o85) - 120.8) / 1.5, (_angle(ca85, c85, n86) - 116.2) / 1.5, (_angle(o85, c85, n86) - 123.0) / 1.5,
            (_angle(c85, n86, ca86) - 121.7) / 1.5, (_angle(n86, ca86, cb86) - 110.5) / 1.5,
            (_angle(n86, ca86, c86) - 111.2) / 1.5, (_angle(cb86, ca86, c86) - 110.5) / 1.5,
            (_angle(ca86, c86, o86) - 120.8) / 1.5, (_angle(ca86, c86, n87) - 116.2) / 1.5, (_angle(o86, c86, n87) - 123.0) / 1.5,
            (_angle(c86, n87, ca287) - 122.0) / 1.5, (_angle(c86, n87, cd87) - 126.0) / 1.5, (_angle(ca287, n87, cd87) - 112.0) / 1.5,
            (_angle(n87, ca287, cb87) - 103.5) / 1.5, (_angle(n87, ca287, c287) - 112.2) / 1.5, (_angle(cb87, ca287, c287) - 111.5) / 1.5,
            (_angle(n87, cd87, cg87) - 103.5) / 1.5, (_angle(cd87, cg87, cb87) - 104.5) / 1.5, (_angle(cg87, cb87, ca287) - 104.0) / 1.5,
            (float(np.cross(n85 - ca85, c85 - ca85) @ (cb85 - ca85)) - 2.50) / 0.15,
            (float(np.cross(n86 - ca86, c86 - ca86) @ (cb86 - ca86)) - 2.50) / 0.15,
            (float(np.cross(n87 - ca287, c287 - ca287) @ (cb87 - ca287)) - 2.65) / 0.15,
            (((_dihedral(ca85, c85, n86, ca86) - 180.0 + 180.0) % 360.0) - 180.0) / 1.5,
            (((_dihedral(ca86, c86, n87, ca287) - 180.0 + 180.0) % 360.0) - 180.0) / 1.5,
            (((_dihedral(c86, n87, ca287, c287) - (-63.0) + 180.0) % 360.0) - 180.0) / 4.0,
        ]
        parts = [np.array(terms), ((X[:13] - orig_arr) / 3.0).ravel()]
        for pts in ([ca85, c85, o85, n86], [ca86, c86, o86, n87], [c86, n87, ca287, cd87]):
            P = np.array(pts)
            Pc = P - P.mean(0)
            vh = np.linalg.svd(Pc, full_matrices=False)[2][-1]
            parts.append((Pc @ vh) / 0.015)
        # Compact fixed-length steric penalties: worst contact per moving atom + internal pairs.
        ext_pen = []
        for k, env in enumerate(env_arrs):
            if len(env):
                dmin = float(np.linalg.norm(env - X[k], axis=1).min())
                ext_pen.append(min(0.0, dmin - 2.85) / 0.04)
            else:
                ext_pen.append(0.0)
        parts.append(np.array(ext_pen))
        nb_d = np.linalg.norm(X[nb_i] - X[nb_j], axis=1)
        parts.append(np.minimum(0.0, nb_d - 2.85) / 0.04)
        return np.concatenate(parts)

    x0 = np.vstack([
        r285['N'], r285['CA'], r285['CB'], r285['SG'], r285['C'], r285['O'],
        n86_0, ca86_0, cb86_0, c86_0, o86_0, n87_0, cb87_0, cg87_0, cd87_0,
    ]).ravel()
    sol = least_squares(residual, x0, max_nfev=600)
    _check(sol.success and sol.cost < 20.0, f'local PRO A287 refit did not converge cleanly (cost={sol.cost:.2f})')
    pts = [np.round(p, 3) for p in sol.x.reshape(15, 3)]
    return pts, float(sol.cost)


def _update_xyz(line, pt):
    coords = ''.join(f'{v:8.3f}' for v in pt)
    _check(len(coords) == 24, 'coordinate overflow')
    return line[:30] + coords + '  0.00  0.00' + line[66:]


def prepare(source, header_path):
    """Build the pinned 8BTI CYS285-ALA286-PRO287 refit view; raw source stays untouched."""
    _check(isinstance(source, (bytes, bytearray)), 'source must be bytes')
    _check(hashlib.sha256(source).hexdigest() == SOURCE, 'source identity mismatch')
    with Path(header_path).open('rb') as stream:
        header_bytes = stream.read(2_000_001)
    _verify_header(header_bytes)
    import numpy as np

    lines = bytes(source).decode('ascii').splitlines(True)
    atoms, by_res = _parse_atoms(lines)
    r285 = by_res.get(('A', 285, ' ', 'CYS'))
    r286 = by_res.get(('A', 286, ' ', 'ALA'))
    r287 = by_res.get(('A', 287, ' ', 'PRO'))
    r288 = by_res.get(('A', 288, ' ', 'THR'))
    asn96 = by_res.get(('A', 96, ' ', 'ASN'))
    nag501 = by_res.get(('A', 501, ' ', 'NAG'))
    _check(r285 and r286 and r287 and r288 and asn96 and nag501, 'missing expected 8BTI residues')
    _check('CG' not in r287 and 'CD' not in r287, 'PRO A287 already has CG or CD')
    _check(not any(k[0] == 'A' and 277 < k[1] < 285 for k in by_res), 'unexpected residue inside 278-284 loop break')

    obs_o_n = _dist(r285['O']['xyz'], r287['N']['xyz'])
    obs_phi87 = _dihedral(r286['C']['xyz'], r287['N']['xyz'], r287['CA']['xyz'], r287['C']['xyz'])
    _check(obs_o_n < 2.25 and obs_phi87 > 50.0, 'expected observed 8BTI CYS285 O - PRO287 N strain and positive PRO phi')

    pts, cost = _refit_stub_and_pro(by_res, atoms)
    n85, ca85, cb85, sg85, c85, o85, n86, ca86, cb86, c86, o86, n87, cb87, cg87, cd87 = pts
    ca287, c287, o287 = r287['CA']['xyz'], r287['C']['xyz'], r287['O']['xyz']

    # Strict geometric verification of refitted stub + PRO ring.
    bond_checks = {
        '285:CA-C': (_dist(ca85, c85), 1.525), '285:C-286:N': (_dist(c85, n86), 1.335),
        '286:N-CA': (_dist(n86, ca86), 1.458), '286:CA-C': (_dist(ca86, c86), 1.525),
        '286:C-287:N': (_dist(c86, n87), 1.335), '287:N-CA': (_dist(n87, ca287), 1.466),
        '287:CA-CB': (_dist(ca287, cb87), 1.530), '287:N-CD': (_dist(n87, cd87), 1.473),
        '287:CD-CG': (_dist(cd87, cg87), 1.503), '287:CG-CB': (_dist(cg87, cb87), 1.518),
    }
    for label, (val, ref) in bond_checks.items():
        _check(abs(val - ref) < 0.025, f'bond {label} = {val:.4f} A deviates from {ref}')
    pro_n_sum = (_angle(c86, n87, ca287) + _angle(c86, n87, cd87) + _angle(ca287, n87, cd87))
    _check(358.0 <= pro_n_sum <= 360.1 and _plane_max_dev([c86, n87, ca287, cd87]) < 0.05,
           f'PRO A287 N nonplanar (sum={pro_n_sum:.2f})')
    om85 = _dihedral(ca85, c85, n86, ca86)
    om86 = _dihedral(ca86, c86, n87, ca287)
    phi87 = _dihedral(c86, n87, ca287, c287)
    psi87 = _dihedral(n87, ca287, c287, r288['N']['xyz'])
    _check(abs(abs(om85) - 180.0) < 10.0 and abs(abs(om86) - 180.0) < 10.0, f'non-trans omega ({om85:.1f}, {om86:.1f})')
    _check(-85.0 < phi87 < -45.0, f'PRO A287 phi={phi87:.1f} outside canonical L-PRO range')
    vols = {
        '285': float(np.cross(n85 - ca85, c85 - ca85) @ (cb85 - ca85)),
        '286': float(np.cross(n86 - ca86, c86 - ca86) @ (cb86 - ca86)),
        '287': float(np.cross(n87 - ca287, c287 - ca287) @ (cb87 - ca287)),
    }
    _check(all(v > 2.0 for v in vols.values()), f'invalid L-chirality volumes: {vols}')
    new_o_n = _dist(o85, n87)
    _check(new_o_n > 3.0, f'CYS285 O - PRO287 N still too close ({new_o_n:.3f} A)')

    # Check nonbonded clearance of all 15 moved/added atoms against every untouched heavy atom (excluding 1-2/1-3).
    move_set = set(MOVE_KEYS)
    all_fixed = [a for a in atoms.values() if a['element'] != 'H' and (a['resseq'], a['name']) not in move_set]
    excl_123 = {
        (287, 'N'): {(287, 'CA'), (287, 'C'), (287, 'O')},
        (287, 'CB'): {(287, 'CA'), (287, 'C')},
        (287, 'CG'): {(287, 'CA'), (287, 'C')},
        (287, 'CD'): {(287, 'CA'), (287, 'C')},
        (286, 'C'): {(287, 'CA')},
        (286, 'O'): {(287, 'CA')},
    }
    full_keys = list(MOVE_KEYS) + [(287, 'CG'), (287, 'CD')]
    min_ext = math.inf
    for key_m, pt in zip(full_keys, pts):
        ex = excl_123.get(key_m, set())
        for a in all_fixed:
            if (a['resseq'], a['name']) in ex:
                continue
            d = _dist(pt, a['xyz'])
            _check(d > MIN_HEAVY_CLEARANCE,
                   f'refitted {key_m} clashes with {a["resname"]}{a["resseq"]}:{a["name"]} ({d:.3f} A)')
            if d < min_ext:
                min_ext = d

    mod_lines = list(lines)
    adjusted = []
    res_lookup = {285: r285, 286: r286, 287: r287}
    for (resseq, name), pt in zip(MOVE_KEYS, pts[:13]):
        rec = res_lookup[resseq][name]
        mod_lines[rec['idx']] = _update_xyz(mod_lines[rec['idx']], pt)
        adjusted.append(dict(
            serial=rec['serial'], chain='A', resseq=resseq, resname=rec['resname'],
            name=name, element=rec['element'],
            before_xyz=[round(float(v), 3) for v in rec['xyz']],
            after_xyz=[round(float(v), 3) for v in pt],
            shift_A=round(_dist(rec['xyz'], pt), 4),
            reason='local restrained refit of unanchored 285-286 stub + PRO A287 ring closure',
        ))

    max_serial = max(atoms)
    _check(max_serial + 2 <= 99999, 'serial overflow')
    cg_ser, cd_ser = max_serial + 1, max_serial + 2
    cb_idx = r287['CB']['idx']
    cg_line = f'ATOM  {cg_ser:5d}  CG  PRO A 287    ' + ''.join(f'{v:8.3f}' for v in cg87) + '  0.00  0.00           C  \n'
    cd_line = f'ATOM  {cd_ser:5d}  CD  PRO A 287    ' + ''.join(f'{v:8.3f}' for v in cd87) + '  0.00  0.00           C  \n'
    mod_lines[cb_idx + 1:cb_idx + 1] = [cg_line, cd_line]

    view = ''.join(mod_lines).encode('ascii')
    obs_heavy = sum(1 for a in atoms.values() if a['element'] != 'H')
    record = dict(
        policy=POLICY,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        model_input_sha256=hashlib.sha256(view).hexdigest(),
        refit_cost=round(cost, 4),
        observed_cys285_o_pro287_n_A=round(obs_o_n, 4),
        modeled_cys285_o_pro287_n_A=round(new_o_n, 4),
        observed_pro287_phi_deg=round(obs_phi87, 2),
        modeled_pro287_phi_deg=round(phi87, 2),
        modeled_pro287_psi_deg=round(psi87, 2),
        modeled_omega_285_286_deg=round(om85, 2),
        modeled_omega_286_287_deg=round(om86, 2),
        pro287_n_angle_sum_deg=round(pro_n_sum, 2),
        chiral_volumes_A3={k: round(v, 4) for k, v in vols.items()},
        min_external_heavy_clearance_A=round(min_ext, 4),
        asn96_nag501_distance_A=round(_dist(asn96['ND2']['xyz'], nag501['C1']['xyz']), 4),
        untouched_observed_heavy_atoms=obs_heavy - len(adjusted),
        adjusted_atoms=adjusted,
        added_atoms=[
            dict(serial=cg_ser, chain='A', resseq=287, resname='PRO', name='CG', element='C',
                 xyz=[round(float(v), 3) for v in cg87], reason='PRO A287 pyrrolidine ring completion'),
            dict(serial=cd_ser, chain='A', resseq=287, resname='PRO', name='CD', element='C',
                 xyz=[round(float(v), 3) for v in cd87], reason='PRO A287 pyrrolidine ring completion'),
        ],
        bonds_A={k: round(v, 4) for k, (v, _) in bond_checks.items()},
        limitations='Opt-in pinned experimental local refit of high-B unanchored N-terminal stub '
                    'CYS A285 - ALA A286 (after missing loop 278-284) and PRO A287 ring closure; '
                    'not crystal-preserving; no ligand coordinates or docking scores used',
    )
    return view, record


def validate(raw_source, selected, working, text, serial_map, bonds, metadata, parents, glycans, record):
    """Independently verify raw heavy accounting, PRO A287 ring graph, ASN-NAG glycan, and contacts."""
    _check(hashlib.sha256(raw_source).hexdigest() == SOURCE, 'raw source identity mismatch')
    raw_atoms, _ = _parse_atoms(raw_source.decode('ascii').splitlines(True))
    sel_atoms, _ = _parse_atoms(selected.decode('ascii').splitlines(True))
    out = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}

    adj_by_ser = {item['serial']: tuple(item['after_xyz']) for item in record['adjusted_atoms']}
    add_by_ser = {item['serial']: tuple(item['xyz']) for item in record['added_atoms']}
    _check(len(adj_by_ser) == 13 and len(add_by_ser) == 2, 'unexpected adjusted/added counts')

    for s, atom in raw_atoms.items():
        if atom['element'] == 'H' or s not in sel_atoms:
            continue
        _check(s in serial_map, f'missing retained raw heavy atom {s}')
        exp_xyz = pi.xyz(out[serial_map[s]])
        if s in adj_by_ser:
            _check(exp_xyz == adj_by_ser[s], f'adjusted atom {s} coordinate mismatch')
        else:
            _check(exp_xyz == tuple(round(float(v), 3) for v in atom['xyz']),
                   f'untouched observed heavy atom {s} moved')
    for s, xyz_exp in add_by_ser.items():
        _check(s in serial_map and pi.xyz(out[serial_map[s]]) == xyz_exp, f'added atom {s} mismatch')

    # Verify PRO A287 5-membered ring + peptide bonds (285-286-287-288) and NO fake bond across 278-284!
    def res_out(resname, resseq):
        tag = f'{resname:<3} A{resseq:4d} '
        return {out[s][12:16].strip(): s for s in out if out[s][17:27] == tag and out[s][77:].strip() not in ('H', 'HD')}

    c285 = res_out('CYS', 285)
    a286 = res_out('ALA', 286)
    p287 = res_out('PRO', 287)
    t288 = res_out('THR', 288)
    _check({'N', 'CA', 'C', 'O', 'CB', 'CG', 'CD'} <= p287.keys(), 'PRO A287 incomplete after export')
    for a_s, b_s in (
        (c285['C'], a286['N']), (a286['C'], p287['N']), (p287['C'], t288['N']),
        (p287['N'], p287['CA']), (p287['CA'], p287['CB']), (p287['CB'], p287['CG']),
        (p287['CG'], p287['CD']), (p287['CD'], p287['N']),
    ):
        _check(bonds.get(tuple(sorted((a_s, b_s)))) == ('single', False), 'missing PRO A287 ring or peptide bond')
    # CYS A285 N must have only CA as heavy neighbor (no fake bond across 278-284 loop break).
    n285_heavy = {b if a == c285['N'] else a for a, b in bonds if c285['N'] in (a, b)} - set(parents.keys())
    _check(n285_heavy == {c285['CA']}, f'CYS A285 N has unexpected heavy bond: {n285_heavy}')
    # PRO A287 N has 0 polar H (tertiary amide nitrogen).
    _check(not any(p == p287['N'] for p in parents.values()), 'PRO A287 N must not carry polar H')

    # Verify ASN A96 - NAG A501 glycan link preserved untouched (fdprep_glycan merges NAG into ASN A96 composite).
    _check(len(glycans) == 1 and glycans[0]['asn'] == 'ASN A  96 ', 'ASN A96 glycan missing or altered')
    asn96_raw = {a['name']: serial_map[s] for s, a in raw_atoms.items()
                 if a['element'] != 'H' and a['chain'] == 'A' and a['resseq'] == 96 and a['resname'] == 'ASN'}
    nag501_raw = {a['name']: serial_map[s] for s, a in raw_atoms.items()
                  if a['element'] != 'H' and a['chain'] == 'A' and a['resseq'] == 501 and a['resname'] == 'NAG'}
    _check(len(nag501_raw) == 14, f'NAG A501 heavy count {len(nag501_raw)} != 14')
    _check(bonds.get(tuple(sorted((asn96_raw['ND2'], nag501_raw['C1'])))) == ('single', False),
           'missing exported ASN A96 ND2 - NAG A501 C1 glycosidic bond')
    gly_d = math.dist(pi.xyz(out[asn96_raw['ND2']]), pi.xyz(out[nag501_raw['C1']]))
    _check(1.35 < gly_d < 1.55, f'ASN A96 - NAG A501 bond length {gly_d:.3f} A out of bounds')

    # Verify post-export clearances for added PRO A287 CG/CD against all external atoms + polar H.
    p287_members = set(p287.values()) | {h for h, p in parents.items() if p in p287.values()}
    for name in ('CG', 'CD'):
        pt = pi.xyz(out[p287[name]])
        for other_s, line in out.items():
            if other_s in p287_members or (name == 'CD' and other_s == a286['C']):
                continue
            cutoff = MIN_H_CLEARANCE if line[77:].strip() in ('H', 'HD') else MIN_HEAVY_CLEARANCE
            d = math.dist(pt, pi.xyz(line))
            _check(d > cutoff, f'post-export clash at PRO A287 {name} vs serial {other_s} ({d:.3f} A)')
