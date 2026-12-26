"""Opt-in pinned 7WKL_CAQ LYS A109 side-chain transfer hypothesis.

Experimental and independent of strict default preparation.  In 7WKL_CAQ,
observed LYS A109 NZ approaches ASP A113 OD2 to 1.382 A with no LINK/CONECT
(flagged in REMARK 500 as a close contact), whereas homologous chains B, C,
and D place LYS 109 NZ 3.78-4.06 A from ASP 113 OD2 with nearly identical
local backbone geometry (residues 108-114 RMS < 0.05 A).

This module preserves raw source.pdb untouched, keeps LYS A109 backbone
(N, CA, C, O) and CB plus all of ASP A113 and every other heavy atom in the
structure unchanged, and reconstructs only LYS A109 CG, CD, CE, NZ from an
explicitly requested homologous donor chain (B, C, or D) using exact internal
coordinates (bond lengths, bond angles, chi1-chi4).  No ligand coordinates or
docking scores are read.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = 'e72ef89111caabe7b471e2e7e37e277611e2c1b099e48c61129abeff0cc4e12d'
HEADER = '46fe49c8b60039b53cd39c1ca19662895de882ebeee3f7d04c21657eff3e145e'
POLICY = 'pb2-7wkl-lys109-transfer-v1'
BRANCHES = ('B', 'C', 'D')
MOVED_ATOMS = ('CG', 'CD', 'CE', 'NZ')
WINDOW = range(108, 115)
MAX_BACKBONE_RMS = 0.15
MIN_HEAVY_CLEARANCE = 2.50
MIN_H_CLEARANCE = 1.60


def _check(condition, message):
    if not condition:
        raise ValueError('7WKL: ' + message)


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


def _place(a, b, c, length, angle_deg, torsion_deg):
    import numpy as np
    bc = _unit(c - b)
    n = _unit(np.cross(b - a, bc))
    m = np.cross(n, bc)
    th, tt = math.radians(angle_deg), math.radians(torsion_deg)
    return c + length * (-math.cos(th) * bc
                         + math.sin(th) * (math.cos(tt) * m + math.sin(tt) * n))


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
            charge=line[78:80].strip(),
            line=line,
        )
        atoms[serial] = rec
        by_res.setdefault((rec['chain'], rec['resseq'], rec['icode'], rec['resname']), {})[rec['name']] = rec
    return atoms, by_res


def _verify_header(header_bytes):
    _check(hashlib.sha256(header_bytes).hexdigest() == HEADER, 'header identity mismatch')
    lines = header_bytes.decode('ascii').splitlines()
    _check(any(l.startswith('HEADER') and l[62:66].strip() == '7WKL' for l in lines), 'HEADER entry is not 7WKL')
    _check(any(l.startswith('REMARK 500') and 'NZ   LYS A   109' in l and 'OD2  ASP A   113' in l
               for l in lines), 'missing REMARK 500 close contact for LYS A109 / ASP A113')
    for l in lines:
        if l.startswith(('LINK  ', 'SSBOND')):
            _check(not (('LYS A 109' in l or 'LYS A  109' in l) and ('ASP A 113' in l or 'ASP A  113' in l)),
                   'unexpected LINK/SSBOND between LYS A109 and ASP A113')


def _kabsch_rms(x_donor, x_target):
    import numpy as np
    xd = x_donor - x_donor.mean(axis=0)
    xt = x_target - x_target.mean(axis=0)
    u, _, vt = np.linalg.svd(xd.T @ xt)
    rot = u @ np.diag([1.0, 1.0, float(np.linalg.det(u @ vt))]) @ vt
    err = np.linalg.norm(xd @ rot - xt, axis=1)
    return float(np.sqrt(np.mean(err ** 2))), float(err.max())


def _backbone_window(by_res, chain):
    import numpy as np
    coords = []
    seq = []
    for resseq in WINDOW:
        matches = [k for k in by_res if k[0] == chain and k[1] == resseq and k[2] == ' ']
        _check(len(matches) == 1, f'missing or ambiguous residue {chain}{resseq}')
        key = matches[0]
        seq.append(key[3])
        res = by_res[key]
        for name in ('N', 'CA', 'C', 'O'):
            _check(name in res and res[name]['occ'] > 0, f'missing backbone {chain}{resseq}:{name}')
            coords.append(res[name]['xyz'])
    return seq, np.array(coords)


def _format_updated_line(line, xyz_vec):
    coords = ''.join(f'{v:8.3f}' for v in xyz_vec)
    _check(len(coords) == 24, 'coordinate overflow')
    return line[:30] + coords + '  0.00  0.00' + line[66:]


def _chiral_volume(res):
    import numpy as np
    ca = res['CA']['xyz']
    return float(np.cross(res['N']['xyz'] - ca, res['C']['xyz'] - ca) @ (res['CB']['xyz'] - ca))


def prepare(source, header_path, donor):
    """Build the pinned 7WKL LYS A109 side-chain transfer view; raw source stays untouched."""
    _check(isinstance(source, (bytes, bytearray)), 'source must be bytes')
    _check(hashlib.sha256(source).hexdigest() == SOURCE, 'source identity mismatch')
    _check(donor in BRANCHES, f'unsupported donor chain {donor!r}; expected one of {BRANCHES}')
    with Path(header_path).open('rb') as stream:
        header_bytes = stream.read(2_000_001)
    _verify_header(header_bytes)
    import numpy as np

    lines = bytes(source).decode('ascii').splitlines(True)
    atoms, by_res = _parse_atoms(lines)
    a109 = by_res.get(('A', 109, ' ', 'LYS'))
    a113 = by_res.get(('A', 113, ' ', 'ASP'))
    d109 = by_res.get((donor, 109, ' ', 'LYS'))
    d113 = by_res.get((donor, 113, ' ', 'ASP'))
    _check(a109 and a113 and d109 and d113, 'missing LYS 109 or ASP 113 site')

    # Verify absence of source CONECT on LYS A109 / ASP A113.
    site_serials = {a['serial'] for a in (*a109.values(), *a113.values())}
    for line in lines:
        if line.startswith('CONECT'):
            c_ids = {int(line[k:k + 5]) for k in range(6, len(line.rstrip()), 5) if line[k:k + 5].strip()}
            _check(not site_serials.intersection(c_ids), 'explicit CONECT on LYS A109 or ASP A113')

    obs_clash = _dist(a109['NZ']['xyz'], a113['OD2']['xyz'])
    donor_sep = _dist(d109['NZ']['xyz'], d113['OD2']['xyz'])
    _check(obs_clash < 1.50, f'expected observed LYS A109 NZ - ASP A113 OD2 clash, got {obs_clash:.3f} A')
    _check(donor_sep > 3.50, f'donor chain {donor} NZ - OD2 too close: {donor_sep:.3f} A')

    seq_a, bb_a = _backbone_window(by_res, 'A')
    seq_d, bb_d = _backbone_window(by_res, donor)
    _check(seq_a == seq_d, 'local backbone sequence mismatch')
    bb_rms, bb_max = _kabsch_rms(bb_d, bb_a)
    _check(bb_rms < MAX_BACKBONE_RMS, f'backbone fit RMS {bb_rms:.4f} >= {MAX_BACKBONE_RMS}')

    # Reconstruct CG, CD, CE, NZ from A109 N/CA/CB using donor internal coordinates.
    pts = {'N': a109['N']['xyz'], 'CA': a109['CA']['xyz'], 'CB': a109['CB']['xyz']}
    donor_internal = []
    for p1, p2, p3, p4 in (
        ('N', 'CA', 'CB', 'CG'),
        ('CA', 'CB', 'CG', 'CD'),
        ('CB', 'CG', 'CD', 'CE'),
        ('CG', 'CD', 'CE', 'NZ'),
    ):
        length = _dist(d109[p3]['xyz'], d109[p4]['xyz'])
        theta = _angle(d109[p2]['xyz'], d109[p3]['xyz'], d109[p4]['xyz'])
        torsion = _dihedral(d109[p1]['xyz'], d109[p2]['xyz'], d109[p3]['xyz'], d109[p4]['xyz'])
        _check(1.43 < length < 1.58 and 105.0 < theta < 118.0, f'donor {donor} internal geometry out of range at {p4}')
        pts[p4] = np.round(_place(pts[p1], pts[p2], pts[p3], length, theta, torsion), 3)
        donor_internal.append(dict(atom=p4, bond_A=round(_dist(pts[p3], pts[p4]), 4),
                                   angle_deg=round(_angle(pts[p2], pts[p3], pts[p4]), 2),
                                   chi_deg=round(_dihedral(pts[p1], pts[p2], pts[p3], pts[p4]), 2)))

    # Check nonbonded clearance against all other heavy atoms and A109 backbone.
    other_heavy = [a for a in atoms.values()
                   if a['element'] != 'H' and not (a['chain'] == 'A' and a['resseq'] == 109)]
    clearances = {}
    for name in MOVED_ATOMS:
        nearest = min((_dist(pts[name], a['xyz']), a) for a in other_heavy)
        _check(nearest[0] > MIN_HEAVY_CLEARANCE,
               f'adjusted LYS A109 {name} clashes with {nearest[1]["chain"]}{nearest[1]["resname"]}{nearest[1]["resseq"]}:{nearest[1]["name"]} ({nearest[0]:.3f} A)')
        clearances[name] = dict(
            nearest_heavy_A=round(nearest[0], 4),
            nearest_atom=f'{nearest[1]["chain"]}:{nearest[1]["resname"]}{nearest[1]["resseq"]}:{nearest[1]["name"]}',
        )
    # Check internal nonbonded distance of distal sidechain against A109 backbone (N, C, O).
    for name in ('CD', 'CE', 'NZ'):
        for bb in ('N', 'C', 'O'):
            _check(_dist(pts[name], a109[bb]['xyz']) > 2.50, f'internal clash LYS A109 {name}-{bb}')
    new_nz_od2 = _dist(pts['NZ'], a113['OD2']['xyz'])
    new_nz_od1 = _dist(pts['NZ'], a113['OD1']['xyz'])
    _check(new_nz_od2 > 3.50 and new_nz_od1 > 2.50, 'adjusted NZ still too close to ASP A113')

    mod_lines = list(lines)
    adjusted = []
    for name in MOVED_ATOMS:
        rec = a109[name]
        before = [round(float(v), 3) for v in rec['xyz']]
        after = [round(float(v), 3) for v in pts[name]]
        mod_lines[rec['idx']] = _format_updated_line(mod_lines[rec['idx']], pts[name])
        adjusted.append(dict(
            serial=rec['serial'],
            chain='A',
            resseq=109,
            resname='LYS',
            name=name,
            element=rec['element'],
            before_xyz=before,
            after_xyz=after,
            shift_A=round(_dist(rec['xyz'], pts[name]), 4),
            reason=f'internal-coordinate transfer from homologous chain {donor} LYS 109',
        ))

    view = ''.join(mod_lines).encode('ascii')
    total_heavy = sum(1 for a in atoms.values() if a['element'] != 'H')
    record = dict(
        policy=POLICY,
        branch=donor,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        model_input_sha256=hashlib.sha256(view).hexdigest(),
        donor_chain=donor,
        backbone_window=[WINDOW.start, WINDOW.stop - 1],
        backbone_sequence=seq_a,
        backbone_fit_rms_A=round(bb_rms, 5),
        backbone_fit_max_A=round(bb_max, 5),
        observed_nz_od2_A=round(obs_clash, 4),
        donor_nz_od2_A=round(donor_sep, 4),
        modeled_nz_od2_A=round(new_nz_od2, 4),
        modeled_nz_od1_A=round(new_nz_od1, 4),
        ca_chiral_volume_A3=round(_chiral_volume(a109), 4),
        untouched_observed_heavy_atoms=total_heavy - len(adjusted),
        adjusted_atoms=adjusted,
        added_atoms=[],
        internal_geometry=donor_internal,
        clearances=clearances,
        limitations='Opt-in pinned experimental chain-transfer hypothesis for LYS A109 CG/CD/CE/NZ; '
                    'not crystal-preserving; no ligand coordinates or docking scores used',
    )
    return view, record


def validate(raw_source, working, text, serial_map, bonds, metadata, parents, record):
    """Independently verify exported coordinates, graph, charges, chirality, and contacts."""
    _check(hashlib.sha256(raw_source).hexdigest() == SOURCE, 'raw source identity mismatch')
    raw_lines = raw_source.decode('ascii').splitlines(True)
    raw_atoms, _ = _parse_atoms(raw_lines)
    out = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}

    adj_by_serial = {item['serial']: tuple(item['after_xyz']) for item in record['adjusted_atoms']}
    _check(len(adj_by_serial) == 4, 'expected exactly 4 adjusted atoms')
    raw_heavy = {s: a for s, a in raw_atoms.items() if a['element'] != 'H'}
    _check(len(serial_map) == len(raw_heavy), 'heavy-atom count mismatch against raw source')

    # Verify EVERY untouched heavy atom matches raw source.pdb exactly, and adjusted match after_xyz.
    for old_s, atom in raw_heavy.items():
        new_s = serial_map[old_s]
        exported_xyz = pi.xyz(out[new_s])
        if atom['chain'] == 'A' and atom['resseq'] in (109, 113):
            _check(out[new_s][12:16].strip() == atom['name'] and out[new_s][17:27] == atom['line'][17:27],
                   f'atom label mismatch at serial {old_s}')
        if old_s in adj_by_serial:
            _check(exported_xyz == adj_by_serial[old_s], f'adjusted atom {old_s} coordinate mismatch')
        else:
            _check(exported_xyz == tuple(round(float(v), 3) for v in atom['xyz']),
                   f'untouched observed atom {old_s} moved')

    # Verify LYS A109 and ASP A113 graph, charges, polar H, and absence of inter-residue bond.
    a109_out = {raw_atoms[s]['name']: serial_map[s] for s in raw_heavy
                if raw_atoms[s]['chain'] == 'A' and raw_atoms[s]['resseq'] == 109}
    a113_out = {raw_atoms[s]['name']: serial_map[s] for s in raw_heavy
                if raw_atoms[s]['chain'] == 'A' and raw_atoms[s]['resseq'] == 113}
    for s1 in a109_out.values():
        for s2 in a113_out.values():
            _check(tuple(sorted((s1, s2))) not in bonds, 'spurious bond between LYS A109 and ASP A113')
    # Check LYS A109 covalent chain CB-CG-CD-CE-NZ
    for a_name, b_name in (('CB', 'CG'), ('CG', 'CD'), ('CD', 'CE'), ('CE', 'NZ')):
        edge = tuple(sorted((a109_out[a_name], a109_out[b_name])))
        _check(bonds.get(edge) == ('single', False), f'missing LYS A109 {a_name}-{b_name} bond')
        d = math.dist(pi.xyz(out[a109_out[a_name]]), pi.xyz(out[a109_out[b_name]]))
        _check(1.43 < d < 1.58, f'exported LYS A109 {a_name}-{b_name} length {d:.3f} A out of bounds')
    nz = a109_out['NZ']
    nz_hs = [h for h, p in parents.items() if p == nz]
    _check(metadata[nz] == (1, 0) and len(nz_hs) == 3, 'LYS A109 NZ must be +1 with 3 polar H')
    asp_charges = [metadata[a113_out[n]][0] for n in ('OD1', 'OD2')]
    _check(sorted(asp_charges) == [-1, 0], 'ASP A113 carboxylate formal charge mismatch')
    _check(not any(p in (a113_out['OD1'], a113_out['OD2']) for p in parents.values()),
           'unexpected polar H on ASP A113 carboxylate')

    # Verify all-pairs clearances for adjusted atoms + NZ hydrogens against exported receptor.
    a109_members = set(a109_out.values()) | {h for h, p in parents.items() if p in a109_out.values()}
    for name in MOVED_ATOMS:
        s = a109_out[name]
        pt = pi.xyz(out[s])
        for other_s, line in out.items():
            if other_s in a109_members:
                continue
            cutoff = MIN_H_CLEARANCE if line[77:].strip() in ('H', 'HD') else MIN_HEAVY_CLEARANCE
            d = math.dist(pt, pi.xyz(line))
            _check(d > cutoff, f'post-export clash at LYS A109 {name} vs serial {other_s} ({d:.3f} A)')
    for h in nz_hs:
        pt = pi.xyz(out[h])
        for other_s, line in out.items():
            if other_s in a109_members:
                continue
            d = math.dist(pt, pi.xyz(line))
            _check(d > 1.50, f'post-export clash at LYS A109 HZ serial {h} vs {other_s} ({d:.3f} A)')
