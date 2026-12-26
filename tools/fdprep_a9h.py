"""Opt-in pinned 7A9H_TPP ALA B63 HA chirality + GLY B222 chain-break hypothesis.

Experimental and independent of strict default preparation.  In 7A9H_TPP:

1. ALA B63 lacks CB (confirmed in 7A9H.cif _pdbx_unobs_or_zero_occ_atoms), and
   its deposited explicit HA has inverted L-amino-acid chirality: signed volume
   (N-CA) x (C-CA) . (HA-CA) = +1.748 A^3 versus -1.773 / -1.762 A^3 at
   ALA A63 / ALA B64, placing HA 0.537 A from the L-CB arm and causing a 1.52 A
   collision during standard side-chain repair.
2. GLY B222 follows an unobserved 17-residue loop (B205-B221) and lacks both N
   and CA (only C and O are deposited; confirmed in 7A9H.cif).

This module preserves raw source.pdb untouched and keeps every observed heavy
atom in 7A9H_TPP unchanged:
- Repositions only ALA B63 HA to the canonical L-HA tetrahedral position
  derived from observed ALA B63 (N, CA, C), recording exact before/after
  coordinates and signed volumes.
- Reconstructs GLY B222 CA uniquely in the observed GLY B222 C(=O) - GLY B223 N
  peptide plane, and GLY B222 N on an explicitly selected clash-free psi
  torsion branch (N-CA-C-N223) with NO peptide bond across the B205-B221 break.
- Downstream --repair-sidechains completes THR A65, ALA B63 CB, and SER B204.

No ligand coordinates or docking scores are read.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = '1215f7f0d9443a3533662878e936da0d21ea85296344f83e81e358540d6b9e0d'
HEADER = '80d38585679d7f0f1f1375312ef217013e5b248a501d008e06a3cf0559aec590'
POLICY = 'pb2-7a9h-ha-gly222-v1'
CA_C = 1.516
CA_C_N = 116.2
N_CA = 1.458
N_CA_C = 112.5
HA_LEN = 0.990
HEAVY_CLEARANCE = 2.50
H_CLEARANCE = 2.00
PSI_GRID = tuple(range(-180, 180, 30))


def _check(condition, message):
    if not condition:
        raise ValueError('7A9H: ' + message)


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


def _signed_vol(n_xyz, ca_xyz, c_xyz, fourth_xyz):
    import numpy as np
    return float(np.cross(n_xyz - ca_xyz, c_xyz - ca_xyz) @ (fourth_xyz - ca_xyz))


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
    text = header_bytes.decode('ascii')
    _check('data_7A9H' in text, 'mmCIF entry is not 7A9H')
    _check('_pdbx_unobs_or_zero_occ_atoms.auth_atom_id' in text, 'missing unobserved atoms table')
    for token in ('BBB ALA 63  ? CB', 'BBB GLY 222 ? N', 'BBB GLY 222 ? CA'):
        _check(token in text, f'header missing expected unobserved atom record: {token}')


def _canonical_l_ha(n_xyz, ca_xyz, c_xyz, length=HA_LEN):
    """Build canonical L-amino-acid HA with negative signed volume (N-CA)x(C-CA).(HA-CA) < 0."""
    import numpy as np
    un = _unit(n_xyz - ca_xyz)
    uc = _unit(c_xyz - ca_xyz)
    bis = _unit(-(un + uc))
    # Normal pointing in the negative signed-volume direction (opposite to L-CB).
    normal = -_unit(np.cross(un, uc))
    # Exact tetrahedral bisector angle from N/C plane: cos(54.7356 deg) along bis, sin along normal.
    half = math.radians(54.7356)
    direction = _unit(math.cos(half) * bis + math.sin(half) * normal)
    ha = np.round(ca_xyz + length * direction, 3)
    vol = _signed_vol(n_xyz, ca_xyz, c_xyz, ha)
    _check(vol < -1.2, f'computed HA signed volume not L-canonical: {vol:.3f}')
    return ha, vol


def _planar_ca(c_xyz, o_xyz, next_n_xyz):
    """Place GLY B222 CA in the observed peptide plane C(=O)-N(223)."""
    import numpy as np
    u_co = _unit(o_xyz - c_xyz)
    u_cn = _unit(next_n_xyz - c_xyz)
    w_perp = _unit(u_co - float(np.dot(u_co, u_cn)) * u_cn)
    th = math.radians(CA_C_N)
    ca = np.round(c_xyz + CA_C * (math.cos(th) * u_cn - math.sin(th) * w_perp), 3)
    return ca


def branch_id(psi_deg):
    sign = '+' if psi_deg >= 0 else '-'
    return f'psi{sign}{abs(psi_deg):03d}'


def parse_branch_id(label):
    if not isinstance(label, str) or len(label) != 7 or not label.startswith(('psi+', 'psi-')):
        raise ValueError(f'7A9H: invalid branch label {label!r}; expected e.g. psi-150 or psi+030')
    val = int(label[3:])
    if val not in PSI_GRID:
        raise ValueError(f'7A9H: branch {label!r} outside pinned psi grid')
    return val


def _scan_psi_grid(atoms, b222_c, b222_o, b223_n, ca222):
    import numpy as np
    heavy_other = [a for a in atoms.values()
                   if a['element'] != 'H' and not (a['chain'] == 'B' and a['resseq'] == 222)]
    h_other = [a for a in atoms.values()
               if a['element'] == 'H' and not (a['chain'] == 'B' and a['resseq'] == 222)]
    grid = []
    for psi in PSI_GRID:
        n222 = np.round(_place(b223_n, b222_c, ca222, N_CA, N_CA_C, float(psi)), 3)
        dh, ah = min((_dist(n222, a['xyz']), a) for a in heavy_other)
        dd, ad = min((_dist(n222, a['xyz']), a) for a in h_other)
        ok = dh > HEAVY_CLEARANCE and dd > H_CLEARANCE
        grid.append(dict(
            branch=branch_id(psi),
            psi_deg=psi,
            xyz=[round(float(v), 3) for v in n222],
            nearest_heavy_A=round(dh, 4),
            nearest_heavy=f'{ah["chain"]}:{ah["resname"]}{ah["resseq"]}:{ah["name"]}',
            nearest_h_A=round(dd, 4),
            nearest_h=f'{ad["chain"]}:{ad["resname"]}{ad["resseq"]}:{ad["name"]}',
            accepted=ok,
        ))
    return grid


def prepare(source, header_path, branch):
    """Build the pinned 7A9H ALA B63 HA + GLY B222 CA/N view; raw source stays untouched."""
    _check(isinstance(source, (bytes, bytearray)), 'source must be bytes')
    _check(hashlib.sha256(source).hexdigest() == SOURCE, 'source identity mismatch')
    psi_deg = parse_branch_id(branch)
    with Path(header_path).open('rb') as stream:
        header_bytes = stream.read(2_000_001)
    _verify_header(header_bytes)
    import numpy as np

    lines = bytes(source).decode('ascii').splitlines(True)
    atoms, by_res = _parse_atoms(lines)
    b63 = by_res.get(('B', 63, ' ', 'ALA'))
    a63 = by_res.get(('A', 63, ' ', 'ALA'))
    b204 = by_res.get(('B', 204, ' ', 'SER'))
    b222 = by_res.get(('B', 222, ' ', 'GLY'))
    b223 = by_res.get(('B', 223, ' ', 'GLY'))
    _check(b63 and a63 and b204 and b222 and b223, 'missing expected 7A9H anchor residues')
    _check('CB' not in b63 and 'HA' in b63, 'unexpected ALA B63 atom inventory')
    _check(set(b222.keys()) == {'C', 'O'}, f'unexpected GLY B222 atom inventory: {sorted(b222)}')
    # Verify B205-B221 unobserved chain break (no residue between 204 and 222 on chain B).
    _check(not any(k[0] == 'B' and 204 < k[1] < 222 for k in by_res), 'unexpected residue inside B205-B221 break')

    # 1. Verify and fix inverted ALA B63 HA.
    obs_ha_vol = _signed_vol(b63['N']['xyz'], b63['CA']['xyz'], b63['C']['xyz'], b63['HA']['xyz'])
    ref_ha_vol = _signed_vol(a63['N']['xyz'], a63['CA']['xyz'], a63['C']['xyz'], a63['HA']['xyz'])
    _check(obs_ha_vol > 1.5 and ref_ha_vol < -1.5,
           f'unexpected ALA B63/A63 HA chirality ({obs_ha_vol:.3f} / {ref_ha_vol:.3f})')
    new_ha, new_ha_vol = _canonical_l_ha(b63['N']['xyz'], b63['CA']['xyz'], b63['C']['xyz'])
    other_heavy_b63 = [a for a in atoms.values()
                       if a['element'] != 'H' and not (a['chain'] == 'B' and a['resseq'] == 63)]
    ha_nearest_heavy = min(_dist(new_ha, a['xyz']) for a in other_heavy_b63)
    _check(ha_nearest_heavy > 2.20, f'repositioned ALA B63 HA too close to heavy atom ({ha_nearest_heavy:.3f} A)')

    # 2. Construct GLY B222 CA in peptide plane and N on the requested psi branch.
    c222, o222, n223 = b222['C']['xyz'], b222['O']['xyz'], b223['N']['xyz']
    _check(1.20 < _dist(c222, o222) < 1.32 and 1.25 < _dist(c222, n223) < 1.42,
           'GLY B222-B223 peptide anchor geometry out of range')
    ca222 = _planar_ca(c222, o222, n223)
    ca_heavy_other = [a for a in atoms.values()
                      if a['element'] != 'H' and not (a['chain'] == 'B' and a['resseq'] == 222)
                      and not (a['chain'] == 'B' and a['resseq'] == 223 and a['name'] == 'N')]
    ca_nearest_heavy = min(_dist(ca222, a['xyz']) for a in ca_heavy_other)
    _check(ca_nearest_heavy > HEAVY_CLEARANCE, f'GLY B222 CA clashes ({ca_nearest_heavy:.3f} A)')

    grid = _scan_psi_grid(atoms, c222, o222, n223, ca222)
    cell = next((g for g in grid if g['psi_deg'] == psi_deg), None)
    _check(cell is not None and cell['accepted'], f'branch {branch} rejected for steric clearance')
    n222 = np.array(cell['xyz'], dtype=float)
    _check(_dist(b204['C']['xyz'], n222) > 5.0, 'GLY B222 N unexpectedly approaches SER B204 C (loop break)')

    max_serial = max(atoms)
    _check(max_serial + 2 <= 99999, 'serial overflow')
    n_serial, ca_serial = max_serial + 1, max_serial + 2

    mod_lines = list(lines)
    ha_idx = b63['HA']['idx']
    ha_coords = ''.join(f'{v:8.3f}' for v in new_ha)
    mod_lines[ha_idx] = mod_lines[ha_idx][:30] + ha_coords + '  0.00  0.00' + mod_lines[ha_idx][66:]

    c_idx = b222['C']['idx']
    n_line = f'ATOM  {n_serial:5d}  N   GLY B 222    ' + ''.join(f'{v:8.3f}' for v in n222) + '  0.00  0.00           N  \n'
    ca_line = f'ATOM  {ca_serial:5d}  CA  GLY B 222    ' + ''.join(f'{v:8.3f}' for v in ca222) + '  0.00  0.00           C  \n'
    mod_lines[c_idx:c_idx] = [n_line, ca_line]

    view = ''.join(mod_lines).encode('ascii')
    total_obs_heavy = sum(1 for a in atoms.values() if a['element'] != 'H')
    record = dict(
        policy=POLICY,
        branch=branch,
        psi_deg=psi_deg,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        model_input_sha256=hashlib.sha256(view).hexdigest(),
        untouched_observed_heavy_atoms=total_obs_heavy,
        adjusted_atoms=[dict(
            serial=b63['HA']['serial'],
            chain='B',
            resseq=63,
            resname='ALA',
            name='HA',
            element='H',
            before_xyz=[round(float(v), 3) for v in b63['HA']['xyz']],
            after_xyz=[round(float(v), 3) for v in new_ha],
            shift_A=round(_dist(b63['HA']['xyz'], new_ha), 4),
            before_signed_volume_A3=round(obs_ha_vol, 4),
            after_signed_volume_A3=round(new_ha_vol, 4),
            ref_A63_signed_volume_A3=round(ref_ha_vol, 4),
            nearest_heavy_A=round(ha_nearest_heavy, 4),
            reason='reposition inverted D-like HA to canonical L-HA tetrahedral arm before L-CB modeling',
        )],
        added_atoms=[
            dict(serial=n_serial, chain='B', resseq=222, resname='GLY', name='N', element='N',
                 xyz=[round(float(v), 3) for v in n222],
                 nearest_heavy_A=cell['nearest_heavy_A'], nearest_h_A=cell['nearest_h_A'],
                 reason=f'explicit chain-break psi={psi_deg} deg hypothesis after unobserved loop B205-B221 (no loop bridging)'),
            dict(serial=ca_serial, chain='B', resseq=222, resname='GLY', name='CA', element='C',
                 xyz=[round(float(v), 3) for v in ca222],
                 nearest_heavy_A=round(ca_nearest_heavy, 4),
                 reason='planar peptide reconstruction from observed GLY B222 C(=O) - GLY B223 N'),
        ],
        geometry=dict(
            b222_n_ca_A=round(_dist(n222, ca222), 4),
            b222_ca_c_A=round(_dist(ca222, c222), 4),
            b222_n_ca_c_deg=round(_angle(n222, ca222, c222), 2),
            b222_ca_c_o_deg=round(_angle(ca222, c222, o222), 2),
            b222_ca_c_n223_deg=round(_angle(ca222, c222, n223), 2),
            b222_omega_deg=round(_dihedral(ca222, c222, n223, b223['CA']['xyz']), 2),
            b222_psi_deg=round(_dihedral(n222, ca222, c222, n223), 2),
            b204_c_to_b222_n_A=round(_dist(b204['C']['xyz'], n222), 3),
        ),
        psi_grid=grid,
        accepted_branches=sum(1 for g in grid if g['accepted']),
        tested_branches=len(grid),
        limitations='Opt-in pinned experimental hypothesis: ALA B63 HA chirality correction and '
                    'explicit GLY B222 chain-break orientation after unobserved loop B205-B221; '
                    'no loop bridging; no ligand coordinates or docking scores used',
    )
    return view, record


def validate(raw_source, working, text, serial_map, bonds, metadata, parents, record):
    """Independently verify raw heavy preservation, ALA B63 L-CB, GLY B222 chain break, and contacts."""
    import numpy as np
    _check(hashlib.sha256(raw_source).hexdigest() == SOURCE, 'raw source identity mismatch')
    raw_atoms, _ = _parse_atoms(raw_source.decode('ascii').splitlines(True))
    out = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}

    # 1. Every observed heavy atom from raw_source must appear unchanged in exported PDBQT.
    raw_heavy = {s: a for s, a in raw_atoms.items() if a['element'] != 'H'}
    for old_s, atom in raw_heavy.items():
        _check(old_s in serial_map, f'missing raw heavy atom {old_s}')
        exp_xyz = pi.xyz(out[serial_map[old_s]])
        _check(exp_xyz == tuple(round(float(v), 3) for v in atom['xyz']),
               f'observed raw heavy atom {old_s} moved')

    # 2. Verify ALA B63 has modeled L-CB with positive signed volume and canonical CA-CB bond.
    b63_out = {out[s][12:16].strip(): s for s in out if out[s][17:27] == 'ALA B  63 ' and out[s][77:].strip() not in ('H', 'HD')}
    _check({'N', 'CA', 'C', 'O', 'CB'} <= b63_out.keys(), 'ALA B63 missing modeled CB')
    b63_vol = _signed_vol(*(np.array(pi.xyz(out[b63_out[k]])) for k in ('N', 'CA', 'C', 'CB')))
    _check(b63_vol > 2.0, f'ALA B63 modeled CB chirality invalid: {b63_vol:.3f}')
    cb_len = math.dist(pi.xyz(out[b63_out['CA']]), pi.xyz(out[b63_out['CB']]))
    _check(1.45 < cb_len < 1.60, f'ALA B63 CA-CB length {cb_len:.3f} A out of bounds')
    _check(bonds.get(tuple(sorted((b63_out['CA'], b63_out['CB'])))) == ('single', False), 'missing ALA B63 CA-CB bond')

    # 3. Verify GLY B222 N and CA coordinates, peptide bond to B223, and NO fake bond across B205-B221!
    added_by_name = {item['name']: item for item in record['added_atoms']}
    b222_out = {out[s][12:16].strip(): s for s in out if out[s][17:27] == 'GLY B 222 ' and out[s][77:].strip() not in ('H', 'HD')}
    b223_out = {out[s][12:16].strip(): s for s in out if out[s][17:27] == 'GLY B 223 ' and out[s][77:].strip() not in ('H', 'HD')}
    _check(set(b222_out.keys()) == {'N', 'CA', 'C', 'O'}, f'GLY B222 heavy set mismatch: {sorted(b222_out)}')
    for name in ('N', 'CA'):
        s = b222_out[name]
        _check(pi.xyz(out[s]) == tuple(added_by_name[name]['xyz']), f'GLY B222 {name} coordinate mismatch')
    n_s, ca_s, c_s, o_s = b222_out['N'], b222_out['CA'], b222_out['C'], b222_out['O']
    n_neighbors = {b if a == n_s else a for a, b in bonds if n_s in (a, b)}
    n_heavy_neighbors = n_neighbors - set(parents.keys())
    _check(n_heavy_neighbors == {ca_s}, f'GLY B222 N must bond ONLY to CA (no loop bridging), got {n_heavy_neighbors}')
    _check(bonds.get(tuple(sorted((n_s, ca_s)))) == ('single', False), 'missing GLY B222 N-CA bond')
    _check(bonds.get(tuple(sorted((ca_s, c_s)))) == ('single', False), 'missing GLY B222 CA-C bond')
    _check(bonds.get(tuple(sorted((c_s, b223_out['N'])))) == ('single', False), 'missing GLY B222-B223 peptide bond')

    # 4. Check post-export clearances for added GLY B222 N/CA against all other atoms.
    b222_members = set(b222_out.values()) | {h for h, p in parents.items() if p in b222_out.values()}
    for name in ('N', 'CA'):
        s = b222_out[name]
        pt = pi.xyz(out[s])
        for other_s, line in out.items():
            if other_s in b222_members:
                continue
            if name == 'CA' and other_s == b223_out['N']:
                continue
            cutoff = H_CLEARANCE if line[77:].strip() in ('H', 'HD') else HEAVY_CLEARANCE
            d = math.dist(pt, pi.xyz(line))
            _check(d > cutoff, f'post-export clash at GLY B222 {name} vs serial {other_s} ({d:.3f} A)')
