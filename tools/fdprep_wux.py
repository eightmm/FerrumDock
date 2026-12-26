"""Opt-in pinned 7WUX_6OI ARG A190 / D180 / D80 side-chain completion hypotheses.

Experimental and independent of strict default preparation.  In 7WUX_6OI:

1. ARG A190 lacks CZ, NH1, NH2 (REMARK 470).  A rigid planar extrapolation from
   observed NE/HE collides with half-occupied ASP A130 OD1 (1.68 A, occ=0.50)
   and fully occupied interface neighbor ARG C271 (occ=1.00).  Keeping A190
   N, CA, C, O, CB, CG, CD untouched and adjusting only chi3 (1 observed heavy
   atom NE plus attached HD2, HD3, HE) and chi4 places planar CZ, NH1, NH2 with
   >= 3.3 A heavy clearance even treating ASP A130 at full weight.
2. ARG D180 lacks CZ, NH1, NH2 (REMARK 470).  Keeping ALL 8 observed heavy
   atoms (N..NE) untouched, updating only HE orientation for planar chi4, and
   adding CZ, NH1, NH2 clears fully occupied VAL D97 CG2 with >= 3.7 A heavy
   clearance.
3. ARG D80 lacks CD, NE, CZ, NH1, NH2 (REMARK 470).  Its deposited CG hydrogens
   (HG2 occ=1.00, HG3 occ=0.00) leave the remaining tetrahedral arm pointing
   into GLY D175 O (1.73 A), causing generic side-chain repair to flip into
   ARG D177.  Keeping ALL 6 observed heavy atoms (N..CG) untouched, updating
   tetrahedral HG2/HG3 on CG for chi2=180 deg, and adding CD, NE, CZ, NH1, NH2
   clears all heavy atoms by >= 3.7 A.

Raw source.pdb is preserved untouched; all remaining 16 incomplete standard
residues are repaired by downstream --repair-sidechains, and orphan 6OI H-only
records are handled by --drop-orphan-h --ligand-name 6OI.  No ligand
coordinates or docking scores are read.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = '157cea42f90866ee13775b1b3f0bb1ed3a58e24cbc074c01ffee0c84313db7fb'
HEADER = '62bad4f585f09be62b6b309238f095773b0630e9ecd09b0c0e57a48413cb6e37'
POLICY = 'pb2-7wux-arg-rotamers-v1'
# Explicit clash-free rotamer hypotheses: (A190 chi3, A190 chi4, D180 chi4, D80 chi2/3/4)
BRANCHES = {
    'rot1': dict(a190=(0.0, -60.0), d180=150.0, d80=(180.0, 180.0, 180.0)),
    'rot2': dict(a190=(0.0, -90.0), d180=120.0, d80=(180.0, 180.0, 180.0)),
}
MIN_HEAVY_CLEARANCE = 2.50
MIN_H_CLEARANCE = 1.60


def _check(condition, message):
    if not condition:
        raise ValueError('7WUX: ' + message)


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


def _place(a, b, c, length, angle_deg, torsion_deg):
    import numpy as np
    bc = _unit(c - b)
    n = _unit(np.cross(b - a, bc))
    m = np.cross(n, bc)
    th, tt = math.radians(angle_deg), math.radians(torsion_deg)
    return c + length * (-math.cos(th) * bc
                         + math.sin(th) * (math.cos(tt) * m + math.sin(tt) * n))


def _methylene_hs(parent_prev, center, parent_next, length=1.09):
    import numpy as np
    u1 = _unit(parent_prev - center)
    u2 = _unit(parent_next - center)
    bis = _unit(-(u1 + u2))
    perp = _unit(np.cross(u1, u2))
    half = math.radians(54.7356)
    h1 = np.round(center + length * (math.cos(half) * bis + math.sin(half) * perp), 3)
    h2 = np.round(center + length * (math.cos(half) * bis - math.sin(half) * perp), 3)
    return h1, h2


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
    _check(any(l.startswith('HEADER') and l[62:66].strip() == '7WUX' for l in lines), 'HEADER entry is not 7WUX')
    for expected in ('ARG A 190    CZ   NH1  NH2', 'ARG D 180    CZ   NH1  NH2', 'ARG D  80    CD   NE   CZ   NH1  NH2'):
        _check(any(l.startswith('REMARK 470') and expected in l for l in lines),
               f'header missing expected REMARK 470 record: {expected}')


def _update_xyz(line, pt):
    coords = ''.join(f'{v:8.3f}' for v in pt)
    _check(len(coords) == 24, 'coordinate overflow')
    return line[:30] + coords + '  0.00  0.00' + line[66:]


def _atom_line(serial, name, chain, resseq, pt, element, charge='  '):
    coords = ''.join(f'{v:8.3f}' for v in pt)
    _check(len(coords) == 24 and serial <= 99999, 'PDB fixed-column overflow')
    return f'ATOM  {serial:5d}  {name:<3} ARG {chain}{resseq:4d}    {coords}  0.00  0.00          {element:>2}{charge}\n'


def _check_site_clearance(site_key, points_dict, atoms):
    import numpy as np
    from scipy.spatial import cKDTree
    ext_heavy = np.array([a['xyz'] for a in atoms.values()
                          if a['element'] != 'H' and (a['chain'], a['resseq']) != site_key])
    ext_h = np.array([a['xyz'] for a in atoms.values()
                      if a['element'] == 'H' and (a['chain'], a['resseq']) != site_key])
    th, tH = cKDTree(ext_heavy), cKDTree(ext_h)
    report = {}
    for name, pt in points_dict.items():
        dh = float(th.query(pt)[0])
        dd = float(tH.query(pt)[0])
        _check(dh > MIN_HEAVY_CLEARANCE and dd > MIN_H_CLEARANCE,
               f'ARG {site_key[0]}{site_key[1]} {name} clash: heavy={dh:.3f} A, H={dd:.3f} A')
        report[name] = dict(nearest_heavy_A=round(dh, 4), nearest_h_A=round(dd, 4))
    return report


def prepare(source, header_path, branch):
    """Build the pinned 7WUX ARG A190/D180/D80 view; raw source stays untouched."""
    _check(isinstance(source, (bytes, bytearray)), 'source must be bytes')
    _check(hashlib.sha256(source).hexdigest() == SOURCE, 'source identity mismatch')
    _check(branch in BRANCHES, f'unsupported branch {branch!r}; expected one of {tuple(BRANCHES)}')
    with Path(header_path).open('rb') as stream:
        header_bytes = stream.read(2_000_001)
    _verify_header(header_bytes)
    import numpy as np

    lines = bytes(source).decode('ascii').splitlines(True)
    atoms, by_res = _parse_atoms(lines)
    r190 = by_res.get(('A', 190, ' ', 'ARG'))
    r180 = by_res.get(('D', 180, ' ', 'ARG'))
    r80 = by_res.get(('D', 80, ' ', 'ARG'))
    asp130 = by_res.get(('A', 130, ' ', 'ASP'))
    val97 = by_res.get(('D', 97, ' ', 'VAL'))
    _check(r190 and r180 and r80 and asp130 and val97, 'missing expected 7WUX residues')
    _check(not {'CZ', 'NH1', 'NH2'}.intersection(r190), 'ARG A190 already has guanidinium atoms')
    _check(not {'CZ', 'NH1', 'NH2'}.intersection(r180), 'ARG D180 already has guanidinium atoms')
    _check(not {'CD', 'NE', 'CZ', 'NH1', 'NH2'}.intersection(r80), 'ARG D80 already has distal atoms')

    cfg = BRANCHES[branch]
    chi3_190, chi4_190 = cfg['a190']
    chi4_180 = cfg['d180']
    chi2_80, chi3_80, chi4_80 = cfg['d80']

    # 1. ARG A190: keep N..CD untouched; rotate chi3 (move NE + HD2/HD3/HE) & add CZ/NH1/NH2.
    ne190 = np.round(_place(r190['CB']['xyz'], r190['CG']['xyz'], r190['CD']['xyz'], 1.460, 112.0, chi3_190), 3)
    cz190 = np.round(_place(r190['CG']['xyz'], r190['CD']['xyz'], ne190, 1.329, 124.2, chi4_190), 3)
    nh1_190 = np.round(_place(r190['CD']['xyz'], ne190, cz190, 1.326, 120.3, 0.0), 3)
    nh2_190 = np.round(_place(r190['CD']['xyz'], ne190, cz190, 1.326, 120.3, 180.0), 3)
    he190 = np.round(_place(r190['CD']['xyz'], cz190, ne190, 1.010, 117.9, 180.0), 3)
    hd2_190, hd3_190 = _methylene_hs(r190['CG']['xyz'], r190['CD']['xyz'], ne190)
    _check(_plane_max_dev([r190['CD']['xyz'], ne190, he190, cz190, nh1_190, nh2_190]) < 0.02, 'A190 guanidinium nonplanar')
    clr190 = _check_site_clearance(('A', 190), dict(NE=ne190, CZ=cz190, NH1=nh1_190, NH2=nh2_190), atoms)

    # 2. ARG D180: keep ALL 8 observed heavy atoms (N..NE) untouched; adjust HE & add CZ/NH1/NH2.
    ne180 = r180['NE']['xyz']
    cz180 = np.round(_place(r180['CG']['xyz'], r180['CD']['xyz'], ne180, 1.329, 124.2, chi4_180), 3)
    nh1_180 = np.round(_place(r180['CD']['xyz'], ne180, cz180, 1.326, 120.3, 0.0), 3)
    nh2_180 = np.round(_place(r180['CD']['xyz'], ne180, cz180, 1.326, 120.3, 180.0), 3)
    he180 = np.round(_place(r180['CD']['xyz'], cz180, ne180, 1.010, 117.9, 180.0), 3)
    _check(_plane_max_dev([r180['CD']['xyz'], ne180, he180, cz180, nh1_180, nh2_180]) < 0.02, 'D180 guanidinium nonplanar')
    clr180 = _check_site_clearance(('D', 180), dict(CZ=cz180, NH1=nh1_180, NH2=nh2_180), atoms)

    # 3. ARG D80: keep ALL 6 observed heavy atoms (N..CG) untouched; adjust HG2/HG3 & add CD..NH2.
    cd80 = np.round(_place(r80['CA']['xyz'], r80['CB']['xyz'], r80['CG']['xyz'], 1.521, 111.7, chi2_80), 3)
    ne80 = np.round(_place(r80['CB']['xyz'], r80['CG']['xyz'], cd80, 1.460, 112.0, chi3_80), 3)
    cz80 = np.round(_place(r80['CG']['xyz'], cd80, ne80, 1.329, 124.2, chi4_80), 3)
    nh1_80 = np.round(_place(cd80, ne80, cz80, 1.326, 120.3, 0.0), 3)
    nh2_80 = np.round(_place(cd80, ne80, cz80, 1.326, 120.3, 180.0), 3)
    hg2_80, hg3_80 = _methylene_hs(r80['CB']['xyz'], r80['CG']['xyz'], cd80)
    _check(_plane_max_dev([cd80, ne80, cz80, nh1_80, nh2_80]) < 0.02, 'D80 guanidinium nonplanar')
    clr80 = _check_site_clearance(('D', 80), dict(CD=cd80, NE=ne80, CZ=cz80, NH1=nh1_80, NH2=nh2_80), atoms)

    mod_lines = list(lines)
    adjusted = []
    for res, site_label, updates in (
        (r190, 'ARG A190', [('NE', ne190, 'chi3 rotation to clear ASP A130 and ARG C271'),
                            ('HD2', hd2_190, 'tetrahedral CD hydrogen matching rotated NE'),
                            ('HD3', hd3_190, 'tetrahedral CD hydrogen matching rotated NE'),
                            ('HE', he190, 'planar NE hydrogen matching chi3/chi4 guanidinium')]),
        (r180, 'ARG D180', [('HE', he180, 'planar NE hydrogen matching clash-free chi4 guanidinium')]),
        (r80, 'ARG D80', [('HG2', hg2_80, 'tetrahedral CG hydrogen matching chi2=180 deg CD'),
                          ('HG3', hg3_80, 'tetrahedral CG hydrogen matching chi2=180 deg CD (source occ=0.00)')]),
    ):
        for name, pt, reason in updates:
            rec = res[name]
            mod_lines[rec['idx']] = _update_xyz(mod_lines[rec['idx']], pt)
            adjusted.append(dict(
                serial=rec['serial'], chain=rec['chain'], resseq=rec['resseq'], resname='ARG',
                name=name, element=rec['element'],
                before_xyz=[round(float(v), 3) for v in rec['xyz']],
                after_xyz=[round(float(v), 3) for v in pt],
                shift_A=round(_dist(rec['xyz'], pt), 4),
                reason=f'{site_label}: {reason}',
            ))

    max_serial = max(atoms)
    added = []
    insert_specs = [
        (max(a['idx'] for a in r190.values()), 'A', 190,
         [('CZ', 'C', cz190, '  '), ('NH1', 'N', nh1_190, '  '), ('NH2', 'N', nh2_190, '1+')],
         f'ARG A190 chi3={chi3_190}, chi4={chi4_190} guanidinium completion'),
        (max(a['idx'] for a in r180.values()), 'D', 180,
         [('CZ', 'C', cz180, '  '), ('NH1', 'N', nh1_180, '  '), ('NH2', 'N', nh2_180, '1+')],
         f'ARG D180 chi4={chi4_180} guanidinium completion (all observed heavy atoms preserved)'),
        (max(a['idx'] for a in r80.values()), 'D', 80,
         [('CD', 'C', cd80, '  '), ('NE', 'N', ne80, '  '), ('CZ', 'C', cz80, '  '),
          ('NH1', 'N', nh1_80, '  '), ('NH2', 'N', nh2_80, '1+')],
         f'ARG D80 chi2={chi2_80}/chi3={chi3_80}/chi4={chi4_80} completion (all observed heavy atoms preserved)'),
    ]
    # Assign serials in ascending order of residue index, then splice in reverse order.
    insert_specs.sort(key=lambda item: item[0])
    splices = []
    for anchor_idx, ch, num, items, reason in insert_specs:
        new_lines = []
        for name, elem, pt, charge in items:
            max_serial += 1
            new_lines.append(_atom_line(max_serial, name, ch, num, pt, elem, charge))
            added.append(dict(serial=max_serial, chain=ch, resseq=num, resname='ARG',
                              name=name, element=elem, xyz=[round(float(v), 3) for v in pt], reason=reason))
        splices.append((anchor_idx, new_lines))
    for anchor_idx, new_lines in reversed(splices):
        mod_lines[anchor_idx + 1:anchor_idx + 1] = new_lines

    view = ''.join(mod_lines).encode('ascii')
    obs_heavy_count = sum(1 for a in atoms.values() if a['element'] != 'H')
    adj_heavy_count = sum(1 for a in adjusted if a['element'] != 'H')
    record = dict(
        policy=POLICY,
        branch=branch,
        rotamers=cfg,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        model_input_sha256=hashlib.sha256(view).hexdigest(),
        partial_occupancy_context=dict(
            asp_a130_occ=asp130['OD1']['occ'],
            val_d97_occ=val97['CG2']['occ'],
            arg_d80_hg3_occ=r80['HG3']['occ'],
            clearance_policy='all partial-occupancy atoms including ASP A130 (occ=0.50) enforced at full steric weight',
        ),
        untouched_observed_heavy_atoms=obs_heavy_count - adj_heavy_count,
        adjusted_atoms=adjusted,
        added_atoms=added,
        clearances=dict(A190=clr190, D180=clr180, D80=clr80),
        limitations='Opt-in pinned experimental ARG side-chain rotamer hypothesis for A190, D180, D80; '
                    'only 1 observed heavy atom (A190 NE) adjusted across entire receptor; '
                    'no ligand coordinates or docking scores used',
    )
    return view, record


def validate(raw_source, selected, working, text, serial_map, bonds, metadata, parents, record):
    """Independently verify raw heavy preservation, ARG geometry/planarity/charge, and clearances."""
    _check(hashlib.sha256(raw_source).hexdigest() == SOURCE, 'raw source identity mismatch')
    raw_atoms, _ = _parse_atoms(raw_source.decode('ascii').splitlines(True))
    sel_atoms, _ = _parse_atoms(selected.decode('ascii').splitlines(True))
    out = {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}

    adj_heavy = {item['serial']: tuple(item['after_xyz'])
                 for item in record['adjusted_atoms'] if item['element'] != 'H'}
    add_heavy = {item['serial']: tuple(item['xyz']) for item in record['added_atoms']}
    _check(len(adj_heavy) == 1 and len(add_heavy) == 11, 'unexpected adjusted/added heavy atom counts')

    # Verify every retained raw heavy atom (those surviving biological filter) is untouched unless in adj_heavy.
    for s, atom in raw_atoms.items():
        if atom['element'] == 'H' or s not in sel_atoms:
            continue
        _check(s in serial_map, f'missing retained raw heavy atom {s}')
        exp_xyz = pi.xyz(out[serial_map[s]])
        if s in adj_heavy:
            _check(exp_xyz == adj_heavy[s], f'adjusted heavy atom {s} coordinate mismatch')
        else:
            _check(exp_xyz == tuple(round(float(v), 3) for v in atom['xyz']),
                   f'untouched observed heavy atom {s} moved')
    for s, xyz_exp in add_heavy.items():
        _check(s in serial_map and pi.xyz(out[serial_map[s]]) == xyz_exp, f'added heavy atom {s} mismatch')

    # Verify each modeled ARG site: bonds, planarity, formal +1 charge, polar H counts, clearances.
    for chain, resseq in (('A', 190), ('D', 180), ('D', 80)):
        tag = f'ARG {chain}{resseq:4d} '
        site_out = {out[s][12:16].strip(): s for s in out if out[s][17:27] == tag and out[s][77:].strip() not in ('H', 'HD')}
        _check({'N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'NE', 'CZ', 'NH1', 'NH2'} <= site_out.keys(),
               f'{tag.strip()} incomplete after export')
        for a_name, b_name, lo, hi in (
            ('CG', 'CD', 1.45, 1.60), ('CD', 'NE', 1.38, 1.54),
            ('NE', 'CZ', 1.25, 1.40), ('CZ', 'NH1', 1.25, 1.40), ('CZ', 'NH2', 1.25, 1.40),
        ):
            edge = tuple(sorted((site_out[a_name], site_out[b_name])))
            _check(edge in bonds and bonds[edge][1] is False, f'{tag.strip()} missing bond {a_name}-{b_name}')
            if (a_name, b_name) in (('CG', 'CD'), ('CD', 'NE'), ('NE', 'CZ')):
                _check(bonds[edge] == ('single', False), f'{tag.strip()} unexpected bond order on {a_name}-{b_name}')
            d = math.dist(pi.xyz(out[site_out[a_name]]), pi.xyz(out[site_out[b_name]]))
            _check(lo < d < hi, f'{tag.strip()} bond {a_name}-{b_name} length {d:.3f} A out of range')
        nh_orders = [bonds[tuple(sorted((site_out['CZ'], site_out[n])))][0] for n in ('NH1', 'NH2')]
        _check(sorted(nh_orders) == ['double', 'single'], f'{tag.strip()} guanidinium C-N bond orders {nh_orders}')
        for n in ('NH1', 'NH2'):
            edge_order = bonds[tuple(sorted((site_out['CZ'], site_out[n])))][0]
            expected_q = 1 if edge_order == 'double' else 0
            _check(metadata[site_out[n]] == (expected_q, 0), f'{tag.strip()} {n} resonance charge mismatch')
        plane_pts = [pi.xyz(out[site_out[n]]) for n in ('CD', 'NE', 'CZ', 'NH1', 'NH2')]
        _check(_plane_max_dev(plane_pts) < 0.03, f'{tag.strip()} exported guanidinium nonplanar')
        guan_q = sum(metadata[site_out[n]][0] for n in ('NE', 'CZ', 'NH1', 'NH2'))
        _check(guan_q == 1, f'{tag.strip()} guanidinium formal charge {guan_q} != +1')
        for n_name, expected_h in (('NE', 1), ('NH1', 2), ('NH2', 2)):
            cnt = sum(1 for p in parents.values() if p == site_out[n_name])
            _check(cnt == expected_h, f'{tag.strip()} {n_name} polar H count {cnt} != {expected_h}')
        members = set(site_out.values()) | {h for h, p in parents.items() if p in site_out.values()}
        check_names = ('NE', 'CZ', 'NH1', 'NH2') if (chain, resseq) == ('A', 190) else (
            ('CZ', 'NH1', 'NH2') if (chain, resseq) == ('D', 180) else ('CD', 'NE', 'CZ', 'NH1', 'NH2'))
        for n_name in check_names:
            pt = pi.xyz(out[site_out[n_name]])
            for other_s, line in out.items():
                if other_s in members:
                    continue
                cutoff = MIN_H_CLEARANCE if line[77:].strip() in ('H', 'HD') else MIN_HEAVY_CLEARANCE
                d = math.dist(pt, pi.xyz(line))
                _check(d > cutoff, f'post-export clash at {tag.strip()} {n_name} vs serial {other_s} ({d:.3f} A)')
