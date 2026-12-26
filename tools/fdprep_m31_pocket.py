"""Opt-in pinned 7M31_TDR pocket-cropped Vina receptor (scope: pocket-cropped-v1).

Experimental and independent of the full-receptor baseline.  The full 7M31_TDR
tetramer remains formally blocked (see recovery22/struct/7m31_audit.json) due to
distant defects outside the TDR pocket: NAP D1106 (55.8 A from ligand, 0.615 A
C4N-ASP342 clash), GLU C520/C893 (48.8-56.7 A), GLN D156 NE2-SF4 D1104 (36.6 A),
and 32 distant incomplete standard residues (>= 22.9 A).

Inside the PB2 TDR docking box + 10.0 A margin:
- All kept standard residues are 100% heavy-atom complete (D676 GLY and D677
  GLU have crystal occupancy 0.00 and are explicitly disclosed in receipt).
- FMN D1108 (d_box=0.00 A) is 31/31 complete.
- SF4 C1103 (d_box=6.115 A) is 8/8 complete with all 4 coordinating CYS
  (C963, C986, C989, C992) inside the pocket, handled via the Vina-only
  `sf4-unassigned-v1` guard (Fe formal unknown, S -2, +0.000 placeholders,
  AD4 unconditionally rejected).
- HIS D673 (the only pocket HIS, annotated ND1 1+) is explicitly modeled as
  neutral HIE (logged in charge_differences).
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path

import fdprep_pocket as pocket
import meeko_offline as pi

SOURCE = '0aa409fd646b84c7555596ef2e2a980837cc67b4cf3e7042f7dd85ba9ab3c22d'
HEADER = 'b2c659231b362a96bc98b81b877632b5a0938fa2a3ca3969959338736194a750'
CCD = {
    'FMN': 'f9033e720b9347d244aeb910ded984d2cc6de144384c1d935fe81fa0c6b37f6a',
    'SF4': 'c15afc27c7405e2ccd1fefe50e92e38360ea63ba43a443b5ceccb1d1f7a3db48',
}
POLICY = 'pb2-7m31-pocket-vina-v1'
DOMAIN = 'sf4-unassigned-v1'
SF4_CYS = (963, 986, 989, 992)


def _check(condition, message):
    if not condition:
        raise ValueError('7M31-pocket: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(hashlib.sha256(data).hexdigest() == digest, f'identity mismatch: {path}')
    return data


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _ccdbonds(rows, name):
    orders = {'SING': 'single', 'DOUB': 'double', 'TRIP': 'triple'}
    out = {}
    for r in rows:
        if len(r) > 3 and r[0] == name and r[3] in orders:
            a, b = r[1].strip('"'), r[2].strip('"')
            if not a.startswith('H') and not b.startswith('H'):
                out[tuple(sorted((a, b)))] = orders[r[3]]
    return out


def prepare(source, header_path, box, ccd_root, *, margin=pocket.DEFAULT_MARGIN_A):
    """Crop 7M31_TDR to box + margin with ACE/NME caps and prepare Meeko view + SF4 C1103 restore spec."""
    _check(isinstance(source, (bytes, bytearray)), 'source must be bytes')
    _check(hashlib.sha256(source).hexdigest() == SOURCE, 'source identity mismatch')
    hdr_bytes = _pinned(header_path, HEADER)
    hdr_lines = hdr_bytes.decode('ascii').splitlines()
    _check(any(l.startswith('HEADER') and l[62:66].strip() == '7M31' for l in hdr_lines), 'HEADER entry is not 7M31')

    ccd_root = Path(ccd_root)
    rows = {name: _pinned(ccd_root / 'ccd' / f'{name}.cif', dig).decode('ascii').splitlines()
            for name, dig in CCD.items()}
    orders = {name: _ccdbonds([l.split() for l in lines], name) for name, lines in rows.items()}
    _check(len(orders['SF4']) == 12 and len(orders['FMN']) == 33, 'unexpected CCD heavy bond count')

    cropped, crop_rec = pocket.crop(source, box, margin=margin, header_bytes=hdr_bytes)
    crop_lines = cropped.decode('ascii').splitlines(True)
    atoms = _atoms(cropped.decode('ascii'))
    by_name = {l[12:27]: s for s, l in atoms.items()}

    # Confirm distant defective sites were excluded and kept heterogens are strictly FMN D1108 + SF4 C1103.
    kept_set = set(crop_rec['kept_residues'])
    for excluded in ('GLU:C:520', 'GLU:C:893', 'NAP:D:1106', 'GLN:D:156'):
        _check(excluded not in kept_set, f'distant defective site unexpectedly inside pocket: {excluded}')
    het_kept = sorted({(l[17:20].strip(), l[21], int(l[22:26])) for l in atoms.values() if l.startswith('HETATM')})
    _check(het_kept == [('FMN', 'D', 1108), ('SF4', 'C', 1103)], f'unexpected kept pocket heterogens: {het_kept}')
    for cys_num in SF4_CYS:
        _check(f'CYS:C:{cys_num}' in kept_set, f'coordinating CYS C{cys_num} missing from pocket')

    # Verify the 4 header coordination LINKs for SF4 C1103.
    links = []
    for l in hdr_lines:
        if l.startswith('LINK  ') and 'SF4 C1103' in l:
            i, j = by_name[l[12:27]], by_name[l[42:57]]
            d = math.dist(pi.xyz(atoms[i]), pi.xyz(atoms[j]))
            _check(abs(d - float(l[73:78])) < 0.015, 'SF4 C1103 coordination distance mismatch')
            links.append(dict(source_serials=[i, j], atoms=[l[12:27].strip(), l[42:57].strip()], distance_A=round(d, 4)))
    _check(len(links) == 4, f'expected 4 SF4 C1103 coordination LINKs, got {len(links)}')

    # Verify SF4 C1103 CONECTs against CCD and strip SF4 from Meeko parser view.
    sf4 = {s: l for s, l in atoms.items() if l.startswith('HETATM') and l[17:20] == 'SF4'}
    _check(len(sf4) == 8, f'expected 8 SF4 C1103 atoms, got {len(sf4)}')
    edges = {(int(l[6:11]), int(l[k:k + 5])) for l in crop_lines if l.startswith('CONECT')
             for k in range(11, len(l), 5) if l[k:k + 5].strip()}
    sf4_by_nm = {l[12:16].strip(): s for s, l in sf4.items()}
    sf4_pairs = [(sf4_by_nm[a], sf4_by_nm[b]) for a, b in sorted(orders['SF4'])]
    _check(set(sf4_pairs) | {(b, a) for a, b in sf4_pairs} == {(i, j) for i, j in edges if i in sf4 or j in sf4},
           'SF4 C1103 CONECT mismatch against CCD')

    view = ''.join(l for l in crop_lines if not (l.startswith(('HETATM', 'CONECT')) and int(l[6:11]) in sf4)).encode('ascii')

    from meeko.polymer import ResidueTemplate
    templates = {
        'XCY': ResidueTemplate('C(=O)C([H])(N[H])C([H])([H])[S-]', {0: 'C-term', 4: 'N-term'},
                               'C O CA HA N H CB HB2 HB3 SG'.split()),
    }
    variants = {f'C:{num}': 'XCY' for num in SF4_CYS}
    # Explicitly assign neutral HIE to any pocket HIS (HIS D673).
    for l in atoms.values():
        if l.startswith('ATOM  ') and l[17:20] == 'HIS' and l[12:16].strip() == 'CA':
            variants[f'{l[21]}:{int(l[22:26])}'] = 'HIE'

    zero_occ = sorted({(l[21], int(l[22:26]), l[17:20].strip()) for l in atoms.values()
                       if float(l[54:60]) == 0.0 and l[76:78].strip() != 'H'})

    record = dict(
        policy=POLICY,
        scope=pocket.SCOPE,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        ccd=CCD,
        charge_domain=DOMAIN,
        pocket_crop=crop_rec,
        sf4_coordination=links,
        sf4_cys_thiolates=[f'C:{n}' for n in SF4_CYS],
        his_variants={k: v for k, v in variants.items() if v == 'HIE'},
        zero_occupancy_pocket_residues=[f'{r}:{c}:{n}' for c, n, r in zero_occ],
        SF4='S -2; Fe formal unknown; all SF4 PDBQT partial charges are zero placeholders',
        limitations='Pocket-cropped Vina-only experimental model (AD4 unconditionally blocked via sf4-unassigned-v1); '
                    'not a full-receptor model; zero-occupancy residues D676/D677 disclosed explicitly',
    )
    return cropped, view, templates, variants, sf4, sf4_pairs, orders, record


def restore(pdbqt_text, bonds, metadata, sf4, sf4_pairs, record):
    """Restore SF4 C1103 directly with unknown Fe formal charge, S -2, and +0.000 placeholders."""
    ids = {}
    lines = [
        pocket.remark_line(record['pocket_crop']),
        'REMARK FerrumDock charge-domain ' + DOMAIN,
        pdbqt_text.rstrip('\n'),
    ]
    for old_s, l in sf4.items():
        new_s = len(metadata) + 1
        ids[old_s] = new_s
        symbol = l[76:78].strip().title()
        _check(new_s not in metadata and symbol in ('Fe', 'S'), 'SF4 C1103 atom mapping')
        metadata[new_s] = (None if symbol == 'Fe' else -2, 0)
        lines.append(f'HETATM{new_s:5d}' + l[11:66] + f'    +0.000 {symbol:<2}')
    for i, j in sf4_pairs:
        bonds[tuple(sorted((ids[i], ids[j])))] = ('single', False)
    return '\n'.join(lines) + '\n'


def validate(raw_source, cropped_pdb, pdbqt_text, serial_map, bonds, metadata, parents, orders, record):
    """Verify pocket-crop invariants, SF4 C1103 graph/charges/labels, CYS thiolates, and FMN D1108."""
    pocket.validate(raw_source, cropped_pdb, pdbqt_text, serial_map, bonds, metadata, parents, record['pocket_crop'])
    _check('REMARK FerrumDock charge-domain ' + DOMAIN in pdbqt_text.splitlines(), 'missing SF4 charge-domain REMARK')

    src = _atoms(cropped_pdb.decode('ascii'))
    out = _atoms(pdbqt_text)
    counts = Counter(parents.values())

    # 1. Verify 4 coordinating CYS thiolates (SG formal -1, 0 polar H) and non-coordinating CYS.
    for old_s, new_s in serial_map.items():
        a = src[old_s]
        if a[17:20] == 'CYS' and a[12:16].strip() == 'SG':
            bound = a[21] == 'C' and int(a[22:26]) in SF4_CYS
            _check(metadata[new_s] == (-int(bound), 0) and counts[new_s] == int(not bound),
                   f'CYS {a[21]}{int(a[22:26])} thiolate state mismatch')

    # 2. Verify SF4 C1103 exact labels, coords, CCD single bonds, unknown Fe / -2 S, zero polar H, noncovalent links.
    sf4_site = {src[s][12:16].strip(): serial_map[s] for s in serial_map if src[s][17:27] == 'SF4 C1103 '}
    _check(len(sf4_site) == 8, 'SF4 C1103 atom count mismatch')
    for old_s, a in src.items():
        if a[17:27] == 'SF4 C1103 ':
            ns = serial_map[old_s]
            _check(out[ns][12:16].strip() == a[12:16].strip() and out[ns][17:27] == 'SF4 C1103 '
                   and out[ns][30:54] == a[30:54] and float(out[ns][70:76]) == 0.0,
                   f'SF4 C1103 identity/charge mismatch at {a[12:16].strip()}')
    sf4_members = set(sf4_site.values())
    sf4_exp = {tuple(sorted((sf4_site[a], sf4_site[b]))): ('single', False) for a, b in orders['SF4']}
    sf4_act = {pair: v for pair, v in bonds.items() if sf4_members.intersection(pair)}
    _check(sf4_exp == sf4_act, 'SF4 C1103 CCD bond graph mismatch')
    for nm, ns in sf4_site.items():
        _check(metadata[ns] == (None if nm.startswith('FE') else -2, 0), f'SF4 C1103 charge mismatch at {nm}')
    _check(not any(p in sf4_members for p in parents.values()), 'unexpected polar H on SF4 C1103')
    for link in record['sf4_coordination']:
        a, b = serial_map[link['source_serials'][0]], serial_map[link['source_serials'][1]]
        _check(tuple(sorted((a, b))) not in bonds, 'spurious covalent bond on SF4 C1103 coordination')

    # 3. Verify FMN D1108 exact heavy count (31), labels, coords, and CCD heavy bond connectivity.
    fmn_site = {src[s][12:16].strip(): serial_map[s] for s in serial_map if src[s][17:27] == 'FMN D1108 '}
    _check(len(fmn_site) == 31, f'FMN D1108 heavy count {len(fmn_site)} != 31')
    for old_s, a in src.items():
        if a[17:27] == 'FMN D1108 ':
            ns = serial_map[old_s]
            _check(out[ns][12:16].strip() == a[12:16].strip() and out[ns][30:54] == a[30:54],
                   f'FMN D1108 identity mismatch at {a[12:16].strip()}')
    fmn_members = set(fmn_site.values())
    fmn_exp_edges = {tuple(sorted((fmn_site[a], fmn_site[b]))) for a, b in orders['FMN']}
    fmn_act_edges = {pair for pair in bonds if fmn_members.intersection(pair) and not set(pair).intersection(parents)}
    _check(fmn_exp_edges == fmn_act_edges, 'FMN D1108 CCD bond graph mismatch')
    for a_nm, b_nm, exp_order in (('C2', 'O2', 'double'), ('C4', 'O4', 'double'),
                                  ("C1'", "C2'", 'single'), ("O5'", 'P', 'single')):
        _check(bonds.get(tuple(sorted((fmn_site[a_nm], fmn_site[b_nm])))) == (exp_order, False),
               f'FMN D1108 bond order mismatch on {a_nm}-{b_nm}')
    phos_q = sorted(metadata[fmn_site[o]][0] for o in ('O1P', 'O2P', 'O3P'))
    _check(phos_q == [-1, -1, 0], f'FMN D1108 phosphate formal charges {phos_q} != [-1, -1, 0]')

    # 4. Log source charge differences (ARG NH2->NH1, HIS ND1 1+->neutral).
    diffs = []
    for old_s, new_s in serial_map.items():
        a = src[old_s]
        q = a[78:80].strip()
        if q and int(q[::-1]) != metadata[new_s][0]:
            _check(a[17:20] in ('ARG', 'HIS'), f'unexpected charge conflict at {a[12:27]}')
            diffs.append(dict(source=old_s, exported=new_s, site=a[12:27], annotation=q, model=metadata[new_s][0]))
    record['charge_differences'] = diffs
