"""Opt-in pinned 8F4J_PHO pocket-cropped Vina receptor (scope: pocket-cropped-v1).

Experimental and independent of the full-receptor baseline.  The full 8F4J_PHO
Photosystem II dimer remains formally blocked (485 missing heavy atoms across 62
lipids/pigments, 2 OEY Mn4CaO5 clusters, 6 FME, 2 CYS-HEC, 14 incomplete std
residues).

Inside the PB2 PHO docking box + 10.0 A margin (with follow_metal_links=False so
distant OEY at 28.8 A and HEM F101 at 11.95 A are not dragged into the pocket):
- All kept standard residues are 100% heavy-atom complete (0 incomplete, 0 zero
  occupancy).
- All 12 CLA (65/65), 2 PL9 (55/55), 4 LHG (49/49), 1 BCR (40/40), 1 BCT (4/4),
  1 STE (20/20), and 1 FE2 (1/1) are 100% heavy-atom complete.
- The 5 tail-only incomplete lipids (LMG D407 [d_box=0.00 A, 51/55], DGD C517
  [1.97 A, 62/66], DGD H102 [2.26 A, 62/66], SQD A615 [6.60 A, 52/54], and
  DGD C516 [9.24 A, 62/66]) are completed cleanly by reconstructing their 2-4
  terminal alkane tail carbons from CCD bond lengths/angles with clash-free
  staggered torsions (>= 2.50 A heavy clearance).
- Only the 3 disconnected / missing-headgroup boundary lipids (LMG B621 28/55,
  LMG D409 33/55, SQD F102 36/54 — zero covalent/metal links, all >= 13.59 A
  from PHO) are explicitly excluded and disclosed in the receipt.
- Coordinating HIS sites (NE2 donors -> HID) avoid metal-proton clashes.
- CLA Mg atoms (12x) are restored with formal_charge=None and +0.000 placeholder
  (instead of Meeko's polarized Mg -2), and the artifact carries explicit
  `cofactor-unassigned-v1` provenance so AD4 is unconditionally blocked while
  Vina uses exact Met_D.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path

import fdprep_pocket as pocket
import meeko_offline as pi

SOURCE = '844f60bb6faffd2d607cf1989a1c58fdbf1985e0b13d43e5cf419dc879957ec5'
HEADER = '31002843296879b58a759935ff2f7133b4897bbf884a948d568f5edac09c1557'
CCD = {
    'CLA': 'ab6295058784799ea8c5f2376f456b3342c2096e1ff95133aa90e1d911f9f6f7',
    'PL9': 'd1a70bbcc5c150433cfa7a2b64c3708d6b5c30bf856049965d7bb82c1eb48da7',
    'LHG': '1947118ed60d3021c337f9093d413509c79d389ba00c5876f02a2fd901fde1f6',
    'BCR': 'e2044e0f1f7d3aa7f7859cbbb818deddb69bd5d150e7ca05a4348cc2a90f2e50',
    'BCT': '763410e67547b0a4d1ab6c5b23e06654b0ca68c53f4fadcb6e9a2207ac8fbc5b',
    'STE': 'f65cff696932fb8a979ed29f9617b5b36b0adadea2e16759b1b963932e186cfa',
    'FE2': '0a1b334b466f30ad67d0f1f89a1cdecfa4200db2713a270981fe0b89017d97b7',
    'LMG': '74495494609c2e51a151f5134c54679b38227b70cd8fe78b287f23633931877b',
    'DGD': '78569206cced97f985680aac454e7d078ffd1c035b0cfd737855cce6487f907b',
    'SQD': '146bad7d6d3c1efe05d12fc5bcef3181be3de4bae1bf9d4fe828fe0c817e7c39',
}
POLICY = 'pb2-8f4j-pocket-vina-v1'
DOMAIN = 'cofactor-unassigned-v1'
# Disconnected / missing-headgroup boundary lipids explicitly excluded (zero links, >= 13.59 A from ligand).
EXCLUDED_BOUNDARY_LIPIDS = frozenset({'LMG:B:621', 'LMG:D:409', 'SQD:F:102'})
# Tail-only incomplete lipids completed from CCD geometry: (resname, chain, resseq) -> list of (a, b, c, new1, new2)
TAIL_SPECS = {
    ('LMG', 'D', 407): [('C23', 'C24', 'C25', 'C26', 'C27'), ('C41', 'C42', 'C43', 'C44', 'C45')],
    ('DGD', 'C', 517): [('CEA', 'CFA', 'CGA', 'CHA', 'CIA'), ('CEB', 'CFB', 'CGB', 'CHB', 'CIB')],
    ('DGD', 'H', 102): [('CEA', 'CFA', 'CGA', 'CHA', 'CIA'), ('CEB', 'CFB', 'CGB', 'CHB', 'CIB')],
    ('SQD', 'A', 615): [('C18', 'C19', 'C20', 'C21', 'C22')],
    ('DGD', 'C', 516): [('CEA', 'CFA', 'CGA', 'CHA', 'CIA'), ('CEB', 'CFB', 'CGB', 'CHB', 'CIB')],
}
MIN_TAIL_CLEARANCE = 2.50


def _check(condition, message):
    if not condition:
        raise ValueError('8F4J-pocket: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(hashlib.sha256(data).hexdigest() == digest, f'identity mismatch: {path}')
    return data


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _unit(v):
    import numpy as np
    n = float(np.linalg.norm(v))
    _check(n > 1e-9, 'degenerate vector')
    return v / n


def _place(a, b, c, length, angle_deg, torsion_deg):
    import numpy as np
    bc = _unit(c - b)
    n = _unit(np.cross(b - a, bc))
    m = np.cross(n, bc)
    th, tt = math.radians(angle_deg), math.radians(torsion_deg)
    return c + length * (-math.cos(th) * bc
                         + math.sin(th) * (math.cos(tt) * m + math.sin(tt) * n))


def _ccd_ideal_and_bonds(lines, name):
    import numpy as np
    ideal = {}
    orders = {}
    omap = {'SING': 'single', 'DOUB': 'double', 'TRIP': 'triple', 'AROM': 'aromatic'}
    for l in lines:
        r = l.split()
        if len(r) > 15 and r[0] == name and r[3] != 'H':
            vals = r[-6:-3] if '?' not in r[-6:-3] else r[-9:-6]
            if '?' not in vals:
                ideal[r[1].strip('"')] = np.array(vals, float)
        elif len(r) > 3 and r[0] == name and r[3] in omap:
            a, b = r[1].strip('"'), r[2].strip('"')
            if not a.startswith('H') and not b.startswith('H'):
                orders[tuple(sorted((a, b)))] = omap[r[3]]
    return ideal, orders


def _complete_tails(cropped_lines, ideals, next_serial):
    """Deterministically complete 2-carbon alkane tails on the 5 tail-only incomplete lipids."""
    import numpy as np
    from scipy.spatial import cKDTree

    atoms_by_site = {}
    all_heavy = []
    for idx, l in enumerate(cropped_lines):
        if l.startswith(('ATOM  ', 'HETATM')) and l[76:78].strip() != 'H':
            pt = np.array(pi.xyz(l), dtype=float)
            site = (l[17:20].strip(), l[21], int(l[22:26]))
            atoms_by_site.setdefault(site, {})[l[12:16].strip()] = (idx, int(l[6:11]), pt, l)
            all_heavy.append((site, l[12:16].strip(), pt))

    inserts = {}
    added_records = []
    # Keep growing array of heavy coordinates so successive tails also clear each other.
    placed_pts = [pt for _, _, pt in all_heavy]
    placed_keys = [(site, nm) for site, nm, _ in all_heavy]

    for site, chains in TAIL_SPECS.items():
        if site not in atoms_by_site:
            continue
        resname, ch, num = site
        site_atoms = atoms_by_site[site]
        ideal = ideals[resname]
        anchor_idx = max(v[0] for v in site_atoms.values())
        sample_line = site_atoms[next(iter(site_atoms))][3]
        for a_nm, b_nm, c_nm, d_nm, e_nm in chains:
            _check(d_nm not in site_atoms and e_nm not in site_atoms, f'{site} already contains {d_nm}/{e_nm}')
            pa, pb, pc = site_atoms[a_nm][2], site_atoms[b_nm][2], site_atoms[c_nm][2]
            L1 = float(np.linalg.norm(ideal[d_nm] - ideal[c_nm]))
            L2 = float(np.linalg.norm(ideal[e_nm] - ideal[d_nm]))
            th1 = math.degrees(math.acos(max(-1.0, min(1.0, float(_unit(ideal[b_nm] - ideal[c_nm]) @ _unit(ideal[d_nm] - ideal[c_nm]))))))
            th2 = math.degrees(math.acos(max(-1.0, min(1.0, float(_unit(ideal[c_nm] - ideal[d_nm]) @ _unit(ideal[e_nm] - ideal[d_nm]))))))
            _check(1.45 < L1 < 1.58 and 1.45 < L2 < 1.58 and 105.0 < th1 < 118.0 and 105.0 < th2 < 118.0,
                   f'unexpected CCD tail geometry for {site} {d_nm}-{e_nm}')

            # Build KDTree excluding 1-2/1-3 bonded anchors of d_nm and e_nm.
            obs_arr = np.array(placed_pts)
            excl_d = {(site, c_nm), (site, b_nm)}
            excl_e = {(site, c_nm), (site, d_nm)}
            mask_d = np.array([k not in excl_d for k in placed_keys])
            mask_e = np.array([k not in excl_e for k in placed_keys])
            td = cKDTree(obs_arr[mask_d])
            te = cKDTree(obs_arr[mask_e])

            best = None
            # Prefer canonical staggered torsions first (180, -60, +60), then finer 30-deg grid if needed.
            for grid in ((180, -60, 60), tuple(range(-180, 180, 30))):
                for t1 in grid:
                    pd = np.round(_place(pa, pb, pc, L1, th1, float(t1)), 3)
                    dd = float(td.query(pd)[0])
                    if dd <= MIN_TAIL_CLEARANCE:
                        continue
                    for t2 in grid:
                        pe = np.round(_place(pb, pc, pd, L2, th2, float(t2)), 3)
                        de = float(te.query(pe)[0])
                        if de <= MIN_TAIL_CLEARANCE:
                            continue
                        clr = min(dd, de)
                        if best is None or clr > best[0]:
                            best = (clr, t1, t2, pd, pe, dd, de)
                if best is not None:
                    break
            _check(best is not None, f'no clash-free tail orientation for {site} {d_nm}-{e_nm}')
            _, t1, t2, pd, pe, dd, de = best
            for nm, pt, clr, tor in ((d_nm, pd, dd, t1), (e_nm, pe, de, t2)):
                next_serial += 1
                _check(next_serial <= 99999, 'serial overflow')
                coords = ''.join(f'{v:8.3f}' for v in pt)
                line = f'HETATM{next_serial:5d}  {nm:<3}{sample_line[16:30]}{coords}  0.00  0.00           C  \n'
                inserts.setdefault(anchor_idx, []).append(line)
                placed_pts.append(pt)
                placed_keys.append((site, nm))
                added_records.append(dict(
                    resname=resname, chain=ch, resseq=num, name=nm, serial=next_serial,
                    xyz=[round(float(v), 3) for v in pt], torsion_deg=tor, nearest_heavy_A=round(clr, 4),
                ))

    out_lines = []
    for idx, l in enumerate(cropped_lines):
        out_lines.append(l)
        if idx in inserts:
            out_lines.extend(inserts[idx])
    return out_lines, added_records


def prepare(source, header_path, box, ccd_root, *, margin=pocket.DEFAULT_MARGIN_A):
    """Crop 8F4J_PHO to box + margin, complete 5 tail-only lipids, exclude 3 disconnected boundary lipids."""
    _check(isinstance(source, (bytes, bytearray)), 'source must be bytes')
    _check(hashlib.sha256(source).hexdigest() == SOURCE, 'source identity mismatch')
    hdr_bytes = _pinned(header_path, HEADER)
    hdr_lines = hdr_bytes.decode('ascii').splitlines()
    _check(any(l.startswith('HEADER') and l[62:66].strip() == '8F4J' for l in hdr_lines), 'HEADER entry is not 8F4J')

    ccd_root = Path(ccd_root)
    ideals, orders = {}, {}
    for name, dig in CCD.items():
        p = ccd_root / 'ccd' / f'{name}.cif'
        lines = _pinned(p, dig).decode('ascii').splitlines()
        ideals[name], orders[name] = _ccd_ideal_and_bonds(lines, name)

    # Crop with follow_metal_links=False so distant OEY (28.8 A) and HEM F101 (11.95 A) are not dragged in.
    cropped_raw, crop_rec = pocket.crop(source, box, margin=margin, header_bytes=hdr_bytes, follow_metal_links=False)
    kept_set = set(crop_rec['kept_residues'])
    for excluded_far in ('OEY:A:602', 'HEC:V:101', 'HEM:F:101'):
        _check(excluded_far not in kept_set, f'distant cofactor unexpectedly inside pocket: {excluded_far}')

    # Explicitly exclude ONLY the 3 disconnected/missing-headgroup boundary lipids (zero links, >= 13.59 A from PHO).
    raw_lines = cropped_raw.decode('ascii').splitlines(True)
    excluded_serials = set()
    excluded_details = {}
    for l in raw_lines:
        if l.startswith('HETATM'):
            site_label = f'{l[17:20].strip()}:{l[21]}:{int(l[22:26])}{l[26].strip()}'
            if site_label in EXCLUDED_BOUNDARY_LIPIDS:
                s = int(l[6:11])
                excluded_serials.add(s)
                d = excluded_details.setdefault(site_label, dict(site=site_label, resname=l[17:20].strip(), serials=[]))
                d['serials'].append(s)
    filtered_lines = [l for l in raw_lines if not (l.startswith(('HETATM', 'CONECT')) and int(l[6:11]) in excluded_serials)]

    max_serial = max(int(l[6:11]) for l in source.decode('ascii').splitlines() if l.startswith(('ATOM  ', 'HETATM')))
    completed_lines, tail_additions = _complete_tails(filtered_lines, ideals, max_serial)
    working_bytes = ''.join(completed_lines).encode('ascii')

    # Determine coordinating HIS states inside the pocket (NE2 donors -> HID; ND1 donors -> HIE; other -> HIE).
    kept_his = {}
    for l in completed_lines:
        if l.startswith('ATOM  ') and l[17:20] == 'HIS' and l[12:16].strip() == 'CA':
            kept_his[(l[21], int(l[22:26]))] = 'HIE'
    coord_links = []
    atoms = _atoms(working_bytes.decode('ascii'))
    by_name = {l[12:27]: s for s, l in atoms.items()}
    for l in hdr_lines:
        if not l.startswith('LINK  '):
            continue
        k1, k2 = l[12:27], l[42:57]
        if k1 in by_name and k2 in by_name:
            d = math.dist(pi.xyz(atoms[by_name[k1]]), pi.xyz(atoms[by_name[k2]]))
            coord_links.append(dict(source_serials=[by_name[k1], by_name[k2]],
                                    atoms=[k1.strip(), k2.strip()], distance_A=round(d, 4)))
            for seg in (k1, k2):
                if seg[5:8] == 'HIS':
                    ch, num = seg[9], int(seg[10:14])
                    if (ch, num) in kept_his:
                        kept_his[(ch, num)] = 'HID' if seg[0:4].strip() == 'NE2' else 'HIE'

    variants = {f'{ch}:{num}': state for (ch, num), state in sorted(kept_his.items())}

    # Collect all CLA MG source serials so restore() cleans Meeko's polarized Mg -2 to formal=None, +0.000.
    cla_mg_serials = sorted(s for s, l in atoms.items() if l.startswith('HETATM') and l[17:20] == 'CLA' and l[12:16].strip() == 'MG')
    _check(len(cla_mg_serials) >= 10, f'expected >= 10 pocket CLA Mg sites, got {len(cla_mg_serials)}')

    record = dict(
        policy=POLICY,
        scope=pocket.SCOPE,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        ccd=CCD,
        charge_domain=DOMAIN,
        pocket_crop=crop_rec,
        completed_lipid_tails=tail_additions,
        excluded_incomplete_boundary_lipids=sorted(excluded_details.values(), key=lambda x: x['site']),
        his_variants=variants,
        coordination_links=coord_links,
        cla_mg_source_serials=cla_mg_serials,
        CLA='CLA Mg formal charge set to unknown (None) with +0.000 placeholder; AD4 unconditionally blocked via cofactor-unassigned-v1',
        limitations='Pocket-cropped Vina-only experimental model (AD4 blocked via cofactor-unassigned-v1); '
                    '5 tail-only incomplete lipids completed from CCD, 3 disconnected boundary lipids '
                    '(LMG B621, LMG D409, SQD F102; >= 13.59 A from PHO, 0 links) explicitly excluded',
    )
    return working_bytes, variants, orders, record


def finalize_pdbqt(working_bytes, pdbqt_text, metadata, record):
    """Replace Meeko's polarized CLA Mg (-2 / -0.761) with unassigned Mg (None / +0.000) and prepend remarks."""
    src = _atoms(working_bytes.decode('ascii'))
    cla_mg_xyz = {pi.xyz(src[s]) for s in record['cla_mg_source_serials']}
    out_lines = pdbqt_text.splitlines()
    matched = 0
    updated = [
        pocket.remark_line(record['pocket_crop']),
        'REMARK FerrumDock charge-domain ' + DOMAIN,
    ]
    for l in out_lines:
        if l.startswith(('ATOM  ', 'HETATM')) and l[77:].strip() == 'Mg' and pi.xyz(l) in cla_mg_xyz:
            s = int(l[6:11])
            metadata[s] = (None, 0)
            l = l[:70] + '+0.000' + l[76:]
            matched += 1
        updated.append(l)
    _check(matched == len(cla_mg_xyz), f'CLA Mg finalize matched {matched} != {len(cla_mg_xyz)}')
    return '\n'.join(updated) + '\n'


def validate(raw_source, working_bytes, pdbqt_text, serial_map, bonds, metadata, parents, orders, record):
    """Verify pocket-crop invariants, CLA Mg placeholders, completed tail geometry/clearance, and HIS donors."""
    excluded_sites = frozenset(item['site'] for item in record['excluded_incomplete_boundary_lipids'])
    _check(excluded_sites <= EXCLUDED_BOUNDARY_LIPIDS, f'unexpected excluded sites: {excluded_sites}')
    pocket.validate(raw_source, working_bytes, pdbqt_text, serial_map, bonds, metadata, parents,
                    record['pocket_crop'], allowed_excluded_sites=excluded_sites)
    _check('REMARK FerrumDock charge-domain ' + DOMAIN in pdbqt_text.splitlines(),
           'missing cofactor-unassigned-v1 REMARK')

    src = _atoms(working_bytes.decode('ascii'))
    out = _atoms(pdbqt_text)

    # 1. Verify all CLA Mg sites have formal=None, partial=+0.000, degree 4, and exact coords/labels.
    for old_s in record['cla_mg_source_serials']:
        ns = serial_map[old_s]
        _check(metadata[ns] == (None, 0) and float(out[ns][70:76]) == 0.0, f'CLA Mg charge mismatch at {old_s}')
        _check(out[ns][12:16].strip() == 'MG' and out[ns][77:].strip() == 'Mg', f'CLA Mg label/type mismatch at {old_s}')
        deg = sum(1 for pair in bonds if ns in pair)
        _check(deg == 4, f'CLA Mg degree {deg} != 4 at {old_s}')

    # 2. Verify FE2 A603 formal +2 and zero covalent bonds.
    fe2 = [serial_map[s] for s, l in src.items() if l.startswith('HETATM') and l[17:27] == 'FE2 A 603 ']
    _check(len(fe2) == 1 and metadata[fe2[0]] == (2, 0), 'FE2 A603 formal charge mismatch')
    _check(not any(fe2[0] in pair for pair in bonds), 'spurious covalent bond on FE2 A603')

    # 3. Verify all completed tail carbons: exact coordinates, canonical C-C bond length, and > 2.50 A clearance.
    tail_serials = {item['serial'] for item in record['completed_lipid_tails']}
    for item in record['completed_lipid_tails']:
        ns = serial_map[item['serial']]
        _check(pi.xyz(out[ns]) == tuple(item['xyz']) and out[ns][12:16].strip() == item['name'],
               f'completed tail mismatch at {item["resname"]} {item["chain"]}{item["resseq"]}:{item["name"]}')
        nbrs = [b if a == ns else a for a, b in bonds if ns in (a, b) and (b if a == ns else a) not in parents]
        _check(len(nbrs) in (1, 2), f'tail carbon {item["name"]} unexpected heavy degree {len(nbrs)}')
        for nb in nbrs:
            _check(bonds[tuple(sorted((ns, nb)))] == ('single', False), f'tail bond not single at {item["name"]}')
            d = math.dist(pi.xyz(out[ns]), pi.xyz(out[nb]))
            _check(1.42 < d < 1.62, f'tail C-C length {d:.3f} A out of range at {item["name"]}')
        pt = pi.xyz(out[ns])
        site_tag = f'{item["resname"]:<3} {item["chain"]}{item["resseq"]:4d} '
        for other_s, oline in out.items():
            if other_s == ns or oline[17:27] == site_tag:
                continue
            cutoff = 1.60 if oline[77:].strip() in ('H', 'HD') else MIN_TAIL_CLEARANCE
            d = math.dist(pt, pi.xyz(oline))
            _check(d > cutoff, f'post-export clash at completed tail {site_tag.strip()}:{item["name"]} vs {other_s} ({d:.3f} A)')

    # 3b. Verify exact residue-site and element preservation on all kept HETATM heavy atoms.
    # (Meeko chemtempgen matches templates by graph isomorphism, so symmetric atoms like
    #  BCR C1..C30 or phosphate/sulfonate O4/O5/O8/O9 may permute names within the residue.)
    ad_elem = {'A': 'C', 'C': 'C', 'CG0': 'C', 'G0': 'C', 'NA': 'N', 'NS': 'N', 'N': 'N',
               'OA': 'O', 'OS': 'O', 'O': 'O', 'SA': 'S', 'S': 'S', 'P': 'P', 'HD': 'H', 'H': 'H',
               'MG': 'MG', 'FE': 'FE', 'MN': 'MN', 'CA': 'CA', 'ZN': 'ZN', 'CL': 'CL', 'BR': 'BR', 'F': 'F', 'I': 'I'}
    for old_s, a in src.items():
        if a.startswith('HETATM') and a[76:78].strip() != 'H':
            ns = serial_map[old_s]
            _check(out[ns][17:27] == a[17:27] and pi.xyz(out[ns]) == pi.xyz(a),
                   f'HETATM residue/coord mismatch at {a[12:27]}')
            src_el = a[76:78].strip().upper()
            ad_t = out[ns][77:].strip().upper()
            out_el = ad_elem.get(ad_t, ad_t)
            _check(out_el == src_el, f'HETATM element mismatch at {a[12:27]}: {src_el} vs {out_el}')

    # 4. Verify noncovalent coordination links carry zero covalent bonds and no H clash on metal-donor HIS.
    for link in record['coordination_links']:
        a, b = serial_map[link['source_serials'][0]], serial_map[link['source_serials'][1]]
        _check(tuple(sorted((a, b))) not in bonds, f'spurious covalent bond on coordination {link["atoms"]}')
        for s_atom, label in ((a, link['atoms'][0]), (b, link['atoms'][1])):
            if 'HIS' in label:
                _check(not any(p == s_atom for p in parents.values()), f'protonated metal-donor HIS atom {label}')

    # 5. Record charge differences against raw source.
    diffs = []
    for old_s, new_s in serial_map.items():
        if old_s in tail_serials:
            continue
        a = src[old_s]
        q = a[78:80].strip()
        if q and int(q[::-1]) != metadata[new_s][0]:
            diffs.append(dict(source=old_s, exported=new_s, site=a[12:27], annotation=q, model=metadata[new_s][0]))
    record['charge_differences'] = diffs
