"""Experimental 7XRL Vina receptor (B12 cobalamin Co, ALA E223/LEU E224 tail, LYS E135 refit).

Explicit pinned Vina-only hypothesis; never modifies untouched source.pdb.
B12 Co carries placeholder +0.000 PDBQT partial charge under cofactor-unassigned-v1
and is unconditionally rejected by AD4. Isolated K+ ions coexist under pb2-308-ion02.
"""
from collections import Counter, defaultdict
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = '1f968a6fdad69386b8c230035f0d690f4eb953a5dbf70d883e668378d544b33d'
HEADER = 'd9f7105128ad0113f13fdc8ef7de02a347affa2e7a5bfd49c8e51d1b3a73a766'
CCD = {
    'B12': '075c540ddc08a5d5b78253f6c22b1eeae8f60630fae571a3d06b91f2ce0ff9d7',
    'PGO': '480550679a4b0bf89b9a5fdc34116f785fd11f55e428d565b440a098d02e47fe',
    'NH4': '98b07a03291388b90415fdcdc140e07f660d086e6202c8e85b6f6c3a7499bf28',
}
POLICY = 'pb2-7xrl-vina-v1'
DOMAIN = 'cofactor-unassigned-v1'
CO_SITES = {
    'B': (13344, (13345, 13346, 13347, 13348), 13427),
    'E': (13443, (13444, 13445, 13446, 13447), 13526),
}
K_SERIALS = (13342, 13441)
CA_SERIALS = (13341, 13440)
SPURIOUS_PAIR = (11554, 13512)  # LYS E 135 NZ (11554) - B12 E 301 O5 (13512) 1.302 A clash
B12_POLAR_H = {'N29': 2, 'N33': 2, 'N40': 2, 'N45': 2, 'N52': 2, 'N59': 1, 'N62': 2, 'O7R': 1, 'O8R': 1}


def _check(condition, message):
    if not condition:
        raise ValueError('7XRL: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data.decode('ascii').splitlines()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _coords(x):
    return ''.join(f'{v:8.3f}' for v in x)


def _kabsch(P, Q):
    import numpy as np
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = qc - pc @ R.T
    rms = float(math.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))
    return R, t, rms


def _angle(a, b, c):
    import numpy as np
    u, v = a - b, c - b
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))))))


def _verify_header(hdr, atoms):
    text = '\n'.join(hdr)
    for required in (
        'REMARK 470     ALA E 223    O',
        'REMARK 465     LEU E   224',
        'DBREF  7XRL B   46   224',
        'DBREF  7XRL E   46   224',
        'LINK         NZ  LYS E 135                 O5  B12 E 301     1555   1555  1.30',
    ):
        _check(required in text, f'missing header record: {required}')
    for ch in ('B', 'E'):
        seq = [r for l in hdr if l.startswith('SEQRES') and l[11] == ch for r in l[19:].split()]
        _check(seq[-3:] == ['VAL', 'ALA', 'LEU'], f'unexpected SEQRES tail for chain {ch}')
    names = {l[12:27]: i for i, l in atoms.items()}
    coord_links, water_links = [], []
    clash_links = 0
    for l in hdr:
        if not l.startswith('LINK  '):
            continue
        k1, k2 = l[12:27], l[42:57]
        if k1[5:8] == 'HOH' or k2[5:8] == 'HOH':
            water_links.append(dict(a=k1.strip(), b=k2.strip(), header_distance_A=float(l[73:78])))
            continue
        _check(k1 in names and k2 in names, f'unresolved header LINK: {l}')
        i, j = names[k1], names[k2]
        d = math.dist(pi.xyz(atoms[i]), pi.xyz(atoms[j]))
        _check(abs(d - float(l[73:78])) < 0.011, f'header LINK distance mismatch: {l}')
        if tuple(sorted((i, j))) == SPURIOUS_PAIR:
            clash_links += 1
        else:
            coord_links.append(dict(source_serials=[i, j], distance_A=d, a=k1.strip(), b=k2.strip()))
    _check(clash_links == 1 and len(coord_links) == 24 and len(water_links) == 4,
           f'unexpected header LINK counts: clash={clash_links}, coord={len(coord_links)}, water={len(water_links)}')
    return coord_links, water_links


def _b12_from_ccd(ccd_path):
    import gemmi
    from meeko.polymer import ResidueTemplate
    from rdkit import Chem
    _pinned(ccd_path, CCD['B12'])
    doc = gemmi.cif.read(str(ccd_path))
    cc = gemmi.make_chemcomp_from_block(doc[0])
    bmap = {
        gemmi.BondType.Single: ('single', Chem.BondType.SINGLE),
        gemmi.BondType.Double: ('double', Chem.BondType.DOUBLE),
        gemmi.BondType.Triple: ('triple', Chem.BondType.TRIPLE),
        gemmi.BondType.Aromatic: ('aromatic', Chem.BondType.AROMATIC),
    }
    heavy_atoms = {a.id: a for a in cc.atoms if a.el.name != 'H'}
    _check(len(heavy_atoms) == 91 and 'CO' in heavy_atoms, 'B12 CCD heavy atom count')
    heavy_orders = {}
    rw = Chem.RWMol()
    idx_of = {}
    for aid, a in heavy_atoms.items():
        if aid == 'CO':
            continue
        atom = Chem.Atom(a.el.atomic_number)
        q = int(round(a.charge)) if not math.isnan(a.charge) else 0
        atom.SetFormalCharge(q)
        atom.SetProp('name', aid)
        idx_of[aid] = rw.AddAtom(atom)
    for b in cc.rt.bonds:
        a1, a2 = b.id1.atom, b.id2.atom
        if a1 in heavy_atoms and a2 in heavy_atoms:
            order_name, rd_order = bmap[b.type]
            heavy_orders[tuple(sorted((a1, a2)))] = 'aromatic' if b.aromatic else order_name
            if a1 in idx_of and a2 in idx_of:
                rw.AddBond(idx_of[a1], idx_of[a2], rd_order)
    _check(len(heavy_orders) == 101, f'B12 CCD heavy bond count: {len(heavy_orders)}')
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    mol_h = Chem.AddHs(mol)
    h_idx = 0
    for a in mol_h.GetAtoms():
        if not a.HasProp('name'):
            h_idx += 1
            a.SetProp('name', f'H{h_idx:02d}')
    smiles = Chem.MolToSmiles(mol_h)
    order = list(map(int, mol_h.GetProp('_smilesAtomOutputOrder').strip('[],').split(',')))
    atom_names = [mol_h.GetAtomWithIdx(i).GetProp('name') for i in order]
    tpl = ResidueTemplate(smiles, {}, atom_names)
    return tpl, heavy_orders


def _transfer_e223_tail(atoms, lines):
    import numpy as np
    xyz = lambda l: np.array(pi.xyz(l))
    b_res = {(int(l[22:26]), l[12:16].strip()): xyz(l) for l in atoms.values()
             if l.startswith('ATOM  ') and l[21] == 'B' and int(l[22:26]) in (223, 224)}
    e_res = {(int(l[22:26]), l[12:16].strip()): xyz(l) for l in atoms.values()
             if l.startswith('ATOM  ') and l[21] == 'E' and int(l[22:26]) == 223}
    _check(set(e_res) == {(223, 'N'), (223, 'CA'), (223, 'C'), (223, 'CB')}, 'unexpected ALA E 223 atoms')
    _check(len([k for k in b_res if k[0] == 224]) == 9, 'unexpected LEU B 224 atoms')
    anchors = [(223, 'N'), (223, 'CA'), (223, 'C'), (223, 'CB')]
    R, t, rms = _kabsch(np.array([b_res[k] for k in anchors]), np.array([e_res[k] for k in anchors]))
    _check(rms < 0.05, f'ALA 223 anchor RMSD too large: {rms:.4f}')
    o_xyz = np.round(b_res[(223, 'O')] @ R.T + t, 3)
    n224_xyz = np.round(b_res[(224, 'N')] @ R.T + t, 3)
    c223, ca223 = e_res[(223, 'C')], e_res[(223, 'CA')]
    c_o = float(np.linalg.norm(c223 - o_xyz))
    c_n = float(np.linalg.norm(c223 - n224_xyz))
    a1, a2, a3 = _angle(ca223, c223, o_xyz), _angle(ca223, c223, n224_xyz), _angle(o_xyz, c223, n224_xyz)
    _check(1.18 < c_o < 1.28 and 1.28 < c_n < 1.38 and abs((a1 + a2 + a3) - 360.0) < 1.0,
           f'ALA E 223 peptide geometry invalid: C-O={c_o:.3f} C-N={c_n:.3f} sum={a1+a2+a3:.2f}')
    b223_o = next(l for l in lines if l.startswith('ATOM  ') and l[21] == 'B'
                  and int(l[22:26]) == 223 and l[12:16].strip() == 'O')
    serial = max(atoms)
    added_lines, added_records = [], []
    other_pts = [pi.xyz(l) for l in atoms.values() if not (l[21] == 'E' and int(l[22:26]) == 223)]

    def emit_atom(src_line, pt, resseq):
        nonlocal serial
        serial += 1
        nearest = min(math.dist(pt, p) for p in other_pts)
        _check(nearest > 2.5, f'added tail clash at {src_line[12:16].strip()} E{resseq}: {nearest:.3f}')
        line = (f'ATOM  {serial:5d}' + src_line[11:21] + 'E' + src_line[22:30]
                + _coords(pt) + '  0.00  0.00' + src_line[66:])
        added_lines.append(line)
        added_records.append(dict(serial=serial, resname=src_line[17:20].strip(), chain='E',
                                  resseq=resseq, atom=src_line[12:16].strip(),
                                  xyz=pt.tolist(), nearest_A=nearest))

    emit_atom(b223_o, o_xyz, 223)
    leu_pts = {}
    for l in lines:
        if l.startswith('ATOM  ') and l[21] == 'B' and int(l[22:26]) == 224:
            pt = np.round(xyz(l) @ R.T + t, 3)
            leu_pts[l[12:16].strip()] = pt
            emit_atom(l, pt, 224)
    vol = float(np.linalg.det(np.array([leu_pts['N'] - leu_pts['CA'],
                                        leu_pts['C'] - leu_pts['CA'],
                                        leu_pts['CB'] - leu_pts['CA']])))
    _check(vol > 1.5, f'LEU E 224 CA chirality invalid: {vol:.3f}')
    meta = dict(anchor_rmsd_A=rms, c_o_A=c_o, c_n_A=c_n, peptide_angle_sum_deg=a1 + a2 + a3,
                leu_ca_volume_A3=vol, atoms=added_records)
    return added_lines, meta


def _refit_lys_e135(atoms):
    import numpy as np
    xyz = lambda l: np.array(pi.xyz(l))
    b_res = {(int(l[22:26]), l[12:16].strip()): xyz(l) for l in atoms.values()
             if l.startswith('ATOM  ') and l[21] == 'B' and int(l[22:26]) in (134, 135, 136)}
    e_res = {(int(l[22:26]), l[12:16].strip()): xyz(l) for l in atoms.values()
             if l.startswith('ATOM  ') and l[21] == 'E' and int(l[22:26]) in (134, 135, 136)}
    anchors = [(r, a) for r in (134, 135, 136) for a in ('N', 'CA', 'C', 'O')]
    R, t, rms = _kabsch(np.array([b_res[k] for k in anchors]), np.array([e_res[k] for k in anchors]))
    _check(rms < 0.15, f'LYS 135 backbone anchor RMSD too large: {rms:.4f}')
    o5_raw = xyz(atoms[SPURIOUS_PAIR[1]])
    raw_dist = float(np.linalg.norm(xyz(atoms[SPURIOUS_PAIR[0]]) - o5_raw))
    _check(abs(raw_dist - 1.302) < 0.01, f'unexpected raw LYS E135 NZ-B12 O5 distance: {raw_dist:.4f}')
    other_pts = [pi.xyz(l) for l in atoms.values() if not (l[21] == 'E' and int(l[22:26]) == 135)]
    moved = {}
    records = []
    for an in ('CB', 'CG', 'CD', 'CE', 'NZ'):
        serial = next(s for s, l in atoms.items()
                      if l.startswith('ATOM  ') and l[21] == 'E'
                      and int(l[22:26]) == 135 and l[12:16].strip() == an)
        before = list(pi.xyz(atoms[serial]))
        after = np.round(b_res[(135, an)] @ R.T + t, 3)
        nearest = min(math.dist(after, p) for p in other_pts)
        _check(nearest > 2.5, f'refit LYS E135 {an} clash: {nearest:.3f}')
        moved[serial] = after
        records.append(dict(serial=serial, atom=an, before=before, after=after.tolist(), nearest_A=nearest))
    pts = {r['atom']: np.array(r['after']) for r in records}
    n, ca, c = e_res[(135, 'N')], e_res[(135, 'CA')], e_res[(135, 'C')]
    bonds_len = [float(np.linalg.norm(ca - pts['CB']))] + [
        float(np.linalg.norm(pts[a] - pts[b])) for a, b in (('CB', 'CG'), ('CG', 'CD'), ('CD', 'CE'), ('CE', 'NZ'))
    ]
    _check(all(1.45 < d < 1.58 for d in bonds_len), f'refit LYS E135 bond lengths invalid: {bonds_len}')
    vol = float(np.linalg.det(np.array([n - ca, c - ca, pts['CB'] - ca])))
    _check(vol > 1.5, f'refit LYS E135 CA chirality invalid: {vol:.3f}')
    new_o5_dist = float(np.linalg.norm(pts['NZ'] - o5_raw))
    _check(new_o5_dist > 2.5, f'refit LYS E135 NZ still too close to B12 O5: {new_o5_dist:.3f}')
    meta = dict(anchor_rmsd_A=rms, raw_nz_o5_A=raw_dist, refit_nz_o5_A=new_o5_dist,
                bond_lengths_A=bonds_len, ca_volume_A3=vol, moved_atoms=records)
    return moved, meta


def prepare(data, header, root):
    """Build explicit pinned 7XRL model and Meeko parser view; untouched source is preserved separately."""
    _check(pi.sha256(data) == SOURCE, 'unverified source')
    hdr = _pinned(header, HEADER)
    for name, digest in CCD.items():
        _pinned(Path(root) / 'ccd' / (name + '.cif'), digest)
    b12_tpl, b12_orders = _b12_from_ccd(Path(root) / 'ccd' / 'B12.cif')
    lines = data.decode('ascii').splitlines(True)
    atoms = _atoms(data.decode('ascii'))
    _check(len(atoms) == 13533, f'unexpected source atom count: {len(atoms)}')
    coord_links, water_links = _verify_header(hdr, atoms)

    # Verify B12 graph and source CONECTs
    edges = {(int(l[6:11]), int(l[k:k + 5])) for l in lines if l.startswith('CONECT')
             for k in range(11, len(l), 5) if l[k:k + 5].strip()}
    co_atoms = {}
    co_pairs = []
    axial_n3b = []
    for ch, (co_ser, n_sers, n3b_ser) in CO_SITES.items():
        site = {l[12:16].strip(): s for s, l in atoms.items() if l[17:20] == 'B12' and l[21] == ch}
        _check(len(site) == 91 and site['CO'] == co_ser and site['N3B'] == n3b_ser, f'B12 {ch}301 atom mismatch')
        _check(atoms[co_ser][76:80] == 'Co2+', f'B12 {ch}301 CO charge/element mismatch')
        _check(tuple(site[n] for n in ('N21', 'N22', 'N23', 'N24')) == n_sers, f'B12 {ch}301 corrin N serials')
        sids = set(site.values())
        expected_internal = {tuple(sorted((site[a], site[b]))) for a, b in b12_orders}
        actual_internal = {tuple(sorted((u, v))) for u, v in edges if u in sids and v in sids}
        _check(actual_internal == expected_internal, f'B12 {ch}301 internal CONECT mismatch')
        ext = {tuple(sorted((u, v))) for u, v in edges if (u in sids) != (v in sids)}
        _check(ext == ({SPURIOUS_PAIR} if ch == 'E' else set()), f'B12 {ch}301 unexpected external CONECT: {ext}')
        co_atoms[co_ser] = atoms[co_ser]
        for ns in n_sers:
            d = math.dist(pi.xyz(atoms[co_ser]), pi.xyz(atoms[ns]))
            _check(1.75 < d < 2.00, f'B12 {ch}301 Co-N bond length: {d:.3f}')
            co_pairs.append((co_ser, ns))
        d_ax = math.dist(pi.xyz(atoms[co_ser]), pi.xyz(atoms[n3b_ser]))
        _check(2.15 < d_ax < 2.45, f'B12 {ch}301 axial Co-N3B distance: {d_ax:.3f}')
        axial_n3b.append(dict(chain=ch, co_source_serial=co_ser, n3b_source_serial=n3b_ser, distance_A=d_ax))

    k_ions = {}
    for ks in K_SERIALS:
        l = atoms[ks]
        _check(l.startswith('HETATM') and l[17:20].strip() == 'K' and l[76:80] == ' K1+',
               f'unexpected K+ ion at serial {ks}')
        _check(not any(u == ks or v == ks for u, v in edges), f'K+ serial {ks} has CONECT')
        k_ions[ks] = l
    for cs in CA_SERIALS:
        l = atoms[cs]
        _check(l.startswith('HETATM') and l[17:20].strip() == 'CA' and l[76:80] == 'Ca2+',
               f'unexpected Ca2+ ion at serial {cs}')

    added_lines, tail_meta = _transfer_e223_tail(atoms, lines)
    moved_lys, lys_meta = _refit_lys_e135(atoms)
    e223_cb = next(s for s, l in atoms.items() if l.startswith('ATOM  ') and l[21] == 'E'
                   and int(l[22:26]) == 223 and l[12:16].strip() == 'CB')

    # Full modeled PDB (contains moved LYS E135, added ALA E223 O + LEU E224, drops spurious 11554-13512 CONECT)
    modeled_lines = []
    view_lines = []
    skip_view = set(co_atoms) | set(k_ions)
    for l in lines:
        if l.startswith(('ATOM  ', 'HETATM')):
            s = int(l[6:11])
            cur = (l[:30] + _coords(moved_lys[s]) + l[54:]) if s in moved_lys else l
            modeled_lines.append(cur)
            if s not in skip_view:
                view_lines.append(cur)
            if s == e223_cb:
                modeled_lines.extend(added_lines)
                view_lines.extend(added_lines)
        elif l.startswith('CONECT'):
            u = int(l[6:11])
            nbs = [int(l[k:k + 5]) for k in range(11, len(l), 5) if l[k:k + 5].strip()]
            nbs_mod = [v for v in nbs if tuple(sorted((u, v))) != SPURIOUS_PAIR]
            if nbs_mod:
                modeled_lines.append(f'CONECT{u:5d}' + ''.join(f'{v:5d}' for v in nbs_mod) + '\n')
            if u not in skip_view:
                nbs_view = [v for v in nbs_mod if v not in skip_view]
                if nbs_view:
                    view_lines.append(f'CONECT{u:5d}' + ''.join(f'{v:5d}' for v in nbs_view) + '\n')
        else:
            modeled_lines.append(l)
            view_lines.append(l)

    full = ''.join(modeled_lines).encode('ascii')
    # Only the parser view swaps symmetric phosphodiester O4/O5 (B12) and C-terminal LEU E224 O/OXT.
    for i, j in ((13412, 13413), (13511, 13512)):
        a = next(k for k, line in enumerate(view_lines) if line.startswith('HETATM') and int(line[6:11]) == i)
        b = next(k for k, line in enumerate(view_lines) if line.startswith('HETATM') and int(line[6:11]) == j)
        view_lines[a], view_lines[b] = view_lines[b], view_lines[a]
    lo = next(k for k, line in enumerate(view_lines) if line.startswith('ATOM  ') and line[21] == 'E'
              and int(line[22:26]) == 224 and line[12:16].strip() == 'O')
    loxt = next(k for k, line in enumerate(view_lines) if line.startswith('ATOM  ') and line[21] == 'E'
                and int(line[22:26]) == 224 and line[12:16].strip() == 'OXT')
    view_lines[lo], view_lines[loxt] = view_lines[loxt], view_lines[lo]
    view = ''.join(view_lines).encode('ascii')
    _check(len(_atoms(full.decode('ascii'))) == 13543, 'modeled atom count')
    record = dict(
        policy=POLICY,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        ccd=CCD,
        modeled_sha256=pi.sha256(full),
        charge_domain=DOMAIN,
        tail_transfer=tail_meta,
        lys_e135_refit=lys_meta,
        dropped_spurious_conect=list(SPURIOUS_PAIR),
        b12_axial_n3b=axial_n3b,
        header_coordination=coord_links,
        header_water_links_absent=water_links,
        B12='Co formal +2 (matching source Co2+), N23 -1, O5 -1; Co PDBQT partial charge is +0.000 placeholder',
        K='isolated K+ (+1) coexisting under pb2-308-ion02',
        limitations='Vina only (cofactor-unassigned-v1); no Co redox/coordination energy or AD4 electrostatics',
    )
    return full, view, {'B12': b12_tpl}, co_atoms, co_pairs, k_ions, b12_orders, record


def restore(text, bonds, metadata, co_atoms, co_pairs, k_ions, full_atoms):
    """Re-attach B12 Co (+0.000 placeholder, 4 Co-N single bonds each) and isolated K+ ions."""
    out = _atoms(text)
    coord_to_serial = {pi.xyz(l): s for s, l in out.items() if l[77:].strip() not in ('H', 'HD')}
    lines = ['REMARK FerrumDock charge-domain ' + DOMAIN, text.rstrip('\n')]
    co_exported = {}
    for co_ser in sorted(co_atoms):
        l = co_atoms[co_ser]
        s = len(metadata) + 1
        _check(s not in metadata and l[76:78].strip().title() == 'Co', 'Co restore mapping')
        co_exported[co_ser] = s
        metadata[s] = (2, 0)
        lines.append(f'HETATM{s:5}' + l[11:66] + '    +0.000 Co')
    for co_ser, n_ser in co_pairs:
        n_exp = coord_to_serial.get(pi.xyz(full_atoms[n_ser]))
        _check(n_exp is not None, f'missing exported corrin N for source serial {n_ser}')
        bonds[tuple(sorted((co_exported[co_ser], n_exp)))] = ('single', False)
    k_exported = []
    for k_ser in sorted(k_ions):
        l = k_ions[k_ser]
        s = len(metadata) + 1
        _check(s not in metadata and l[76:78].strip().title() == 'K', 'K restore mapping')
        metadata[s] = (1, 0)
        lines.append(f'HETATM{s:5}' + l[11:66] + '    +1.000 K ')
        k_exported.append(dict(source_serial=k_ser, serial=s, element='K', charge=1))
    return '\n'.join(lines) + '\n', k_exported


def validate(full, text, sm, bonds, meta, parents, b12_orders, rec):
    """Independently verify heavy bijection, B12 graph/charges/polar H, tail, LYS E135, ions and charges."""
    src = _atoms(full.decode('ascii'))
    out = _atoms(text)
    _check(len(sm) == 13543 and len(set(sm.values())) == 13543, 'heavy map cardinality')
    _check(f'REMARK FerrumDock charge-domain {DOMAIN}' in text.splitlines(), 'missing charge-domain remark')
    _check(all(meta[h] == (0, 0) for h in parents), 'non-neutral polar H')

    counts = Counter(parents.values())
    rec['charge_differences'] = []
    groups = defaultdict(dict)
    for i, s in sm.items():
        a = src[i]
        if a[17:20] in ('ARG', 'HIS'):
            groups[a[17:27]][a[12:16].strip()] = s
        q = a[78:80].strip()
        if q and int(q[::-1]) != meta[s][0]:
            _check(a[17:20] in ('ARG', 'HIS'), f'unexpected charge conflict at {a[12:27]}')
            rec['charge_differences'].append(
                dict(source=i, exported=s, site=a[12:27], annotation=q, model=meta[s][0])
            )
    _check(Counter(k[:3] for k in groups) == {'ARG': 100, 'HIS': 22}, 'ARG/HIS site count')
    for label, g in groups.items():
        if label.startswith('ARG'):
            _check(meta[g['NH1']] == (1, 0) and meta[g['NH2']] == (0, 0) and meta[g['NE']] == (0, 0),
                   f'ARG charge state mismatch at {label}')
            _check(counts[g['NH1']] == 2 and counts[g['NH2']] == 2 and counts[g['NE']] == 1,
                   f'ARG polar H mismatch at {label}')
        else:
            _check(meta[g['ND1']] == (0, 0) and meta[g['NE2']] == (0, 0), f'HIS charge mismatch at {label}')
            _check(counts[g['ND1']] == 0 and counts[g['NE2']] == 1, f'HIS polar H mismatch at {label}')

    # Check both B12 cofactors
    for ch, (co_ser, n_sers, n3b_ser) in CO_SITES.items():
        site = {src[i][12:16].strip(): s for i, s in sm.items()
                if src[i][17:20] == 'B12' and src[i][21] == ch}
        _check(len(site) == 91, f'B12 {ch}301 exported heavy count')
        for an, s in site.items():
            # Verify atom name, residue, chain, and coordinate identity
            src_i = next(i for i, es in sm.items() if es == s)
            _check(out[s][12:16].strip() == an and out[s][17:20] == 'B12'
                   and out[s][21] == ch and out[s][30:54] == src[src_i][30:54],
                   f'B12 {ch}301 identity mismatch at {an}')
            expected_q = 2 if an == 'CO' else (-1 if an in ('N23', 'O5') else 0)
            _check(meta[s] == (expected_q, 0), f'B12 {ch}301 formal charge at {an}')
            _check(counts[s] == B12_POLAR_H.get(an, 0), f'B12 {ch}301 polar H count at {an}')
        _check(out[site['CO']][77:].strip() == 'Co' and float(out[site['CO']][70:76]) == 0.0,
               f'B12 {ch}301 CO PDBQT type/charge')
        members = set(site.values())
        actual = {pair: v for pair, v in bonds.items()
                  if members.intersection(pair) and not set(pair).intersection(parents)}
        expected = {tuple(sorted((site[a], site[b]))): (order, False)
                    for (a, b), order in b12_orders.items()}
        _check(actual == expected, f'B12 {ch}301 heavy bond graph mismatch')
        # Axial N3B is noncovalent coordination, not in bonds
        _check(tuple(sorted((sm[co_ser], sm[n3b_ser]))) not in bonds, f'spurious B12 {ch}301 Co-N3B bond')

    # Verify LYS E 135 NZ - B12 E 301 O5 is NOT bonded and clear
    nz_e, o5_e = sm[SPURIOUS_PAIR[0]], sm[SPURIOUS_PAIR[1]]
    _check(tuple(sorted((nz_e, o5_e))) not in bonds, 'spurious LYS E135-B12 O5 bond')
    _check(math.dist(pi.xyz(out[nz_e]), pi.xyz(out[o5_e])) > 2.5, 'LYS E135 NZ too close to B12 O5')
    _check(meta[nz_e] == (1, 0) and counts[nz_e] == 3, 'LYS E135 NZ protonation state')
    for mv in rec['lys_e135_refit']['moved_atoms']:
        _check(tuple(mv['after']) == pi.xyz(out[sm[mv['serial']]]), f'moved LYS E135 atom {mv["atom"]}')

    # Verify ALA E 223 O + LEU E 224 peptide link & C-terminal carboxylate
    e223_c = sm[next(i for i, l in src.items() if l[21] == 'E' and int(l[22:26]) == 223 and l[12:16].strip() == 'C')]
    e223_o = sm[next(a['serial'] for a in rec['tail_transfer']['atoms'] if a['resseq'] == 223 and a['atom'] == 'O')]
    e224_n = sm[next(a['serial'] for a in rec['tail_transfer']['atoms'] if a['resseq'] == 224 and a['atom'] == 'N')]
    e224_oxt = sm[next(a['serial'] for a in rec['tail_transfer']['atoms'] if a['resseq'] == 224 and a['atom'] == 'OXT')]
    _check(tuple(sorted((e223_c, e223_o))) in bonds and bonds.get(tuple(sorted((e223_c, e224_n)))) == ('single', False),
           'ALA E223-LEU E224 peptide connectivity')
    _check(meta[e224_oxt] == (-1, 0) and counts[e224_oxt] == 0, 'LEU E224 C-terminal carboxylate')

    # Verify isolated K+, Ca2+, NH4+, PGO
    for ks in K_SERIALS:
        s = sm[ks]
        _check(out[s][77:].strip() == 'K' and meta[s] == (1, 0) and float(out[s][70:76]) == 1.0, 'K+ identity')
        _check(not any(s in pair for pair in bonds), 'K+ unexpectedly bonded')
    for cs in CA_SERIALS:
        s = sm[cs]
        _check(out[s][77:].strip() == 'Ca' and meta[s] == (2, 0), 'Ca2+ identity')
        _check(not any(s in pair for pair in bonds), 'Ca2+ unexpectedly bonded')
    for ch in ('A', 'D'):
        nh4 = [sm[i] for i, l in src.items() if l[17:20] == 'NH4' and l[21] == ch]
        _check(len(nh4) == 1 and meta[nh4[0]] == (1, 0) and counts[nh4[0]] == 4, f'NH4 {ch}604 state')
        pgo = [sm[i] for i, l in src.items() if l[17:20] == 'PGO' and l[21] == ch]
        _check(len(pgo) == 5 and sum(counts[s] for s in pgo) == 2 and all(meta[s] == (0, 0) for s in pgo),
               f'PGO {ch}601 state')
