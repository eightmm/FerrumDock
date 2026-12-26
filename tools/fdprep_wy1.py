"""Experimental 7WY1_D0L Vina receptor (MI9 oxomolybdenum mesoporphyrin IX + 2 XCY + SYN + SOR).

Explicit pinned opt-in Vina-only hypothesis under experimental-mo-metd-v1; never
modifies untouched source.pdb.  AutoDock Vina 1.2.7 has no native Mo parameter;
experimental-mo-metd-v1 maps bonded cofactor Element::Mo to Vina's generic
spherical Met_D type with +0.000 placeholder partial charges and unconditionally
rejects AD4.
"""
from collections import Counter
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = '8feb3aa4306d85b3b2fc84276f71263fc94d8cef81fca89d28396d54f8c2a60a'
HEADER = 'd4400b51034d17d36b31ee0a94da1bdf3822e1abca3955d61135eeb74f9107ce'
CCD = {
    'MI9': '3eb39ba4d40d3f4e0da3f0cebebc64332a4f044d6e54c2035f8d19163249d3ef',
    'SYN': 'eeda29b732b7418d33fcd1afb8a42d5b39331f2f67b588fba0c1261b2aa9310a',
    'SOR': '70afd611a8ff935be2b5ceaab661d1c1e3ece2feb35297c7475779761d057f27',
}
POLICY = 'pb2-7wy1-experimental-mo-vina-v1'
DOMAIN = 'experimental-mo-metd-v1'
MI9_SITES = (('A', 501), ('B', 501))
MI9_CARBOXYLATES = (('C11', 'O12', 'O13'), ('C34', 'O35', 'O36'))
MI9_DEPROT = frozenset({'O13', 'O35'})
AXIAL_CYS = (('A', 400), ('B', 400))
SYN_SITES = (('A', 503), ('B', 503))
SOR_SITE = ('B', 504)


def _check(condition, message):
    if not condition:
        raise ValueError('7WY1: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data.decode('ascii').splitlines()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _ccd_path(ccd_root, name):
    return Path(ccd_root) / 'ccd' / f'{name}.cif'


def _ccd_template(ccd_path, digest, *, exclude=(), deprot=()):
    import gemmi
    from meeko.polymer import ResidueTemplate
    from rdkit import Chem

    _pinned(ccd_path, digest)
    doc = gemmi.cif.read(str(ccd_path))
    cc = gemmi.make_chemcomp_from_block(doc[0])
    bmap = {
        gemmi.BondType.Single: ('single', Chem.BondType.SINGLE),
        gemmi.BondType.Double: ('double', Chem.BondType.DOUBLE),
        gemmi.BondType.Triple: ('triple', Chem.BondType.TRIPLE),
        gemmi.BondType.Aromatic: ('aromatic', Chem.BondType.AROMATIC),
    }
    heavy = {a.id: a for a in cc.atoms if a.el.name != 'H'}
    heavy_orders = {}
    rw = Chem.RWMol()
    idx_of = {}
    for aid, a in heavy.items():
        if aid in exclude:
            continue
        at = Chem.Atom(a.el.atomic_number)
        q = -1 if aid in deprot else (int(round(a.charge)) if not math.isnan(a.charge) else 0)
        at.SetFormalCharge(q)
        at.SetProp('name', aid)
        idx_of[aid] = rw.AddAtom(at)
    for b in cc.rt.bonds:
        a1, a2 = b.id1.atom, b.id2.atom
        if a1 in heavy and a2 in heavy:
            order_name, rd_order = bmap[b.type]
            heavy_orders[tuple(sorted((a1, a2)))] = 'aromatic' if b.aromatic else order_name
            if a1 in idx_of and a2 in idx_of:
                rw.AddBond(idx_of[a1], idx_of[a2], rd_order)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    rd_bmap = {
        Chem.BondType.SINGLE: 'single',
        Chem.BondType.DOUBLE: 'double',
        Chem.BondType.TRIPLE: 'triple',
        Chem.BondType.AROMATIC: 'aromatic',
    }
    for b in mol.GetBonds():
        a1 = b.GetBeginAtom().GetProp('name')
        a2 = b.GetEndAtom().GetProp('name')
        key = tuple(sorted((a1, a2)))
        _check(key in heavy_orders, f'unexpected sanitized bond {key}')
        heavy_orders[key] = 'aromatic' if b.GetIsAromatic() else rd_bmap[b.GetBondType()]
    mol_h = Chem.AddHs(mol)
    h_idx = 0
    for a in mol_h.GetAtoms():
        if not a.HasProp('name'):
            h_idx += 1
            a.SetProp('name', f'H{h_idx:02d}')
    smiles = Chem.MolToSmiles(mol_h)
    order = list(map(int, mol_h.GetProp('_smilesAtomOutputOrder').strip('[],').split(',')))
    tpl = ResidueTemplate(smiles, {}, [mol_h.GetAtomWithIdx(i).GetProp('name') for i in order])
    return tpl, heavy_orders


def _verify_header(hdr, atoms):
    _check(any(l.startswith('HEADER') and l[62:66].strip() == '7WY1' for l in hdr),
           'missing header evidence for 7WY1')
    names = {l[12:27]: s for s, l in atoms.items()}
    coord_links = []
    for l in hdr:
        if not l.startswith('LINK  '):
            continue
        k1, k2 = l[12:27], l[42:57].ljust(15)
        s1, s2 = l[59:65].strip(), l[66:72].strip()
        _check(s1 == s2 and k1 in names and k2 in names, f'unexpected LINK in 7WY1: {l.strip()}')
        i, j = names[k1], names[k2]
        d = math.dist(pi.xyz(atoms[i]), pi.xyz(atoms[j]))
        _check(abs(d - float(l[73:78])) < 0.015, f'LINK distance mismatch {k1.strip()} - {k2.strip()}')
        coord_links.append(dict(source_serials=[i, j], a=k1.strip(), b=k2.strip(), distance_A=d))
    _check(len(coord_links) == 2
           and all('CYS' in x['a'] and 'SG' in x['a'] and 'MI9' in x['b'] and 'MO' in x['b'] for x in coord_links),
           f'unexpected 7WY1 LINK records: {len(coord_links)}')
    return coord_links


def prepare(raw_data, selected_data, header, ccd_root):
    """Verify pinned 7WY1 source/header/CCDs and build Meeko view omitting MI9 MO and oxo O."""
    _check(pi.sha256(raw_data) == SOURCE, 'unverified source')
    _check(raw_data == selected_data, 'unexpected biological selection delta on 7WY1')
    hdr = _pinned(header, HEADER)
    from meeko.polymer import ResidueTemplate

    mi9_tpl, mi9_orders = _ccd_template(_ccd_path(ccd_root, 'MI9'), CCD['MI9'],
                                        exclude=('MO', 'O'), deprot=MI9_DEPROT)
    syn_tpl, syn_orders = _ccd_template(_ccd_path(ccd_root, 'SYN'), CCD['SYN'])
    sor_tpl, sor_orders = _ccd_template(_ccd_path(ccd_root, 'SOR'), CCD['SOR'])
    _check(len(mi9_orders) == 51 and len(syn_orders) == 8 and len(sor_orders) == 11,
           'unexpected CCD bond counts')

    lines = selected_data.decode('ascii').splitlines(True)
    atoms = _atoms(selected_data.decode('ascii'))
    _check(len(atoms) == 7444, f'unexpected atom count: {len(atoms)}')
    coord_links = _verify_header(hdr, atoms)

    edges = {(int(l[6:11]), int(l[k:k + 5])) for l in lines if l.startswith('CONECT')
             for k in range(11, len(l), 5) if l[k:k + 5].strip()}

    mo_atoms, oxo_atoms, mi9_metal_pairs = {}, {}, []
    for ch, num in MI9_SITES:
        site = {l[12:16].strip(): s for s, l in atoms.items()
                if l[17:20] == 'MI9' and l[21] == ch and int(l[22:26]) == num}
        _check(len(site) == 44 and {'MO', 'O', 'N14', 'N24', 'N31', 'N37'} <= set(site),
               f'MI9 {ch}{num} atom set mismatch')
        _check(atoms[site['MO']][76:78].strip().title() == 'Mo'
               and atoms[site['O']][76:78].strip().title() == 'O', f'MI9 {ch}{num} MO/O elements')
        sids = set(site.values())
        _check(not any((u in sids) != (v in sids) for u, v in edges), f'MI9 {ch}{num} external CONECT')
        d_oxo = math.dist(pi.xyz(atoms[site['MO']]), pi.xyz(atoms[site['O']]))
        _check(1.65 < d_oxo < 1.90, f'MI9 {ch}{num} MO=O bond length: {d_oxo:.3f}')
        mo_atoms[site['MO']] = atoms[site['MO']]
        oxo_atoms[site['O']] = atoms[site['O']]
        mi9_metal_pairs.append((site['MO'], site['O'], 'double'))
        for n_name in ('N14', 'N24', 'N31', 'N37'):
            d_n = math.dist(pi.xyz(atoms[site['MO']]), pi.xyz(atoms[site[n_name]]))
            _check(1.95 < d_n < 2.25, f'MI9 {ch}{num} MO-{n_name} bond length: {d_n:.3f}')
            mi9_metal_pairs.append((site['MO'], site[n_name], 'single'))

    skip = set(mo_atoms) | set(oxo_atoms)
    view_lines = []
    for l in lines:
        if l.startswith(('ATOM  ', 'HETATM')) and int(l[6:11]) in skip:
            continue
        if l.startswith('CONECT'):
            u = int(l[6:11])
            if u in skip:
                continue
            nbs = [int(l[k:k + 5]) for k in range(11, len(l), 5)
                   if l[k:k + 5].strip() and int(l[k:k + 5]) not in skip]
            if nbs:
                view_lines.append(f'CONECT{u:5d}' + ''.join(f'{v:5d}' for v in nbs) + '\n')
            continue
        view_lines.append(l)

    # Align symmetric propionate carboxylate O order in parser view only so exported
    # PDBQT atom names and formal charges match MI9.cif identically.
    for ch, num in MI9_SITES:
        for _, o1, o2 in MI9_CARBOXYLATES:
            ia = next(k for k, line in enumerate(view_lines) if line.startswith('HETATM')
                      and line[17:20] == 'MI9' and line[21] == ch and int(line[22:26]) == num
                      and line[12:16].strip() == o1)
            ib = next(k for k, line in enumerate(view_lines) if line.startswith('HETATM')
                      and line[17:20] == 'MI9' and line[21] == ch and int(line[22:26]) == num
                      and line[12:16].strip() == o2)
            if (mi9_tpl.atom_names.index(o1) < mi9_tpl.atom_names.index(o2)) != (ia < ib):
                view_lines[ia], view_lines[ib] = view_lines[ib], view_lines[ia]

    templates = {
        'XCY': ResidueTemplate(
            'C(=O)C([H])(N[H])C([H])([H])[S-]',
            {0: 'C-term', 4: 'N-term'},
            'C O CA HA N H CB HB2 HB3 SG'.split(),
        ),
        'MI9': mi9_tpl,
        'SYN': syn_tpl,
        'SOR': sor_tpl,
    }
    variants = {f'{ch}:{num}': 'XCY' for ch, num in AXIAL_CYS}
    record = dict(
        policy=POLICY,
        source_sha256=SOURCE,
        modeled_sha256=SOURCE,
        header_sha256=HEADER,
        ccd=CCD,
        charge_domain=DOMAIN,
        mi9_sites=[f'{ch}:{num}' for ch, num in MI9_SITES],
        axial_cys_thiolates=[f'{ch}:{num}' for ch, num in AXIAL_CYS],
        coordination=coord_links,
        MI9=(
            'MO formal unknown (None) and oxo O formal 0 with +0.000 placeholders (MO=O double, '
            '4 MO-N single); N31/N37 -1; propionates O13/O35 -1 each'
        ),
        limitations=(
            'Opt-in Vina-only spherical Met_D approximation for Element::Mo (experimental-mo-metd-v1; '
            'not in upstream Vina 1.2.7; AD4 unconditionally rejected). No Mo coordination or '
            'electrostatics model; Mo oxidation state is unassigned.'
        ),
    )
    return selected_data, ''.join(view_lines).encode('ascii'), templates, variants, mo_atoms, oxo_atoms, mi9_metal_pairs, mi9_orders, record


def restore(text, bonds, metadata, mo_atoms, oxo_atoms, mi9_metal_pairs, working_atoms):
    """Re-attach MI9 MO (+0.000, Mo) and oxo O (+0.000, OA) with MO=O double and 4 MO-N single bonds."""
    out = _atoms(text)
    coord_to_serial = {pi.xyz(l): s for s, l in out.items() if l[77:].strip() not in ('H', 'HD')}
    lines = ['REMARK FerrumDock charge-domain ' + DOMAIN, text.rstrip('\n')]
    exported = {}
    for src_s in sorted(mo_atoms):
        l = mo_atoms[src_s]
        s = len(metadata) + 1
        _check(s not in metadata and l[76:78].strip().title() == 'Mo', f'MO restore mapping at {src_s}')
        exported[src_s] = s
        metadata[s] = (None, 0)
        lines.append(f'HETATM{s:5}' + l[11:66] + '    +0.000 Mo')
    for src_s in sorted(oxo_atoms):
        l = oxo_atoms[src_s]
        s = len(metadata) + 1
        _check(s not in metadata and l[76:78].strip().title() == 'O', f'oxo O restore mapping at {src_s}')
        exported[src_s] = s
        metadata[s] = (0, 0)
        lines.append(f'HETATM{s:5}' + l[11:66] + '    +0.000 OA')
    for u, v, order in mi9_metal_pairs:
        eu = exported[u]
        ev = exported[v] if v in exported else coord_to_serial.get(pi.xyz(working_atoms[v]))
        _check(ev is not None, f'missing exported MI9 partner for source serial {v}')
        bonds[tuple(sorted((eu, ev)))] = (order, False)
    return '\n'.join(lines) + '\n'


def validate(working, text, sm, bonds, meta, parents, mi9_orders, rec):
    """Independently verify heavy bijection, MI9 graph/resonances/MO=O, axial XCY, SYN and SOR."""
    src = _atoms(working.decode('ascii'))
    out = _atoms(text)
    _check(len(sm) == 7444 and len(set(sm.values())) == 7444, 'heavy map cardinality')
    _check(f'REMARK FerrumDock charge-domain {DOMAIN}' in text.splitlines(), 'missing charge-domain remark')
    _check(all(meta[h] == (0, 0) for h in parents), 'non-neutral polar H')

    counts = Counter(parents.values())
    rec['charge_differences'] = []
    for i, s in sm.items():
        a = src[i]
        q = a[78:80].strip()
        if q and int(q[::-1]) != meta[s][0]:
            _check(a[17:20] in ('ARG', 'HIS'), f'unexpected charge conflict at {a[12:27]}')
            rec['charge_differences'].append(
                dict(source=i, exported=s, site=a[12:27], annotation=q, model=meta[s][0])
            )

    for ch, num in MI9_SITES:
        site = {src[i][12:16].strip(): (i, sm[i]) for i in src
                if src[i][17:20] == 'MI9' and src[i][21] == ch and int(src[i][22:26]) == num}
        _check(len(site) == 44, f'MI9 {ch}{num} exported heavy count')
        for an, (src_i, s) in site.items():
            _check(out[s][12:16].strip() == an and out[s][17:20] == 'MI9'
                   and out[s][21] == ch and out[s][30:54] == src[src_i][30:54],
                   f'MI9 {ch}{num} identity mismatch at {an}')
            _check(counts[s] == 0, f'MI9 {ch}{num} unexpected polar H at {an}')
        mo_s, ox_s = site['MO'][1], site['O'][1]
        _check(out[mo_s][77:].strip() == 'Mo' and float(out[mo_s][70:76]) == 0.0 and meta[mo_s] == (None, 0),
               f'MI9 {ch}{num} MO type/charge')
        _check(out[ox_s][77:].strip() == 'OA' and float(out[ox_s][70:76]) == 0.0 and meta[ox_s] == (0, 0),
               f'MI9 {ch}{num} oxo O type/charge')
        _check(meta[site['N31'][1]] == (-1, 0) and meta[site['N37'][1]] == (-1, 0)
               and meta[site['N14'][1]] == (0, 0) and meta[site['N24'][1]] == (0, 0),
               f'MI9 {ch}{num} pyrrole N charges')
        carb_edges = set()
        for cc_name, o1, o2 in MI9_CARBOXYLATES:
            c_s, s1, s2 = site[cc_name][1], site[o1][1], site[o2][1]
            e1, e2 = tuple(sorted((c_s, s1))), tuple(sorted((c_s, s2)))
            carb_edges.update((e1, e2))
            q1, q2 = meta[s1][0], meta[s2][0]
            _check(sorted((q1, q2)) == [-1, 0], f'MI9 {ch}{num} carboxylate {o1}/{o2} charge')
            _check(bonds.get(e1) == (('single' if q1 == -1 else 'double'), False)
                   and bonds.get(e2) == (('single' if q2 == -1 else 'double'), False),
                   f'MI9 {ch}{num} carboxylate {o1}/{o2} resonance bond order mismatch')
        members = {s for _, s in site.values()}
        actual = {pair: v for pair, v in bonds.items()
                  if members.intersection(pair) and not set(pair).intersection(parents)}
        expected = {tuple(sorted((site[a][1], site[b][1]))): (order, False)
                    for (a, b), order in mi9_orders.items()}
        _check(set(actual) == set(expected) and len(actual) == 51, f'MI9 {ch}{num} heavy bond set mismatch')
        for pair, exp_val in expected.items():
            if pair not in carb_edges:
                _check(actual[pair] == exp_val, f'MI9 {ch}{num} non-carboxylate bond order mismatch at {pair}')

    for ch, num in AXIAL_CYS:
        sg_list = [sm[i] for i, l in src.items()
                   if l[17:20] == 'CYS' and l[21] == ch and int(l[22:26]) == num and l[12:16].strip() == 'SG']
        _check(len(sg_list) == 1 and meta[sg_list[0]] == (-1, 0) and counts[sg_list[0]] == 0,
               f'axial XCY thiolate state mismatch at {ch}:{num}')

    for link in rec['coordination']:
        i, j = link['source_serials']
        a, b = sm[i], sm[j]
        link['exported_serials'] = [a, b]
        _check(tuple(sorted((a, b))) not in bonds, f'spurious covalent coordination {link["a"]} - {link["b"]}')

    for ch, num in SYN_SITES:
        site = [sm[i] for i, l in src.items()
                if l[17:20] == 'SYN' and l[21] == ch and int(l[22:26]) == num]
        _check(len(site) == 8 and sum(meta[s][0] for s in site) == 0, f'SYN {ch}{num} state mismatch')
    sor_s = [sm[i] for i, l in src.items()
             if l[17:20] == 'SOR' and l[21] == SOR_SITE[0] and int(l[22:26]) == SOR_SITE[1]]
    _check(len(sor_s) == 12 and sum(meta[s][0] for s in sor_s) == 0, 'SOR B504 state mismatch')
