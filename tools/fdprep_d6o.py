"""Experimental 7D6O_MTE Vina receptor (MOS Mo + 4 FES [2Fe-2S] + 16 XCY + FAD/CO3/CA/141).

Explicit pinned opt-in Vina-only hypothesis under experimental-mo-metd-v1; never
modifies untouched source.pdb.  AutoDock Vina 1.2.7 has no native Mo parameter;
experimental-mo-metd-v1 maps bonded cofactor Element::Mo to Vina's generic
spherical Met_D type with +0.000 placeholder partial charges and unconditionally
rejects AD4.

Important physical limitation: in the crystal header, MOS MO coordinates the
docked molybdopterin ligand MTE dithiolene sulfurs (S1'/S2' at 2.36-2.38 A).
Vina's generic Met_D potential includes no Mo-S coordination attraction or
electrostatics and produces steric repulsion at coordination distances.
"""
from collections import Counter
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = '0061f9767c19ec4722340ae15b0f7abe9eb47eac01ce871e375a834dbdb9632c'
HEADER = '053969d0fa13be7fb5570acd8da35963539989e85720dec51356be697f29d9b4'
CCD = {
    'MOS': '1502e236283b3440281b4b5a1a7aa213cc12f9ef21108ac7c74946024f259978',
    'FES': 'c031b0fc7b64849a6857886101ee72f65ee487796cfcae607d9dac49cf0d06df',
    'FAD': '85fc5af9d315a3cdbfb0efe1c30dc1aa7d227ddc8fa9b3054de81f1ffe4d0851',
    'CO3': '4e3fc088657d04922e683aef8197a51b3cb2cd827a27370b05cee6142fbd0d60',
    '141': 'fda6aba519861b76844b70f0e03ae2d95ebad122fc09860caeb38784728c4807',
}
POLICY = 'pb2-7d6o-experimental-mo-vina-v1'
DOMAIN = 'experimental-mo-metd-v1'
MOS_SITES = (('A', 1404), ('B', 1404))
FES_SITES = (('A', 1401), ('A', 1402), ('B', 1401), ('B', 1402))
FES_CYS = tuple((ch, num) for ch in ('A', 'B') for num in (43, 48, 51, 73, 113, 116, 148, 150))
CA_SITES = (('A', 1407), ('B', 1407))
FAD_SITES = (('A', 1405), ('B', 1405))
CO3_SITES = (('A', 1406), ('B', 1406))
OXY_SITE = ('B', 1408)


def _check(condition, message):
    if not condition:
        raise ValueError('7D6O: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_500_001)
    _check(pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data.decode('ascii').splitlines()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _ccd_path(ccd_root, name):
    return Path(ccd_root) / 'ccd' / f'{name}.cif'


def _ccd_graph_and_template(ccd_path, digest, *, deprot=(), build_template=True):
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
    for b in cc.rt.bonds:
        a1, a2 = b.id1.atom, b.id2.atom
        if a1 in heavy and a2 in heavy:
            order_name, _ = bmap[b.type]
            heavy_orders[tuple(sorted((a1, a2)))] = 'aromatic' if b.aromatic else order_name
    if not build_template:
        return None, heavy_orders
    rw = Chem.RWMol()
    idx_of = {}
    for aid, a in heavy.items():
        at = Chem.Atom(a.el.atomic_number)
        q = -1 if aid in deprot else (int(round(a.charge)) if not math.isnan(a.charge) else 0)
        at.SetFormalCharge(q)
        at.SetProp('name', aid)
        idx_of[aid] = rw.AddAtom(at)
    for b in cc.rt.bonds:
        a1, a2 = b.id1.atom, b.id2.atom
        if a1 in idx_of and a2 in idx_of:
            _, rd_order = bmap[b.type]
            rw.AddBond(idx_of[a1], idx_of[a2], rd_order)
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
    tpl = ResidueTemplate(smiles, {}, [mol_h.GetAtomWithIdx(i).GetProp('name') for i in order])
    return tpl, heavy_orders


def _verify_header(hdr, atoms):
    _check(any(l.startswith('HEADER') and l[62:66].strip() == '7D6O' for l in hdr),
           'missing header evidence for 7D6O')
    names = {l[12:27]: s for s, l in atoms.items()}
    coord_links, ext_links = [], []
    for l in hdr:
        if not l.startswith('LINK  '):
            continue
        k1, k2 = l[12:27], l[42:57].ljust(15)
        s1, s2 = l[59:65].strip(), l[66:72].strip()
        _check(s1 == s2, f'unexpected symmetry LINK in 7D6O: {l.strip()}')
        if k1 not in names or k2 not in names:
            ext_links.append(dict(a=k1.strip(), b=k2.strip(), header_distance_A=float(l[73:78])))
            continue
        i, j = names[k1], names[k2]
        d = math.dist(pi.xyz(atoms[i]), pi.xyz(atoms[j]))
        _check(abs(d - float(l[73:78])) < 0.015, f'LINK distance mismatch {k1.strip()} - {k2.strip()}')
        coord_links.append(dict(source_serials=[i, j], a=k1.strip(), b=k2.strip(), distance_A=d))
    cys_fes = [x for x in coord_links if 'CYS' in x['a'] and 'FES' in x['b']]
    ca_links = [x for x in coord_links if 'CA ' in x['b']]
    mte_mos = [x for x in ext_links if 'MTE' in x['a'] and 'MOS' in x['b']]
    _check(len(cys_fes) == 16 and len(ca_links) == 12 and len(coord_links) == 28,
           f'unexpected 7D6O receptor coordination LINK counts: {len(cys_fes)}/{len(ca_links)}/{len(coord_links)}')
    _check(len(mte_mos) == 4 and len(ext_links) == 4,
           f'unexpected 7D6O external MTE-MOS LINK count: {len(mte_mos)}/{len(ext_links)}')
    return coord_links, ext_links


def prepare(raw_data, selected_data, header, ccd_root):
    """Verify pinned 7D6O source/header/CCDs and build Meeko view omitting MOS and FES."""
    _check(pi.sha256(raw_data) == SOURCE, 'unverified source')
    _check(raw_data == selected_data, 'unexpected biological selection delta on 7D6O')
    hdr = _pinned(header, HEADER)
    from meeko.polymer import ResidueTemplate

    _, mos_orders = _ccd_graph_and_template(_ccd_path(ccd_root, 'MOS'), CCD['MOS'], build_template=False)
    _, fes_orders = _ccd_graph_and_template(_ccd_path(ccd_root, 'FES'), CCD['FES'], build_template=False)
    fad_tpl, fad_orders = _ccd_graph_and_template(_ccd_path(ccd_root, 'FAD'), CCD['FAD'], deprot=('O2A', 'O2P'))
    co3_tpl, co3_orders = _ccd_graph_and_template(_ccd_path(ccd_root, 'CO3'), CCD['CO3'])
    oxy_tpl, oxy_orders = _ccd_graph_and_template(_ccd_path(ccd_root, '141'), CCD['141'])
    _check(len(mos_orders) == 3 and len(fes_orders) == 4 and len(co3_orders) == 3 and len(oxy_orders) == 12,
           'unexpected CCD bond counts')

    lines = selected_data.decode('ascii').splitlines(True)
    atoms = _atoms(selected_data.decode('ascii'))
    _check(len(atoms) == 20131, f'unexpected atom count: {len(atoms)}')
    coord_links, ext_links = _verify_header(hdr, atoms)

    edges = {(int(l[6:11]), int(l[k:k + 5])) for l in lines if l.startswith('CONECT')
             for k in range(11, len(l), 5) if l[k:k + 5].strip()}

    # Verify both MOS sites and all 4 FES clusters against CCD and raw CONECTs
    mos_atoms, mos_pairs = {}, []
    for ch, num in MOS_SITES:
        site = {l[12:16].strip(): s for s, l in atoms.items()
                if l[17:20] == 'MOS' and l[21] == ch and int(l[22:26]) == num}
        _check(set(site) == {'MO', 'S', 'O1', 'O2'}, f'MOS {ch}{num} atom set mismatch')
        _check(atoms[site['MO']][76:78].strip().title() == 'Mo', f'MOS {ch}{num} MO element')
        sids = set(site.values())
        expected = {tuple(sorted((site[a], site[b]))) for a, b in mos_orders}
        actual = {tuple(sorted((u, v))) for u, v in edges if u in sids and v in sids}
        _check(actual == expected, f'MOS {ch}{num} internal CONECT mismatch')
        _check(not any((u in sids) != (v in sids) for u, v in edges), f'MOS {ch}{num} external CONECT')
        for s in sorted(sids):
            mos_atoms[s] = atoms[s]
        for (a, b), order in sorted(mos_orders.items()):
            mos_pairs.append((site[a], site[b], order))

    fes_atoms, fes_pairs = {}, []
    for ch, num in FES_SITES:
        site = {l[12:16].strip(): s for s, l in atoms.items()
                if l[17:20] == 'FES' and l[21] == ch and int(l[22:26]) == num}
        _check(set(site) == {'FE1', 'FE2', 'S1', 'S2'}, f'FES {ch}{num} atom set mismatch')
        sids = set(site.values())
        expected = {tuple(sorted((site[a], site[b]))) for a, b in fes_orders}
        actual = {tuple(sorted((u, v))) for u, v in edges if u in sids and v in sids}
        _check(actual == expected, f'FES {ch}{num} internal CONECT mismatch')
        _check(not any((u in sids) != (v in sids) for u, v in edges), f'FES {ch}{num} external CONECT')
        for s in sorted(sids):
            fes_atoms[s] = atoms[s]
        for (a, b), order in sorted(fes_orders.items()):
            fes_pairs.append((site[a], site[b], order))

    skip = set(mos_atoms) | set(fes_atoms)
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

    templates = {
        'XCY': ResidueTemplate(
            'C(=O)C([H])(N[H])C([H])([H])[S-]',
            {0: 'C-term', 4: 'N-term'},
            'C O CA HA N H CB HB2 HB3 SG'.split(),
        ),
        'FAD': fad_tpl,
        'CO3': co3_tpl,
        '141': oxy_tpl,
    }
    variants = {f'{ch}:{num}': 'XCY' for ch, num in FES_CYS}
    orders = {'MOS': mos_orders, 'FES': fes_orders, 'FAD': fad_orders, 'CO3': co3_orders, '141': oxy_orders}
    record = dict(
        policy=POLICY,
        source_sha256=SOURCE,
        modeled_sha256=SOURCE,
        header_sha256=HEADER,
        ccd=CCD,
        charge_domain=DOMAIN,
        mos_sites=[f'{ch}:{num}' for ch, num in MOS_SITES],
        fes_sites=[f'{ch}:{num}' for ch, num in FES_SITES],
        fes_cys_thiolates=[f'{ch}:{num}' for ch, num in FES_CYS],
        coordination=coord_links,
        external_ligand_coordination=ext_links,
        MOS='MO formal unknown (None), S -1, O1/O2 0 (MO=O1, MO=O2 double; MO-S single); all MOS PDBQT partial charges are +0.000 placeholders',
        FES='FE1/FE2 formal unknown (None), S1/S2 -2; all FES PDBQT partial charges are +0.000 placeholders',
        limitations=(
            'Opt-in Vina-only spherical Met_D approximation for Element::Mo (experimental-mo-metd-v1; '
            'not in upstream Vina 1.2.7; AD4 unconditionally rejected). No Mo-S coordination attraction '
            'or electrostatics model; crystal header MTE S1\'/S2\'-MOS MO links (2.36-2.38 A) experience '
            'steric repulsion under Vina Met_D. FES Fe and MOS Mo oxidation states are unassigned.'
        ),
    )
    return selected_data, ''.join(view_lines).encode('ascii'), templates, variants, mos_atoms, mos_pairs, fes_atoms, fes_pairs, orders, record


def restore(text, bonds, metadata, mos_atoms, mos_pairs, fes_atoms, fes_pairs):
    """Re-attach native MOS and FES cofactor graphs directly with +0.000 placeholders."""
    ids = {}
    lines = ['REMARK FerrumDock charge-domain ' + DOMAIN, text.rstrip('\n')]
    for src_s in sorted(mos_atoms):
        l = mos_atoms[src_s]
        s = len(metadata) + 1
        ids[src_s] = s
        el = l[76:78].strip().title()
        _check(s not in metadata and el in ('Mo', 'S', 'O'), f'MOS restore mapping at {src_s}')
        if el == 'Mo':
            ad_type, q = 'Mo', None
        elif el == 'S':
            ad_type, q = 'S', -1
        else:
            ad_type, q = 'OA', 0
        metadata[s] = (q, 0)
        lines.append(f'HETATM{s:5}' + l[11:66] + f'    +0.000 {ad_type:<2}')
    for u, v, order in mos_pairs:
        bonds[tuple(sorted((ids[u], ids[v])))] = (order, False)

    for src_s in sorted(fes_atoms):
        l = fes_atoms[src_s]
        s = len(metadata) + 1
        ids[src_s] = s
        el = l[76:78].strip().title()
        _check(s not in metadata and el in ('Fe', 'S'), f'FES restore mapping at {src_s}')
        metadata[s] = (None if el == 'Fe' else -2, 0)
        lines.append(f'HETATM{s:5}' + l[11:66] + f'    +0.000 {el:<2}')
    for u, v, order in fes_pairs:
        bonds[tuple(sorted((ids[u], ids[v])))] = (order, False)
    return '\n'.join(lines) + '\n'


def validate(working, text, sm, bonds, meta, parents, orders, rec):
    """Independently verify heavy bijection, MOS/FES/XCY/FAD/CO3/CA/141 chemistry and coordination."""
    src = _atoms(working.decode('ascii'))
    out = _atoms(text)
    _check(len(sm) == 20131 and len(set(sm.values())) == 20131, 'heavy map cardinality')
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

    # Verify both MOS cofactors
    for ch, num in MOS_SITES:
        site = {src[i][12:16].strip(): (i, sm[i]) for i in src
                if src[i][17:20] == 'MOS' and src[i][21] == ch and int(src[i][22:26]) == num}
        _check(set(site) == {'MO', 'S', 'O1', 'O2'}, f'MOS {ch}{num} exported count')
        for an, (src_i, s) in site.items():
            _check(out[s][12:16].strip() == an and out[s][17:20] == 'MOS'
                   and out[s][21] == ch and out[s][30:54] == src[src_i][30:54],
                   f'MOS {ch}{num} identity mismatch at {an}')
            _check(counts[s] == 0 and float(out[s][70:76]) == 0.0, f'MOS {ch}{num} H/charge at {an}')
        _check(out[site['MO'][1]][77:].strip() == 'Mo' and meta[site['MO'][1]] == (None, 0),
               f'MOS {ch}{num} MO type/meta')
        _check(out[site['S'][1]][77:].strip() == 'S' and meta[site['S'][1]] == (-1, 0),
               f'MOS {ch}{num} S type/meta')
        for ox in ('O1', 'O2'):
            _check(out[site[ox][1]][77:].strip() == 'OA' and meta[site[ox][1]] == (0, 0),
                   f'MOS {ch}{num} {ox} type/meta')
        members = {s for _, s in site.values()}
        actual = {pair: v for pair, v in bonds.items()
                  if members.intersection(pair) and not set(pair).intersection(parents)}
        expected = {tuple(sorted((site[a][1], site[b][1]))): (order, False)
                    for (a, b), order in orders['MOS'].items()}
        _check(actual == expected, f'MOS {ch}{num} heavy bond mismatch')

    # Verify all 4 FES [2Fe-2S] clusters
    for ch, num in FES_SITES:
        site = {src[i][12:16].strip(): (i, sm[i]) for i in src
                if src[i][17:20] == 'FES' and src[i][21] == ch and int(src[i][22:26]) == num}
        _check(set(site) == {'FE1', 'FE2', 'S1', 'S2'}, f'FES {ch}{num} exported count')
        for an, (src_i, s) in site.items():
            _check(out[s][12:16].strip() == an and out[s][17:20] == 'FES'
                   and out[s][21] == ch and out[s][30:54] == src[src_i][30:54],
                   f'FES {ch}{num} identity mismatch at {an}')
            _check(counts[s] == 0 and float(out[s][70:76]) == 0.0, f'FES {ch}{num} H/charge at {an}')
            exp_t = 'Fe' if an.startswith('FE') else 'S'
            exp_q = None if an.startswith('FE') else -2
            _check(out[s][77:].strip() == exp_t and meta[s] == (exp_q, 0), f'FES {ch}{num} {an} type/meta')
        members = {s for _, s in site.values()}
        actual = {pair: v for pair, v in bonds.items()
                  if members.intersection(pair) and not set(pair).intersection(parents)}
        expected = {tuple(sorted((site[a][1], site[b][1]))): (order, False)
                    for (a, b), order in orders['FES'].items()}
        _check(actual == expected, f'FES {ch}{num} heavy bond mismatch')

    # Verify 16 FES-coordinating CYS thiolates (XCY: SG formal -1, 0 polar H)
    for ch, num in FES_CYS:
        sg_list = [sm[i] for i, l in src.items()
                   if l[17:20] == 'CYS' and l[21] == ch and int(l[22:26]) == num and l[12:16].strip() == 'SG']
        _check(len(sg_list) == 1 and meta[sg_list[0]] == (-1, 0) and counts[sg_list[0]] == 0,
               f'XCY thiolate state mismatch at {ch}:{num}')

    # Verify 2 CA2+, 2 FAD (-2), 2 CO3 (-2), 1 oxypurinol 141 (0)
    for ch, num in CA_SITES:
        ca_s = [sm[i] for i, l in src.items()
                if l[17:20].strip() == 'CA' and l[21] == ch and int(l[22:26]) == num]
        _check(len(ca_s) == 1 and out[ca_s[0]][77:].strip() == 'Ca' and meta[ca_s[0]] == (2, 0),
               f'CA {ch}{num} state mismatch')
    for ch, num in FAD_SITES:
        site = [sm[i] for i, l in src.items()
                if l[17:20] == 'FAD' and l[21] == ch and int(l[22:26]) == num]
        _check(len(site) == 53 and sum(meta[s][0] for s in site) == -2, f'FAD {ch}{num} state mismatch')
    for ch, num in CO3_SITES:
        site = [sm[i] for i, l in src.items()
                if l[17:20] == 'CO3' and l[21] == ch and int(l[22:26]) == num]
        _check(len(site) == 4 and sum(meta[s][0] for s in site) == -2, f'CO3 {ch}{num} state mismatch')
    oxy_s = [sm[i] for i, l in src.items()
             if l[17:20] == '141' and l[21] == OXY_SITE[0] and int(l[22:26]) == OXY_SITE[1]]
    _check(len(oxy_s) == 11 and sum(meta[s][0] for s in oxy_s) == 0, '141 oxypurinol state mismatch')

    # Verify all 28 receptor coordination LINKs are NOT covalent bonds
    for link in rec['coordination']:
        i, j = link['source_serials']
        a, b = sm[i], sm[j]
        link['exported_serials'] = [a, b]
        _check(tuple(sorted((a, b))) not in bonds, f'spurious covalent coordination {link["a"]} - {link["b"]}')
