"""Experimental 7SUC Vina receptor (F43 Ni cofactor + 6 internal MCR PTMs + TP7).

Explicit pinned Vina-only hypothesis; never modifies untouched source.pdb.
F43 Ni carries formal +1 (matching source Ni1+) and placeholder +0.000 PDBQT partial
charge under cofactor-unassigned-v1 (unconditionally rejected by AD4).
Requires Element::Ni Vina-only bonded-cofactor support in the native binary.
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = '2ce5e04ace733b0db165d3425613aac60de77e1a3d9bc2ddeaf6844b71ecafe9'
HEADER = 'bc8bac5826e9654d0c6706efc3d0402e785e176456f65021d388a701780de370'
CCD = {
    'F43': '359557e92c1cb1b7d00427d17ded753b41e8d07fb0739b9e374ca93d470de99f',
    'MHS': '08d6671b3624ae04b23eb4cec36b2f416d574362dfe32df9c583b69b50a4de27',
    'AGM': '69b1fadc8f697e9f5ccc5652b2284f0877a7cee647d266146aa5c3de16060ce9',
    'MGN': '3404f12bbed40774320b12cb3534f7e8f385eea25562128cf4b64a274fe7c4b1',
    'GL3': '6dbcf22e924612ac2a90e57d9c699ae31861151edac62104487fb448c32d2ed5',
    'DYA': '91f851f6adce92a4169734603d3a16410f9978a681ea54abb128cb24a387e92f',
    'SMC': 'c5df99171bbea978e28076a8c5be40b3b3c7068c43a80039eb1ea583772c3245',
    'TP7': 'cc30711357f114b5c12d9ab081fb525836490303b7a3bf05c68183930c119516',
}
POLICY = 'pb2-7suc-vina-v1'
DOMAIN = 'cofactor-unassigned-v1'
NI_SITES = {
    ('A', 602): (37648, (37649, 37665, 37681, 37696)),
    ('a', 603): (37756, (37757, 37773, 37789, 37804)),
}
GL3_SPURIOUS_HS = (6761, 25583)  # Erroneous upstream HS on internal thioamide C=S at GL3 A445 / a445
F43_CARBOXYLATES = (
    ('CCA', 'ODA', 'OEA'),
    ('CCB', 'ODB', 'OEB'),
    ('C6C', 'O7C', 'O8C'),
    ('CAC', 'OBC', 'OCC'),
    ('CAD', 'OBD', 'OCD'),
)
F43_POLAR_H = {'N8A': 2, 'N5B': 1}
PTM_SITES = {
    'MHS': (('A', 257), ('a', 257)),
    'AGM': (('A', 271), ('a', 271)),
    'MGN': (('A', 400), ('a', 400)),
    'GL3': (('A', 445), ('a', 445)),
    'DYA': (('A', 450), ('a', 450)),
    'SMC': (('A', 452), ('a', 452)),
}
ZERO_OCC_SITES = (('LYS', 'A', 22), ('LYS', 'a', 118))


def _check(condition, message):
    if not condition:
        raise ValueError('7SUC: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data.decode('ascii').splitlines()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _f43_from_ccd(ccd_path):
    import gemmi
    from meeko.polymer import ResidueTemplate
    from rdkit import Chem
    _pinned(ccd_path, CCD['F43'])
    doc = gemmi.cif.read(str(ccd_path))
    cc = gemmi.make_chemcomp_from_block(doc[0])
    bmap = {
        gemmi.BondType.Single: ('single', Chem.BondType.SINGLE),
        gemmi.BondType.Double: ('double', Chem.BondType.DOUBLE),
        gemmi.BondType.Triple: ('triple', Chem.BondType.TRIPLE),
        gemmi.BondType.Aromatic: ('aromatic', Chem.BondType.AROMATIC),
    }
    heavy = {a.id: a for a in cc.atoms if a.el.name != 'H'}
    _check(len(heavy) == 62 and 'NI' in heavy, 'F43 CCD heavy count')
    heavy_orders = {}
    rw = Chem.RWMol()
    idx_of = {}
    for aid, a in heavy.items():
        if aid == 'NI':
            continue
        at = Chem.Atom(a.el.atomic_number)
        q = int(round(a.charge)) if not math.isnan(a.charge) else 0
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
    _check(len(heavy_orders) == 71, f'F43 CCD heavy bond count: {len(heavy_orders)}')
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


def _ptm_templates_and_padders():
    from meeko.polymer import ResiduePadder, ResidueTemplate
    defaults = pi.ResidueChemTemplates.create_from_defaults()
    tyr_d = defaults.residue_templates['TYR'].to_json()
    if isinstance(tyr_d, str):
        tyr_d = json.loads(tyr_d)
    tyr_d['link_labels'] = {
        str(k): ('GL3-NEXT-N-term' if v == 'N-term' else v)
        for k, v in tyr_d['link_labels'].items()
    }
    padders = {
        'GL3-C-term': ResiduePadder(
            '[C:1](=[S:2])[C:3][N:4]>>[C:1](=[S:2])([N:11][C:12])[C:3][N:4]',
            '[N:11][C:12]C(=O)',
            auto_blunt=True,
        ),
        'GL3-N-term': ResiduePadder(
            '[C:1](=[S:2])[C:3][N:4]>>[C:1](=[S:2])[C:3][N:4][C:11](=[O:12])[C:13]',
            '[C:11](=[O:12])[C:13]N',
            auto_blunt=True,
        ),
        'GL3-NEXT-N-term': ResiduePadder(
            '[C:1](=[O:2])[C:3][N:4]>>[C:1](=[O:2])[C:3][N:4][C:11](=[S:12])[C:13]',
            '[C:11](=[S:12])[C:13]N',
            auto_blunt=True,
        ),
    }
    templates = {
        'XTY': ResidueTemplate.from_dict(tyr_d),
        'MHS': ResidueTemplate(
            'C(=O)C([H])(N[H])C([H])([H])c1c([H])nc([H])n1C([H])([H])[H]',
            {0: 'C-term', 4: 'N-term'},
            'C O CA HA N H CB HB2 HB3 CG CD2 HD2 NE2 CE1 HE1 ND1 CM HM1 HM2 HM3'.split(),
        ),
        'AGM': ResidueTemplate(
            'C(=O)C([H])(N[H])C([H])([H])C([H])([H])C([H])(C([H])([H])[H])N([H])C(=[N+]([H])[H])N([H])[H]',
            {0: 'C-term', 4: 'N-term'},
            'C O CA HA N H CB HB2 HB3 CG HG2 HG3 CD HD CE2 HE21 HE22 HE23 NE1 HE1 CZ NH2 HH21 HH22 NH1 HH11 HH12'.split(),
        ),
        'MGN': ResidueTemplate(
            'C(=O)C(C([H])([H])[H])(N[H])C([H])([H])C([H])([H])C(=O)N([H])[H]',
            {0: 'C-term', 7: 'N-term'},
            'C O CA CB2 HB21 HB22 HB23 N H CB1 HB11 HB12 CG HG1 HG2 CD OE1 NE2 HN21 HN22'.split(),
        ),
        'GL3': ResidueTemplate(
            'C(=S)C([H])([H])N[H]',
            {0: 'GL3-C-term', 5: 'GL3-N-term'},
            'C S CA HA1 HA2 N H'.split(),
        ),
        'DYA': ResidueTemplate(
            'C(=O)C(N[H])=C([H])C(=O)[O-]',
            {0: 'C-term', 3: 'N-term'},
            'C O CA N H CB HB CG OD2 OD1'.split(),
        ),
        'SMC': ResidueTemplate(
            'C(=O)C([H])(N[H])C([H])([H])SC([H])([H])[H]',
            {0: 'C-term', 4: 'N-term'},
            'C O CA HA N H CB HB2 HB3 SG CS HCS1 HCS2 HCS3'.split(),
        ),
    }
    return templates, padders


def _verify_header(hdr, atoms):
    names = {l[12:27]: i for i, l in atoms.items()}
    ptm_links, coord_links, external_links = [], [], []
    for l in hdr:
        if not l.startswith('LINK  '):
            continue
        k1, k2 = l[12:27], l[42:57]
        if k1 in names and k2 in names:
            i, j = names[k1], names[k2]
            d = math.dist(pi.xyz(atoms[i]), pi.xyz(atoms[j]))
            _check(abs(d - float(l[73:78])) < 0.011, f'header LINK distance mismatch: {l}')
            entry = dict(source_serials=[i, j], distance_A=d, a=k1.strip(), b=k2.strip())
            if {atoms[i][17:20].strip(), atoms[j][17:20].strip()} & {'F43', 'MG'}:
                coord_links.append(entry)
            else:
                ptm_links.append(entry)
        else:
            external_links.append(dict(a=k1.strip(), b=k2.strip(), header_distance_A=float(l[73:78])))
    _check(len(ptm_links) == 24 and len(coord_links) == 6 and len(external_links) == 11,
           f'unexpected LINK counts: ptm={len(ptm_links)}, coord={len(coord_links)}, ext={len(external_links)}')
    return ptm_links, coord_links, external_links


def prepare(raw_data, selected_data, header, root):
    """Verify 7SUC source, biological selection, header, CCDs and build Meeko parser view."""
    _check(pi.sha256(raw_data) == SOURCE, 'unverified source')
    hdr = _pinned(header, HEADER)
    ccd_dir = Path(root) / 'ccd'
    for name, digest in CCD.items():
        _pinned(ccd_dir / f'{name}.cif', digest)
    f43_tpl, f43_orders = _f43_from_ccd(ccd_dir / 'F43.cif')
    templates, padders = _ptm_templates_and_padders()
    templates['F43'] = f43_tpl

    lines = selected_data.decode('ascii').splitlines(True)
    atoms = _atoms(selected_data.decode('ascii'))
    heavy = {i: l for i, l in atoms.items() if l[76:78].strip() != 'H'}
    # Biological preset removes only EDO a605 (4 heavy + 6 H = 10 atoms)
    _check(len(heavy) == 19271 and not any(l[17:20] == 'EDO' for l in atoms.values()),
           f'unexpected biological selected heavy count: {len(heavy)}')

    ptm_links, coord_links, ext_links = _verify_header(hdr, atoms)
    edges = {(int(l[6:11]), int(l[k:k + 5])) for l in lines if l.startswith('CONECT')
             for k in range(11, len(l), 5) if l[k:k + 5].strip()}

    ni_atoms = {}
    ni_pairs = []
    for (ch, num), (ni_ser, n_sers) in NI_SITES.items():
        site = {l[12:16].strip(): s for s, l in heavy.items()
                if l[17:20] == 'F43' and l[21] == ch and int(l[22:26]) == num}
        _check(len(site) == 62 and site['NI'] == ni_ser, f'F43 {ch}{num} atom mismatch')
        _check(atoms[ni_ser][76:80] == 'Ni1+', f'F43 {ch}{num} NI charge/element mismatch')
        _check(tuple(site[n] for n in ('NA', 'NB', 'NC', 'ND')) == n_sers, f'F43 {ch}{num} corphin N serials')
        sids = set(site.values())
        expected_internal = {tuple(sorted((site[a], site[b]))) for a, b in f43_orders}
        actual_internal = {tuple(sorted((u, v))) for u, v in edges if u in sids and v in sids}
        _check(actual_internal == expected_internal, f'F43 {ch}{num} internal CONECT mismatch')
        _check(not any((u in sids) != (v in sids) for u, v in edges), f'F43 {ch}{num} external CONECT')
        ni_atoms[ni_ser] = atoms[ni_ser]
        for ns in n_sers:
            d = math.dist(pi.xyz(atoms[ni_ser]), pi.xyz(atoms[ns]))
            _check(1.90 < d < 2.25, f'F43 {ch}{num} Ni-N bond length: {d:.3f}')
            ni_pairs.append((ni_ser, ns))

    # Verify the two erroneous upstream GL3 HS atoms on thioamide C=S
    omitted_hs = []
    for hs_ser in GL3_SPURIOUS_HS:
        l = atoms[hs_ser]
        _check(l.startswith('ATOM  ') and l[17:20] == 'GL3' and l[12:16].strip() == 'HS'
               and l[76:78].strip() == 'H', f'unexpected GL3 HS serial {hs_ser}')
        omitted_hs.append(dict(serial=hs_ser, record=l,
                               reason='unphysical thiol HS on internal GL3 C=S thioamide (TYR446 N carries H)'))

    # Disclose zero-occupancy LYS A22 and LYS a118 sites
    zero_occ = [dict(serial=s, site=l[12:27].strip(), element=l[76:78].strip())
                for s, l in sorted(atoms.items()) if float(l[54:60]) == 0.0]
    _check(len(zero_occ) == 19, f'unexpected zero-occupancy atom count: {len(zero_occ)}')

    skip_view = set(ni_atoms) | set(GL3_SPURIOUS_HS)
    view_lines = []
    for l in lines:
        if l.startswith(('ATOM  ', 'HETATM')):
            if int(l[6:11]) in skip_view:
                continue
            view_lines.append(l)
        elif l.startswith('CONECT'):
            u = int(l[6:11])
            if u in skip_view:
                continue
            nbs = [int(l[k:k + 5]) for k in range(11, len(l), 5)
                   if l[k:k + 5].strip() and int(l[k:k + 5]) not in skip_view]
            if nbs:
                view_lines.append(f'CONECT{u:5d}' + ''.join(f'{v:5d}' for v in nbs) + '\n')
        else:
            view_lines.append(l)
    # Only the parser view aligns symmetric carboxylate O order with template SMILES order
    # so exported PDBQT atom names and formal charges match F43.cif identically.
    for ch, num in NI_SITES:
        for _, o1, o2 in F43_CARBOXYLATES:
            if (f43_tpl.atom_names.index(o1) > f43_tpl.atom_names.index(o2)):
                ia = next(k for k, line in enumerate(view_lines) if line.startswith('HETATM')
                          and line[17:20] == 'F43' and line[21] == ch and int(line[22:26]) == num
                          and line[12:16].strip() == o1)
                ib = next(k for k, line in enumerate(view_lines) if line.startswith('HETATM')
                          and line[17:20] == 'F43' and line[21] == ch and int(line[22:26]) == num
                          and line[12:16].strip() == o2)
                if ia < ib:
                    view_lines[ia], view_lines[ib] = view_lines[ib], view_lines[ia]
    view = ''.join(view_lines).encode('ascii')
    variants = {'A:446': 'XTY', 'a:446': 'XTY'}
    record = dict(
        policy=POLICY,
        source_sha256=SOURCE,
        selected_sha256=pi.sha256(selected_data),
        header_sha256=HEADER,
        ccd=CCD,
        charge_domain=DOMAIN,
        ni_sites=sorted(ni_atoms),
        omitted_spurious_gl3_hs=omitted_hs,
        ptm_peptide_links=ptm_links,
        coordination=coord_links,
        external_header_links=ext_links,
        zero_occupancy_disclosed=zero_occ,
        F43='Ni formal +1 (matching source Ni1+), NC -1, five carboxylates -1 each; Ni PDBQT partial charge is +0.000 placeholder',
        limitations='Vina only (cofactor-unassigned-v1, Element::Ni as Vina Met_D); no Ni redox/coordination energy or AD4 electrostatics',
    )
    return view, templates, padders, variants, ni_atoms, ni_pairs, f43_orders, record


def restore(text, bonds, metadata, ni_atoms, ni_pairs, selected_atoms):
    """Re-attach F43 Ni (+0.000 placeholder, 4 Ni-N single bonds each) under cofactor-unassigned-v1."""
    out = _atoms(text)
    coord_to_serial = {pi.xyz(l): s for s, l in out.items() if l[77:].strip() not in ('H', 'HD')}
    lines = ['REMARK FerrumDock charge-domain ' + DOMAIN, text.rstrip('\n')]
    ni_exported = {}
    for ni_ser in sorted(ni_atoms):
        l = ni_atoms[ni_ser]
        s = len(metadata) + 1
        _check(s not in metadata and l[76:78].strip().title() == 'Ni', 'Ni restore mapping')
        ni_exported[ni_ser] = s
        metadata[s] = (1, 0)
        lines.append(f'HETATM{s:5}' + l[11:66] + '    +0.000 Ni')
    for ni_ser, n_ser in ni_pairs:
        n_exp = coord_to_serial.get(pi.xyz(selected_atoms[n_ser]))
        _check(n_exp is not None, f'missing exported corphin N for source serial {n_ser}')
        bonds[tuple(sorted((ni_exported[ni_ser], n_exp)))] = ('single', False)
    return '\n'.join(lines) + '\n'


def validate(selected, text, sm, bonds, meta, parents, f43_orders, rec):
    """Independently verify heavy bijection, F43 Ni/graph/charges, 6 PTMs, TP7, MG, coordination and charges."""
    src = _atoms(selected.decode('ascii'))
    out = _atoms(text)
    _check(len(sm) == 19271 and len(set(sm.values())) == 19271, 'heavy map cardinality')
    _check(f'REMARK FerrumDock charge-domain {DOMAIN}' in text.splitlines(), 'missing charge-domain remark')
    _check(all(meta[h] == (0, 0) for h in parents), 'non-neutral polar H')

    counts = Counter(parents.values())
    rec['charge_differences'] = []
    for i, s in sm.items():
        a = src[i]
        q = a[78:80].strip()
        if q and int(q[::-1]) != meta[s][0]:
            _check(a[17:20] in ('ARG', 'HIS', 'AGM'), f'unexpected charge conflict at {a[12:27]}')
            rec['charge_differences'].append(
                dict(source=i, exported=s, site=a[12:27], annotation=q, model=meta[s][0])
            )

    # Check both F43 cofactors
    for (ch, num), (ni_ser, n_sers) in NI_SITES.items():
        site = {src[i][12:16].strip(): (i, sm[i]) for i in src
                if src[i][17:20] == 'F43' and src[i][21] == ch and int(src[i][22:26]) == num
                and src[i][76:78].strip() != 'H'}
        _check(len(site) == 62, f'F43 {ch}{num} exported heavy count')
        for an, (src_i, s) in site.items():
            _check(out[s][12:16].strip() == an and out[s][17:20] == 'F43'
                   and out[s][21] == ch and out[s][30:54] == src[src_i][30:54],
                   f'F43 {ch}{num} identity mismatch at {an}')
            _check(counts[s] == F43_POLAR_H.get(an, 0), f'F43 {ch}{num} polar H count at {an}')
        ni_s = site['NI'][1]
        _check(out[ni_s][77:].strip() == 'Ni' and float(out[ni_s][70:76]) == 0.0
               and meta[ni_s] == (1, 0), f'F43 {ch}{num} NI type/charge')
        _check(meta[site['NC'][1]] == (-1, 0), f'F43 {ch}{num} NC charge')
        carb_edges = set()
        for cc_name, o1, o2 in F43_CARBOXYLATES:
            c_s, s1, s2 = site[cc_name][1], site[o1][1], site[o2][1]
            e1, e2 = tuple(sorted((c_s, s1))), tuple(sorted((c_s, s2)))
            carb_edges.update((e1, e2))
            q1, q2 = meta[s1][0], meta[s2][0]
            _check(sorted((q1, q2)) == [-1, 0], f'F43 {ch}{num} carboxylate {o1}/{o2} charge')
            # Resonance consistency: C=O (double) on formal 0 oxygen, C-O- (single) on formal -1 oxygen
            _check(bonds.get(e1) == (('single' if q1 == -1 else 'double'), False)
                   and bonds.get(e2) == (('single' if q2 == -1 else 'double'), False),
                   f'F43 {ch}{num} carboxylate {o1}/{o2} resonance bond order mismatch')
        members = {s for _, s in site.values()}
        actual = {pair: v for pair, v in bonds.items()
                  if members.intersection(pair) and not set(pair).intersection(parents)}
        expected = {tuple(sorted((site[a][1], site[b][1]))): (order, False)
                    for (a, b), order in f43_orders.items()}
        _check(set(actual) == set(expected) and len(actual) == 71, f'F43 {ch}{num} heavy bond set mismatch')
        for pair, exp_val in expected.items():
            if pair not in carb_edges:
                _check(actual[pair] == exp_val, f'F43 {ch}{num} non-carboxylate bond order mismatch at {pair}')

    # Verify all 24 PTM flanking peptide bonds exist as single bonds
    for link in rec['ptm_peptide_links']:
        i, j = link['source_serials']
        a, b = sm[i], sm[j]
        link['exported_serials'] = [a, b]
        _check(bonds.get(tuple(sorted((a, b)))) == ('single', False),
               f'missing PTM peptide bond {link["a"]} - {link["b"]}')

    # Verify GL3 S has 0 polar H (thioamide C=S, not thiol)
    for ch, num in PTM_SITES['GL3']:
        s_ser = next(sm[i] for i, l in src.items()
                     if l[17:20] == 'GL3' and l[21] == ch and int(l[22:26]) == num and l[12:16].strip() == 'S')
        _check(counts[s_ser] == 0 and meta[s_ser] == (0, 0), f'GL3 {ch}{num} S state')

    # Verify coordination LINKs are NOT covalent bonds
    for link in rec['coordination']:
        i, j = link['source_serials']
        a, b = sm[i], sm[j]
        link['exported_serials'] = [a, b]
        _check(tuple(sorted((a, b))) not in bonds, f'spurious covalent coordination {link["a"]} - {link["b"]}')

    # Verify 7 MG2+ disconnected and 2 TP7 cofactors (21 heavy atoms each)
    mg = [sm[i] for i, l in src.items() if l[17:20].strip() == 'MG']
    _check(len(mg) == 7 and all(out[s][77:].strip() == 'Mg' and meta[s] == (2, 0) for s in mg), 'MG identity')
    for num in (603, 606):
        tp7 = [sm[i] for i, l in src.items() if l[17:20] == 'TP7' and l[21] == 'A' and int(l[22:26]) == num]
        _check(len(tp7) == 21, f'TP7 A{num} heavy count')
