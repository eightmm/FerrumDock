"""Experimental 7B2C Vina receptor (USN Ni + 7 MCR PTMs + VAL repair, no-Xe/no-incomplete-UWT hypothesis).

Explicit pinned Vina-only hypothesis; never modifies untouched source.pdb.
Excludes the 14 exogenous pressurized xenon probes (XE, REMARK 280; rejected by Vina 1.2.7
and AD4 4.2.6) and the single incomplete crystallization precipitant fragment UWT C 301
(11/13 heavy atoms, REMARK 610; complete UWT F 1103 13/13 is retained).
USN Ni carries formal +1 (matching source Ni1+) and placeholder +0.000 PDBQT partial charge
under cofactor-unassigned-v1 (unconditionally rejected by AD4), coexisting with isolated
K+ (17) and Na+ (5) under pb2-308-ion02.
"""
from collections import Counter
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = 'cdfa32529a28753caae2604e9a65a569106578ef5641091e97b8923a72a0e87e'
HEADER = '8f66db2e59fd6374595e3af9c0ee1624be025803c92844b13f5d5abce5c021bc'
CCD = {
    'USN': 'fda2dbf3a83c68167109abec5e78dccc6127bb10d3f4d2279f0ad57ade4ca7af',
    'UWT': '84ac8dff23f510e55ebe03efe81104255f971ba1349eb96ff48b4c82423b4f3e',
    'COM': '11ce0d85a39eec88416294e17809defe23d68a0750cb921f59f4b03bea2371bb',
    'TRS': 'bcc250e8d910d68c275b1ecccff523f3540e83c6203adea929abf56f3c60613e',
    'MHS': '08d6671b3624ae04b23eb4cec36b2f416d574362dfe32df9c583b69b50a4de27',
    'AGM': '69b1fadc8f697e9f5ccc5652b2284f0877a7cee647d266146aa5c3de16060ce9',
    'MGN': '3404f12bbed40774320b12cb3534f7e8f385eea25562128cf4b64a274fe7c4b1',
    'GL3': '6dbcf22e924612ac2a90e57d9c699ae31861151edac62104487fb448c32d2ed5',
    'SMC': 'c5df99171bbea978e28076a8c5be40b3b3c7068c43a80039eb1ea583772c3245',
    'HIC': 'd1467a12391e3d7df981302bc8a0fb74c188af4692328dd04bfe83b1345d98e4',
    'I2M': 'aa91bbb25a6861ff31d9f20385a1b917e22959efaca10942d4e5b0c6ec436584',
}
POLICY = 'pb2-7b2c-no-xenon-vina-v1'
DOMAIN = 'cofactor-unassigned-v1'
NI_SITES = {
    ('A', 1201): (20522, (20571, 20523, 20572, 20524)),
    ('F', 1101): (20681, (20730, 20682, 20731, 20683)),
}
COM_SITES = (('A', 1205), ('F', 1102))
USN_CARBOXYLATES = (
    ('CCA', 'ODA', 'OEA'),
    ('CCB', 'ODB', 'OEB'),
    ('C6C', 'O7C', 'O8C'),
    ('CAC', 'OBC', 'OCC'),
    ('CAD', 'OBD', 'OCD'),
)
USN_DEPROT = frozenset({'O7C', 'OBC', 'OBD', 'ODA', 'ODB'})
USN_POLAR_H = {'N8A': 2, 'N5B': 1}


def _check(condition, message):
    if not condition:
        raise ValueError('7B2C: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data.decode('ascii').splitlines()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _usn_from_ccd(ccd_path):
    import gemmi
    from meeko.polymer import ResidueTemplate
    from rdkit import Chem
    _pinned(ccd_path, CCD['USN'])
    doc = gemmi.cif.read(str(ccd_path))
    cc = gemmi.make_chemcomp_from_block(doc[0])
    bmap = {
        gemmi.BondType.Single: ('single', Chem.BondType.SINGLE),
        gemmi.BondType.Double: ('double', Chem.BondType.DOUBLE),
        gemmi.BondType.Triple: ('triple', Chem.BondType.TRIPLE),
        gemmi.BondType.Aromatic: ('aromatic', Chem.BondType.AROMATIC),
    }
    heavy = {a.id: a for a in cc.atoms if a.el.name != 'H'}
    _check(len(heavy) == 64 and 'NI' in heavy, 'USN CCD heavy count')
    heavy_orders = {}
    rw = Chem.RWMol()
    idx_of = {}
    for aid, a in heavy.items():
        if aid == 'NI':
            continue
        at = Chem.Atom(a.el.atomic_number)
        q = -1 if aid in USN_DEPROT else (int(round(a.charge)) if not math.isnan(a.charge) else 0)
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
    _check(len(heavy_orders) == 73, f'USN CCD heavy bond count: {len(heavy_orders)}')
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
        'COM': ResidueTemplate(
            '[S-]C([H])([H])C([H])([H])S(=O)(=O)[O-]',
            {},
            'S1 C1 H11 H12 C2 H21 H22 S2 O1S O2S O3S'.split(),
        ),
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
        'SMC': ResidueTemplate(
            'C(=O)C([H])(N[H])C([H])([H])SC([H])([H])[H]',
            {0: 'C-term', 4: 'N-term'},
            'C O CA HA N H CB HB2 HB3 SG CS HCS1 HCS2 HCS3'.split(),
        ),
        # HIC follows GL3 490 directly in 7B2C (A:491, D:491) -> GL3-NEXT-N-term
        'HIC': ResidueTemplate(
            'C(=O)C([H])(N[H])C([H])([H])c1nc([H])n(C([H])([H])[H])c1[H]',
            {0: 'C-term', 4: 'GL3-NEXT-N-term'},
            'C O CA HA N H CB HB2 HB3 CG ND1 CE1 HE1 NE2 CZ HZ1 HZ2 HZ3 CD2 HD2'.split(),
        ),
        'I2M': ResidueTemplate(
            'C(=O)C([H])(N[H])C(C([H])([H])[H])(C([H])([H])[H])C([H])([H])C([H])([H])[H]',
            {0: 'C-term', 4: 'N-term'},
            'C O CA HA N H CB CG2 HG21 HG22 HG23 CG3 HG31 HG32 HG33 CG1 HG11 HG12 CD1 HD11 HD12 HD13'.split(),
        ),
    }
    return templates, padders


def _verify_header(hdr, atoms):
    text = '\n'.join(hdr)
    for required in (
        'REMARK 610     UWT C  301',
        'XENON CHAMBER',
        'PENTAERYTHRITOL PROPOXYLATE',
    ):
        _check(required in text, f'missing header evidence: {required}')
    names = {l[12:27]: i for i, l in atoms.items()}
    ptm_links, coord_links, sym_links, ext_links = [], [], [], []
    for l in hdr:
        if not l.startswith('LINK  '):
            continue
        k1, k2 = l[12:27], l[42:57]
        _check('XE' not in k1[5:8] and 'XE' not in k2[5:8], 'unexpected XE LINK in header')
        _check('UWT C 301' not in k1 and 'UWT C 301' not in k2, 'unexpected UWT C301 LINK in header')
        s1, s2 = l[59:65].strip(), l[66:72].strip()
        if s1 != s2:
            sym_links.append(dict(a=k1.strip(), b=k2.strip(), sym=(s1, s2), header_distance_A=float(l[73:78])))
            continue
        if k1 in names and k2 in names:
            i, j = names[k1], names[k2]
            d = math.dist(pi.xyz(atoms[i]), pi.xyz(atoms[j]))
            _check(abs(d - float(l[73:78])) < 0.011, f'header LINK distance mismatch: {l}')
            entry = dict(source_serials=[i, j], distance_A=d, a=k1.strip(), b=k2.strip())
            if {atoms[i][17:20].strip(), atoms[j][17:20].strip()} & {'USN', 'K', 'NA', 'MG', 'CL'}:
                coord_links.append(entry)
            else:
                ptm_links.append(entry)
        else:
            ext_links.append(dict(a=k1.strip(), b=k2.strip(), header_distance_A=float(l[73:78])))
    _check(len(ptm_links) == 26 and len(coord_links) == 34 and len(sym_links) == 1 and len(ext_links) == 62,
           f'unexpected LINK counts: ptm={len(ptm_links)}, coord={len(coord_links)}, sym={len(sym_links)}, ext={len(ext_links)}')
    return ptm_links, coord_links, sym_links, ext_links


def prepare_pre_repair(raw_data, selected_data, header, root):
    """Verify source/header/CCDs and explicitly exclude 14 XE + incomplete UWT C301 before VAL repair."""
    _check(pi.sha256(raw_data) == SOURCE, 'unverified source')
    hdr = _pinned(header, HEADER)
    ccd_dir = Path(root) / 'ccd'
    for name, digest in CCD.items():
        _pinned(ccd_dir / f'{name}.cif', digest)
    usn_tpl, usn_orders = _usn_from_ccd(ccd_dir / 'USN.cif')

    lines = selected_data.decode('ascii').splitlines(True)
    atoms = _atoms(selected_data.decode('ascii'))
    # Biological filter removes only 6 GOL (36 atoms): 20773 - 36 = 20737
    _check(len(atoms) == 20737 and not any(l[17:20] == 'GOL' for l in atoms.values()),
           f'unexpected biological selected count: {len(atoms)}')
    ptm_links, coord_links, sym_links, ext_links = _verify_header(hdr, atoms)
    edges = {(int(l[6:11]), int(l[k:k + 5])) for l in lines if l.startswith('CONECT')
             for k in range(11, len(l), 5) if l[k:k + 5].strip()}

    metals = [pi.xyz(l) for l in atoms.values() if l[76:78].strip().title() in ('Ni', 'Mg', 'Na', 'K')]
    xe_ids = {s for s, l in atoms.items() if l[17:20].strip() == 'XE' and l[76:78].strip().title() == 'Xe'}
    _check(len(xe_ids) == 14, f'unexpected XE count: {len(xe_ids)}')
    _check(not any(u in xe_ids or v in xe_ids for u, v in edges), 'XE has CONECT')
    excluded_xe = []
    for s in sorted(xe_ids):
        min_m = min(math.dist(pi.xyz(atoms[s]), m) for m in metals)
        _check(min_m > 5.0, f'XE serial {s} unexpectedly close to metal: {min_m:.2f}')
        excluded_xe.append(dict(name='XE', residue=atoms[s][21:27], serials=[s], min_metal_A=min_m,
                                reason=POLICY, source_records=[atoms[s]]))

    uwt_c301 = {s for s, l in atoms.items() if l[17:20] == 'UWT' and l[21] == 'C' and int(l[22:26]) == 301}
    uwt_f1103 = {s for s, l in atoms.items() if l[17:20] == 'UWT' and l[21] == 'F' and int(l[22:26]) == 1103}
    _check(len(uwt_c301) == 11 and len(uwt_f1103) == 13, 'unexpected UWT site counts')
    _check(not any((u in uwt_c301) != (v in uwt_c301) for u, v in edges), 'UWT C301 has external CONECT')
    uwt_min_m = min(math.dist(pi.xyz(atoms[s]), m) for s in uwt_c301 for m in metals)
    _check(uwt_min_m > 8.0, f'UWT C301 unexpectedly close to metal: {uwt_min_m:.2f}')
    excluded_uwt = dict(name='UWT', residue='C 301 ', serials=sorted(uwt_c301), observed_heavy=11, ccd_heavy=13,
                        missing_atoms=['C2', 'O'], min_metal_A=uwt_min_m, reason=POLICY,
                        source_records=[atoms[s] for s in sorted(uwt_c301)])

    # Verify both USN cofactors
    ni_atoms = {}
    ni_pairs = []
    for (ch, num), (ni_ser, n_sers) in NI_SITES.items():
        site = {l[12:16].strip(): s for s, l in atoms.items()
                if l[17:20] == 'USN' and l[21] == ch and int(l[22:26]) == num}
        _check(len(site) == 64 and site['NI'] == ni_ser, f'USN {ch}{num} atom mismatch')
        _check(atoms[ni_ser][76:80] == 'Ni1+', f'USN {ch}{num} NI charge/element mismatch')
        _check(tuple(site[n] for n in ('NA', 'NB', 'NC', 'ND')) == n_sers, f'USN {ch}{num} corphin N serials')
        sids = set(site.values())
        expected_internal = {tuple(sorted((site[a], site[b]))) for a, b in usn_orders}
        actual_internal = {tuple(sorted((u, v))) for u, v in edges if u in sids and v in sids}
        _check(actual_internal == expected_internal, f'USN {ch}{num} internal CONECT mismatch')
        _check(not any((u in sids) != (v in sids) for u, v in edges), f'USN {ch}{num} external CONECT')
        ni_atoms[ni_ser] = atoms[ni_ser]
        for ns in n_sers:
            d = math.dist(pi.xyz(atoms[ni_ser]), pi.xyz(atoms[ns]))
            _check(1.90 < d < 2.25, f'USN {ch}{num} Ni-N bond length: {d:.3f}')
            ni_pairs.append((ni_ser, ns))

    ion02_atoms = {}
    for s, l in sorted(atoms.items()):
        el = l[76:78].strip().title()
        if el in ('K', 'Na'):
            _check(l.startswith('HETATM') and l[78:80] == '1+'
                   and not any(u == s or v == s for u, v in edges), f'unexpected {el}+ ion at {s}')
            ion02_atoms[s] = l
    _check(Counter(l[76:78].strip().title() for l in ion02_atoms.values()) == {'K': 17, 'Na': 5},
           'unexpected K+/Na+ counts')

    drop = xe_ids | uwt_c301
    pre_lines = []
    for l in lines:
        if l.startswith(('ATOM  ', 'HETATM')) and int(l[6:11]) in drop:
            continue
        if l.startswith('CONECT'):
            u = int(l[6:11])
            if u in drop:
                continue
            nbs = [int(l[k:k + 5]) for k in range(11, len(l), 5)
                   if l[k:k + 5].strip() and int(l[k:k + 5]) not in drop]
            if nbs:
                pre_lines.append(f'CONECT{u:5d}' + ''.join(f'{v:5d}' for v in nbs) + '\n')
            continue
        pre_lines.append(l)
    pre_repair = ''.join(pre_lines).encode('ascii')
    _check(len(_atoms(pre_repair.decode('ascii'))) == 20712, 'pre-repair heavy count (20737 - 14 XE - 11 UWT)')
    record = dict(
        policy=POLICY,
        source_sha256=SOURCE,
        selected_sha256=pi.sha256(selected_data),
        header_sha256=HEADER,
        ccd=CCD,
        pre_repair_sha256=pi.sha256(pre_repair),
        charge_domain=DOMAIN,
        excluded_xenon=excluded_xe,
        excluded_uwt_c301=excluded_uwt,
        ni_sites=sorted(ni_atoms),
        ptm_peptide_links=ptm_links,
        coordination=coord_links,
        symmetry_header_links=sym_links,
        external_header_links=ext_links,
        USN='Ni formal +1 (matching source Ni1+), NC -1, five carboxylates -1 each; Ni PDBQT partial charge is +0.000 placeholder',
        COM='thiolate S1 -1 coordinating Ni + sulfonate -1',
        ions='17 isolated K+ and 5 isolated Na+ coexisting under pb2-308-ion02',
        limitations='Vina only (cofactor-unassigned-v1, Element::Ni as Vina Met_D); excludes 14 exogenous Xe probes and incomplete UWT C301',
    )
    return pre_repair, usn_tpl, usn_orders, ni_atoms, ni_pairs, ion02_atoms, record


def prepare_view(working, usn_tpl, ni_atoms, ion02_atoms, record):
    """Build Meeko parser view from repaired PDB (omitting USN Ni and isolated K+/Na+)."""
    atoms = _atoms(working.decode('ascii'))
    _check(len(atoms) == 20714, f'unexpected repaired atom count: {len(atoms)}')
    record['modeled_sha256'] = pi.sha256(working)
    templates, padders = _ptm_templates_and_padders()
    templates['USN'] = usn_tpl
    skip = set(ni_atoms) | set(ion02_atoms)
    lines = working.decode('ascii').splitlines(True)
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
    # Only the parser view aligns symmetric carboxylate O order with template SMILES order
    # so exported PDBQT atom names and formal charges match USN.cif identically.
    for ch, num in NI_SITES:
        for _, o1, o2 in USN_CARBOXYLATES:
            if usn_tpl.atom_names.index(o1) > usn_tpl.atom_names.index(o2):
                ia = next(k for k, line in enumerate(view_lines) if line.startswith('HETATM')
                          and line[17:20] == 'USN' and line[21] == ch and int(line[22:26]) == num
                          and line[12:16].strip() == o1)
                ib = next(k for k, line in enumerate(view_lines) if line.startswith('HETATM')
                          and line[17:20] == 'USN' and line[21] == ch and int(line[22:26]) == num
                          and line[12:16].strip() == o2)
                if ia < ib:
                    view_lines[ia], view_lines[ib] = view_lines[ib], view_lines[ia]
    return ''.join(view_lines).encode('ascii'), templates, padders


def restore(text, bonds, metadata, ni_atoms, ni_pairs, ion02_atoms, working_atoms):
    """Re-attach USN Ni (+0.000 placeholder, 4 Ni-N single bonds each) and isolated K+/Na+ ions."""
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
        n_exp = coord_to_serial.get(pi.xyz(working_atoms[n_ser]))
        _check(n_exp is not None, f'missing exported corphin N for source serial {n_ser}')
        bonds[tuple(sorted((ni_exported[ni_ser], n_exp)))] = ('single', False)
    ion_exported = []
    for ion_ser in sorted(ion02_atoms):
        l = ion02_atoms[ion_ser]
        el = l[76:78].strip().title()
        s = len(metadata) + 1
        _check(s not in metadata and el in ('K', 'Na'), 'ion02 restore mapping')
        metadata[s] = (1, 0)
        lines.append(f'HETATM{s:5}' + l[11:66] + f'    +1.000 {el:<2}')
        ion_exported.append(dict(source_serial=ion_ser, serial=s, element=el, charge=1))
    return '\n'.join(lines) + '\n', ion_exported


def validate(working, text, sm, bonds, meta, parents, usn_orders, rec):
    """Independently verify heavy bijection, USN Ni/graph/resonances, COM, 7 PTMs, ions, UWT F1103 and charges."""
    src = _atoms(working.decode('ascii'))
    out = _atoms(text)
    _check(len(sm) == 20714 and len(set(sm.values())) == 20714, 'heavy map cardinality')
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

    # Check both USN cofactors (identity, charges, polar H, exact non-carboxylate bond orders + carboxylate resonance)
    for (ch, num), (ni_ser, n_sers) in NI_SITES.items():
        site = {src[i][12:16].strip(): (i, sm[i]) for i in src
                if src[i][17:20] == 'USN' and src[i][21] == ch and int(src[i][22:26]) == num}
        _check(len(site) == 64, f'USN {ch}{num} exported heavy count')
        for an, (src_i, s) in site.items():
            _check(out[s][12:16].strip() == an and out[s][17:20] == 'USN'
                   and out[s][21] == ch and out[s][30:54] == src[src_i][30:54],
                   f'USN {ch}{num} identity mismatch at {an}')
            _check(counts[s] == USN_POLAR_H.get(an, 0), f'USN {ch}{num} polar H count at {an}')
        ni_s = site['NI'][1]
        _check(out[ni_s][77:].strip() == 'Ni' and float(out[ni_s][70:76]) == 0.0
               and meta[ni_s] == (1, 0), f'USN {ch}{num} NI type/charge')
        _check(meta[site['NC'][1]] == (-1, 0), f'USN {ch}{num} NC charge')
        carb_edges = set()
        for cc_name, o1, o2 in USN_CARBOXYLATES:
            c_s, s1, s2 = site[cc_name][1], site[o1][1], site[o2][1]
            e1, e2 = tuple(sorted((c_s, s1))), tuple(sorted((c_s, s2)))
            carb_edges.update((e1, e2))
            q1, q2 = meta[s1][0], meta[s2][0]
            _check(sorted((q1, q2)) == [-1, 0], f'USN {ch}{num} carboxylate {o1}/{o2} charge')
            _check(bonds.get(e1) == (('single' if q1 == -1 else 'double'), False)
                   and bonds.get(e2) == (('single' if q2 == -1 else 'double'), False),
                   f'USN {ch}{num} carboxylate {o1}/{o2} resonance bond order mismatch')
        members = {s for _, s in site.values()}
        actual = {pair: v for pair, v in bonds.items()
                  if members.intersection(pair) and not set(pair).intersection(parents)}
        expected = {tuple(sorted((site[a][1], site[b][1]))): (order, False)
                    for (a, b), order in usn_orders.items()}
        _check(set(actual) == set(expected) and len(actual) == 73, f'USN {ch}{num} heavy bond set mismatch')
        for pair, exp_val in expected.items():
            if pair not in carb_edges:
                _check(actual[pair] == exp_val, f'USN {ch}{num} non-carboxylate bond order mismatch at {pair}')

    # Check both COM thiolate-sulfonate cofactors
    for ch, num in COM_SITES:
        site = {src[i][12:16].strip(): sm[i] for i in src
                if src[i][17:20] == 'COM' and src[i][21] == ch and int(src[i][22:26]) == num}
        _check(len(site) == 7 and meta[site['S1']] == (-1, 0)
               and sum(meta[s][0] for s in site.values()) == -2
               and all(counts[s] == 0 for s in site.values()), f'COM {ch}{num} state')

    # Verify all 26 PTM flanking peptide bonds
    for link in rec['ptm_peptide_links']:
        i, j = link['source_serials']
        a, b = sm[i], sm[j]
        link['exported_serials'] = [a, b]
        _check(bonds.get(tuple(sorted((a, b)))) == ('single', False),
               f'missing PTM peptide bond {link["a"]} - {link["b"]}')

    # Verify all 35 coordination LINKs are NOT covalent bonds
    for link in rec['coordination']:
        i, j = link['source_serials']
        a, b = sm[i], sm[j]
        link['exported_serials'] = [a, b]
        _check(tuple(sorted((a, b))) not in bonds, f'spurious covalent coordination {link["a"]} - {link["b"]}')

    # Verify ions, TRS, and retained complete UWT F 1103
    k_s = [sm[i] for i, l in src.items() if l[76:78].strip() == 'K']
    na_s = [sm[i] for i, l in src.items() if l[76:78].strip() == 'Na']
    cl_s = [sm[i] for i, l in src.items() if l[76:78].strip() == 'Cl']
    mg_s = [sm[i] for i, l in src.items() if l[76:78].strip() == 'Mg']
    _check(len(k_s) == 17 and all(out[s][77:].strip() == 'K' and meta[s] == (1, 0) for s in k_s), 'K+ state')
    _check(len(na_s) == 5 and all(out[s][77:].strip() == 'Na' and meta[s] == (1, 0) for s in na_s), 'Na+ state')
    _check(len(cl_s) == 5 and all(meta[s] == (-1, 0) for s in cl_s), 'Cl- state')
    _check(len(mg_s) == 1 and meta[mg_s[0]] == (2, 0), 'Mg2+ state')
    uwt_f = [sm[i] for i, l in src.items() if l[17:20] == 'UWT' and l[21] == 'F' and int(l[22:26]) == 1103]
    _check(len(uwt_f) == 13, 'retained UWT F1103 heavy count')
