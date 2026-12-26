"""Experimental 7RZL_NPO Vina receptor (15 MSE with true Element::Se + CSX B177 + local B65/B177 clash resolution).

Explicit pinned opt-in Vina-only hypothesis under vina-se-v1; never modifies
untouched source.pdb.  Preserves true Element::Se on all 15 MSE residues (no
aliasing to sulfur; Vina 1.2.7 maps Se to S_P, identical to sulfur VDW/repulsion
radius, while AD4 unconditionally rejects vina-se-v1).

Two explicit local minimal-perturbation hypotheses resolve the REMARK 500 1.3006 A
clash between LYS B65 NZ (occ=1.00) and partial-occupancy CSX B177 OD (occ=0.59,
no LINK or CONECT):
  - 'od-rot': keeps LYS B65 and all 3,621 other selected heavy atoms unchanged;
    rotates only CSX B177 OD by +145 deg around CB-SG (preserving exact SG-OD
    length and CB-SG-OD angle; external heavy clearance 3.468 A, site polar H
    clearance >= 1.921 A).
  - 'lys65-rot': keeps CSX B177 completely unchanged; rotates only LYS B65 distal
    CE and NZ by (delta_chi3=+50 deg, delta_chi4=-30 deg) (preserving exact bond
    lengths/angles; external heavy clearance 2.908 A, site polar H clearance
    >= 2.132 A).

Explicit data disclosure: all 8 heavy atoms of MSE B74 carry occupancy 0.00 in
the raw crystal structure; they are retained and explicitly reported in the
receipt.  ALA A0 - MSE A1 is linked by a header peptide LINK (1.33 A), so MSE A1
is internal (not N-terminal).
"""
from collections import Counter
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = 'd740387d52bd78902bbbf679a3482b6d493ce719c25d7e2c521a7657e90b0730'
HEADER = '2c1a590c5a172ec7ab0dc7e4ba3fa763ae4d7d9e4f10545156236458c190c81d'
CCD = {
    'MSE': '2f8373207105fd6e18aa25ec22cfb229987da61cc79a3980e64d7ee31fb4d31c',
    'CSX': '56ea908aa8a08747ea156c7608013ea398d3c084f916db0f308212c9cd220a44',
    'FMN': 'f9033e720b9347d244aeb910ded984d2cc6de144384c1d935fe81fa0c6b37f6a',
    'EPE': 'ecb64f62290cc8357b7b038ab448a602c3dc3dc99954561985bd3eaf39f34352',
    'FMT': 'e560b138d397db4cb201c07b0d7693f7767aaaff832b2e490063fad2330d38aa',
}
POLICY = 'pb2-7rzl-vina-se-v1'
DOMAIN = 'vina-se-v1'
BRANCHES = ('od-rot', 'lys65-rot')
OD_ROT_DEG = 145.0
LYS_CHI3_DELTA_DEG = 50.0
LYS_CHI4_DELTA_DEG = -30.0
MSE_SITES = (
    ('A', 1), ('A', 66), ('A', 73), ('A', 74), ('A', 103), ('A', 128), ('A', 152), ('A', 174),
    ('B', 66), ('B', 73), ('B', 74), ('B', 103), ('B', 128), ('B', 152), ('B', 174),
)
CSX_SITE = ('B', 177)
LYS_SITE = ('B', 65)
FMN_SITES = (('A', 304), ('B', 301))
EPE_SITE = ('B', 303)
FMT_SITE = ('A', 303)
ZERO_OCC_SITE = ('B', 74)
MIN_MOVED_HEAVY_CLEARANCE = 2.80
MIN_SITE_H_CLEARANCE = 1.85


def _check(condition, message):
    if not condition:
        raise ValueError('7RZL: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data.decode('ascii').splitlines()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _ccd_path(ccd_root, name):
    return Path(ccd_root) / 'ccd' / f'{name}.cif'


def _coords(x):
    return ''.join(f'{v:8.3f}' for v in x)


def _rotate(point, origin, axis, deg):
    import numpy as np
    ax = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(ax))
    _check(norm > 1e-9, 'degenerate rotation axis')
    u = ax / norm
    v = np.asarray(point, dtype=float) - np.asarray(origin, dtype=float)
    th = math.radians(deg)
    return np.asarray(origin, dtype=float) + (
        v * math.cos(th) + np.cross(u, v) * math.sin(th) + u * float(np.dot(u, v)) * (1.0 - math.cos(th))
    )


def _angle_deg(a, b, c):
    import numpy as np
    u = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    u /= float(np.linalg.norm(u))
    v /= float(np.linalg.norm(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v))))))


def _ccd_template(ccd_path, digest, *, deprot=(), extra_charges=None):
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
    rw = Chem.RWMol()
    idx_of = {}
    for aid, a in heavy.items():
        at = Chem.Atom(a.el.atomic_number)
        if extra_charges and aid in extra_charges:
            q = extra_charges[aid]
        elif aid in deprot:
            q = -1
        else:
            q = int(round(a.charge)) if not math.isnan(a.charge) else 0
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
    return ResidueTemplate(smiles, {}, [mol_h.GetAtomWithIdx(i).GetProp('name') for i in order])


def _verify_header(hdr, atoms):
    _check(any(l.startswith('HEADER') and l[62:66].strip() == '7RZL' for l in hdr),
           'missing header evidence for 7RZL')
    _check(any(l.startswith('REMARK 500') and 'LYS B    65' in l and 'CSX B   177' in l for l in hdr),
           'missing REMARK 500 close contact for LYS B65 / CSX B177')
    for l in hdr:
        if l.startswith(('LINK  ', 'SSBOND')):
            _check(not (('LYS B  65' in l or 'LYS B 65' in l) and ('CSX B 177' in l or 'CSX B177' in l)),
                   'unexpected LINK/SSBOND between LYS B65 and CSX B177')
    names = {l[12:27]: s for s, l in atoms.items()}
    seen_pairs = set()
    peptide_links = []
    for l in hdr:
        if not l.startswith('LINK  '):
            continue
        k1 = l[12:16] + ' ' + l[17:27]
        k2 = l[42:46] + ' ' + l[47:57].ljust(10)
        s1, s2 = l[59:65].strip(), l[66:72].strip()
        _check(s1 == s2 and k1 in names and k2 in names, f'unexpected LINK in 7RZL: {l.strip()}')
        i, j = names[k1], names[k2]
        d = math.dist(pi.xyz(atoms[i]), pi.xyz(atoms[j]))
        _check(1.25 < d < 1.45, f'peptide LINK distance out of range: {k1.strip()} - {k2.strip()} {d:.3f}')
        pair = tuple(sorted((i, j)))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            peptide_links.append(dict(source_serials=[i, j], a=k1.strip(), b=k2.strip(), distance_A=d))
    _check(any('ALA A   0' in x['a'] and 'MSE A   1' in x['b'] for x in peptide_links),
           'missing ALA A0 - MSE A1 internal peptide LINK')
    _check(any('GLU B 176' in x['a'] and 'CSX B 177' in x['b'] for x in peptide_links)
           and any('CSX B 177' in x['a'] and 'LEU B 178' in x['b'] for x in peptide_links),
           'missing CSX B177 flanking peptide LINKs')
    return peptide_links


def _remediate_clash(selected_lines, atoms, branch):
    import numpy as np

    csx = {l[12:16].strip(): (s, np.array(pi.xyz(l), dtype=float)) for s, l in atoms.items()
           if l[17:20] == 'CSX' and l[21] == CSX_SITE[0] and int(l[22:26]) == CSX_SITE[1]}
    lys = {l[12:16].strip(): (s, np.array(pi.xyz(l), dtype=float)) for s, l in atoms.items()
           if l[17:20] == 'LYS' and l[21] == LYS_SITE[0] and int(l[22:26]) == LYS_SITE[1]}
    raw_dist = float(np.linalg.norm(lys['NZ'][1] - csx['OD'][1]))
    _check(1.25 < raw_dist < 1.35, f'unexpected raw LYS B65 NZ - CSX B177 OD distance: {raw_dist:.4f}')

    replacements = {}
    moved_report = []
    if branch == 'od-rot':
        cb, sg, od = csx['CB'][1], csx['SG'][1], csx['OD'][1]
        new_od = np.round(_rotate(od, sg, sg - cb, OD_ROT_DEG), 3)
        len_before = float(np.linalg.norm(od - sg))
        len_after = float(np.linalg.norm(new_od - sg))
        ang_before = _angle_deg(cb, sg, od)
        ang_after = _angle_deg(cb, sg, new_od)
        _check(abs(len_after - len_before) < 2e-3 and abs(ang_after - ang_before) < 0.15,
               'CSX OD rotation geometry drift')
        od_ser = csx['OD'][0]
        replacements[od_ser] = new_od
        other_xyz = np.array([pi.xyz(l) for s, l in atoms.items()
                              if s not in (csx['CB'][0], csx['SG'][0], od_ser)])
        min_ext = float(np.min(np.linalg.norm(other_xyz - new_od, axis=1)))
        _check(min_ext >= MIN_MOVED_HEAVY_CLEARANCE, f'CSX OD clearance too small: {min_ext:.3f}')
        new_nz_od = float(np.linalg.norm(new_od - lys['NZ'][1]))
        moved_report.append(dict(
            serial=od_ser, atom='CSX B177 OD', occupancy=float(atoms[od_ser][54:60]),
            before=od.tolist(), after=new_od.tolist(),
            shift_A=float(np.linalg.norm(new_od - od)), min_external_heavy_A=min_ext,
            rotation_deg=OD_ROT_DEG,
        ))
    else:
        cg, cd, ce, nz = lys['CG'][1], lys['CD'][1], lys['CE'][1], lys['NZ'][1]
        ce1 = np.round(_rotate(ce, cd, cd - cg, LYS_CHI3_DELTA_DEG), 3)
        nz1 = _rotate(nz, cd, cd - cg, LYS_CHI3_DELTA_DEG)
        nz2 = np.round(_rotate(nz1, ce1, ce1 - cd, LYS_CHI4_DELTA_DEG), 3)
        _check(abs(float(np.linalg.norm(ce1 - cd)) - float(np.linalg.norm(ce - cd))) < 2e-3
               and abs(float(np.linalg.norm(nz2 - ce1)) - float(np.linalg.norm(nz - ce))) < 2e-3,
               'LYS B65 rotation bond-length drift')
        _check(abs(_angle_deg(cg, cd, ce1) - _angle_deg(cg, cd, ce)) < 0.15
               and abs(_angle_deg(cd, ce1, nz2) - _angle_deg(cd, ce, nz)) < 0.15,
               'LYS B65 rotation bond-angle drift')
        ce_ser, nz_ser = lys['CE'][0], lys['NZ'][0]
        replacements[ce_ser] = ce1
        replacements[nz_ser] = nz2
        ext_xyz = np.array([pi.xyz(l) for s, l in atoms.items()
                            if not (l[21] == LYS_SITE[0] and int(l[22:26]) == LYS_SITE[1])])
        for name, ser, old_p, new_p in (('CE', ce_ser, ce, ce1), ('NZ', nz_ser, nz, nz2)):
            min_ext = float(np.min(np.linalg.norm(ext_xyz - new_p, axis=1)))
            _check(min_ext >= MIN_MOVED_HEAVY_CLEARANCE, f'LYS B65 {name} clearance too small: {min_ext:.3f}')
            moved_report.append(dict(
                serial=ser, atom=f'LYS B65 {name}', occupancy=float(atoms[ser][54:60]),
                before=old_p.tolist(), after=new_p.tolist(),
                shift_A=float(np.linalg.norm(new_p - old_p)), min_external_heavy_A=min_ext,
            ))
        new_nz_od = float(np.linalg.norm(nz2 - csx['OD'][1]))

    out_lines = []
    for l in selected_lines:
        if l.startswith(('ATOM  ', 'HETATM')) and int(l[6:11]) in replacements:
            p = replacements[int(l[6:11])]
            l = l[:30] + _coords(p) + l[54:]
        out_lines.append(l)
    return ''.join(out_lines).encode('ascii'), dict(
        branch=branch, raw_nz_od_A=raw_dist, modeled_nz_od_A=new_nz_od, moved_atoms=moved_report
    )


def prepare(raw_data, selected_data, header, branch, ccd_root):
    """Verify pinned 7RZL inputs, apply explicit local B65/B177 hypothesis, and build templates."""
    _check(pi.sha256(raw_data) == SOURCE, 'unverified source')
    _check(branch in BRANCHES, f'unsupported branch: {branch}')
    hdr = _pinned(header, HEADER)
    from meeko.polymer import ResidueTemplate

    _pinned(_ccd_path(ccd_root, 'MSE'), CCD['MSE'])
    _pinned(_ccd_path(ccd_root, 'CSX'), CCD['CSX'])
    fmn_tpl = _ccd_template(_ccd_path(ccd_root, 'FMN'), CCD['FMN'], deprot=('O2P', 'O3P'))
    epe_tpl = _ccd_template(_ccd_path(ccd_root, 'EPE'), CCD['EPE'], deprot=('O3S',), extra_charges={'N4': 1})
    fmt_tpl = _ccd_template(_ccd_path(ccd_root, 'FMT'), CCD['FMT'], deprot=('O2',))

    selected_lines = selected_data.decode('ascii').splitlines(True)
    atoms = _atoms(selected_data.decode('ascii'))
    _check(len(atoms) == 3622, f'unexpected biological-selected atom count: {len(atoms)} (expected 3622)')
    peptide_links = _verify_header(hdr, atoms)

    # Verify all 15 MSE sites (8 heavy atoms each) and disclose zero-occupancy MSE B74 explicitly
    mse_sites = {}
    for ch, num in MSE_SITES:
        site = {l[12:16].strip(): s for s, l in atoms.items()
                if l[17:20] == 'MSE' and l[21] == ch and int(l[22:26]) == num}
        _check(set(site) == {'N', 'CA', 'C', 'O', 'CB', 'CG', 'SE', 'CE'}, f'MSE {ch}{num} atom set')
        _check(atoms[site['SE']][76:78].strip().title() == 'Se', f'MSE {ch}{num} SE element')
        mse_sites[(ch, num)] = site

    zero_occ = [dict(serial=s, atom=l[12:16].strip(), residue=l[17:26].strip(), occ=float(l[54:60]))
                for s, l in sorted(atoms.items()) if float(l[54:60]) == 0.0]
    _check(len(zero_occ) == 8 and all(x['residue'] == 'MSE B  74' for x in zero_occ),
           f'unexpected zero-occupancy atoms: {len(zero_occ)}')

    working, remediation = _remediate_clash(selected_lines, atoms, branch)
    view = ''.join(l for l in working.decode('ascii').splitlines(True) if not l.startswith('CONECT')).encode('ascii')

    templates = {
        'MSE': internal_mse_template(),
        'CSX': ResidueTemplate(
            'C(=O)C([H])(N[H])C([H])([H])[S](=O)[H]',
            {0: 'C-term', 4: 'N-term'},
            'C O CA HA N H CB HB2 HB3 SG OD HG'.split(),
        ),
        'FMN': fmn_tpl,
        'EPE': epe_tpl,
        'FMT': fmt_tpl,
    }
    record = dict(
        policy=POLICY,
        branch=branch,
        source_sha256=SOURCE,
        selected_sha256=pi.sha256(selected_data),
        modeled_sha256=pi.sha256(working),
        header_sha256=HEADER,
        ccd=CCD,
        charge_domain=DOMAIN,
        mse_count=len(MSE_SITES),
        zero_occupancy_residues=[dict(residue='MSE B 74', atoms=zero_occ)],
        peptide_links=peptide_links,
        clash_remediation=remediation,
        MSE='15 internal MSE residues preserving true Element::Se (AD4 type Se, finite Gasteiger partial charge, formal 0); ALA A0 - MSE A1 is an internal peptide bond',
        CSX='CSX B177 matching CSX.cif (CB-SG single, SG=OD double, SG-HG single)',
        limitations=(
            'Vina only (vina-se-v1: Element::Se maps to Vina S_P; AD4 unconditionally rejected). '
            'All 8 heavy atoms of MSE B74 carry occupancy 0.00 in the source crystal structure. '
            'LYS B65 / CSX B177 1.3006 A REMARK 500 clash resolved by explicit opt-in local rotation '
            f'hypothesis ({branch}); raw source.pdb is preserved untouched.'
        ),
    )
    return working, view, templates, record


def internal_mse_template():
    from meeko.polymer import ResidueTemplate
    return ResidueTemplate(
        'C(=O)C([H])(N[H])C([H])([H])C([H])([H])[Se]C([H])([H])[H]',
        {0: 'C-term', 4: 'N-term'},
        'C O CA HA N H CB HB2 HB3 CG HG2 HG3 SE CE HE1 HE2 HE3'.split(),
    )


def convert_with_se(view_data, extra_templates):
    """Offline Meeko rigid receptor conversion with explicit Element::Se typing (no element aliasing)."""
    text = view_data.decode('ascii')
    heavy = [line for line in text.splitlines() if line.startswith(('ATOM  ', 'HETATM'))
             and line[76:78].strip() not in ('H', 'D')]
    _check(bool(heavy), 'empty receptor heavy atoms')
    templates = pi.ResidueChemTemplates.create_from_defaults()
    for name, template in extra_templates.items():
        _check(name not in templates.residue_templates and name not in templates.ambiguous,
               f'reserved Meeko template name: {name}')
        templates.residue_templates[name] = template
    prep = pi.MoleculePreparation(
        rigid_macrocycles=True,
        add_atom_types=[{'smarts': '[#34]', 'atype': 'Se'}],
    )
    polymer = pi.Polymer.from_pdb_string(text, templates, prep, allow_bad_res=False)
    monomers = polymer.get_valid_monomers()
    _check(len(monomers) == len(polymer.monomers), 'meeko rejected receptor residues')
    for key, monomer in monomers.items():
        for index, atom in enumerate(monomer.molsetup.atoms):
            _check(atom.is_ignore or atom.atom_type is not None,
                   f'untyped Meeko receptor atom {key}:{monomer.input_resname} idx={index} Z={atom.atomic_num}')
    output, flexible = pi.PDBQTWriterLegacy.write_from_polymer(polymer)
    _check(not flexible, 'unexpected flexible residues in rigid receptor')
    written = pi.pdbqt_atoms(output)
    out_heavy = [line for line in written if line[77:].strip() not in ('H', 'HD')]
    _check(Counter(map(pi.xyz, heavy)) == Counter(map(pi.xyz, out_heavy)),
           'retained receptor heavy coordinates differ from modeled view')

    chem = pi.Chem
    offsets, mol = {}, chem.Mol()
    for key, monomer in monomers.items():
        offsets[key] = mol.GetNumAtoms()
        mol = chem.CombineMols(mol, monomer.rdkit_mol)
    editable = chem.RWMol(mol)
    for (first, second), pairs in polymer.bonds.items():
        for raw_a, raw_b in pairs:
            a = monomers[first].mapidx_from_raw[raw_a]
            b = monomers[second].mapidx_from_raw[raw_b]
            editable.AddBond(offsets[first] + a, offsets[second] + b, chem.BondType.SINGLE)
    serial_of = {}
    for key, monomer in monomers.items():
        for index, atom in enumerate(monomer.molsetup.atoms):
            if atom.is_ignore:
                continue
            local = monomer.molsetup_mapidx[index]
            count = len(serial_of) + 1
            line = written[count - 1]
            pos = monomer.rdkit_mol.GetConformer().GetAtomPosition(local)
            sym = monomer.rdkit_mol.GetAtomWithIdx(local).GetAtomicNum()
            _check(int(line[6:11]) == count and sym == atom.atomic_num
                   and math.dist(pi.xyz(line), tuple(pos)) <= 2e-3,
                   f'receptor atom mapping failed at {key} serial {count}')
            serial_of[offsets[key] + local] = count
    _check(len(serial_of) == len(written), 'receptor atom count mismatch')
    bonds, parents = pi.graph_from(editable, serial_of)
    metadata = {serial: (editable.GetAtomWithIdx(i).GetFormalCharge(), editable.GetAtomWithIdx(i).GetIsotope())
                for i, serial in serial_of.items()}
    marked = f'REMARK FerrumDock charge-domain {DOMAIN}\n' + output.rstrip('\n') + '\n'
    return marked, bonds, parents, metadata


def validate(working, text, sm, bonds, meta, parents, rec):
    """Independently verify heavy bijection, 15 MSE Se sites, CSX B177, peptide bonds, clearance and cofactors."""
    src = _atoms(working.decode('ascii'))
    out = _atoms(text)
    _check(len(sm) == 3622 and len(set(sm.values())) == 3622, 'heavy map cardinality')
    _check(f'REMARK FerrumDock charge-domain {DOMAIN}' in text.splitlines(), 'missing charge-domain remark')
    _check(all(meta[h] == (0, 0) for h in parents), 'non-neutral polar H')

    counts = Counter(parents.values())
    # Verify all 15 MSE residues preserve true Element::Se (never aliased to S)
    for ch, num in MSE_SITES:
        site = {src[i][12:16].strip(): (i, sm[i]) for i in src
                if src[i][17:20] == 'MSE' and src[i][21] == ch and int(src[i][22:26]) == num}
        _check(set(site) == {'N', 'CA', 'C', 'O', 'CB', 'CG', 'SE', 'CE'}, f'MSE {ch}{num} exported count')
        for an, (src_i, s) in site.items():
            _check(out[s][12:16].strip() == an and out[s][17:20] == 'MSE'
                   and out[s][21] == ch and out[s][30:54] == src[src_i][30:54],
                   f'MSE {ch}{num} identity mismatch at {an}')
        se_s = site['SE'][1]
        _check(out[se_s][77:].strip() == 'Se', f'MSE {ch}{num} SE type mismatch: {out[se_s][77:].strip()!r}')
        _check(math.isfinite(float(out[se_s][70:76])) and meta[se_s] == (0, 0) and counts[se_s] == 0,
               f'MSE {ch}{num} SE charge/H state')
        _check(bonds.get(tuple(sorted((site['CG'][1], se_s)))) == ('single', False)
               and bonds.get(tuple(sorted((se_s, site['CE'][1])))) == ('single', False),
               f'MSE {ch}{num} Se-C bond orders')
        _check(counts[site['N'][1]] == 1, f'MSE {ch}{num} amide NH count (must be internal)')

    # Verify CSX B177 exact heavy identity, SG=OD double bond, SG-HG polar H
    csx = {src[i][12:16].strip(): (i, sm[i]) for i in src
           if src[i][17:20] == 'CSX' and src[i][21] == CSX_SITE[0] and int(src[i][22:26]) == CSX_SITE[1]}
    _check(set(csx) == {'N', 'CA', 'CB', 'SG', 'C', 'O', 'OD'}, 'CSX B177 exported count')
    for an, (src_i, s) in csx.items():
        _check(out[s][12:16].strip() == an and out[s][17:20] == 'CSX'
               and out[s][21] == 'B' and out[s][30:54] == src[src_i][30:54],
               f'CSX B177 identity mismatch at {an}')
    _check(bonds.get(tuple(sorted((csx['CB'][1], csx['SG'][1])))) == ('single', False)
           and bonds.get(tuple(sorted((csx['SG'][1], csx['OD'][1])))) == ('double', False),
           'CSX B177 SG bond orders')
    _check(counts[csx['SG'][1]] == 1 and counts[csx['OD'][1]] == 0 and counts[csx['N'][1]] == 1,
           'CSX B177 polar H counts')

    # Verify NO covalent bond between LYS B65 and CSX B177
    lys_s = {sm[i] for i, l in src.items() if l[21] == 'B' and int(l[22:26]) == 65}
    csx_s = {s for _, s in csx.values()}
    _check(not any((u in lys_s and v in csx_s) or (v in lys_s and u in csx_s) for u, v in bonds),
           'spurious covalent bond between LYS B65 and CSX B177')

    # Verify site polar H clearance around LYS B65 and CSX B177
    site_h = [s for s, l in out.items() if l[77:].strip() == 'HD'
              and (l[21], int(l[22:26])) in (LYS_SITE, CSX_SITE)]
    min_h = min(math.dist(pi.xyz(out[h]), pi.xyz(l))
                for h in site_h for s, l in out.items()
                if (l[21], int(l[22:26])) != (out[h][21], int(out[h][22:26])))
    _check(min_h >= MIN_SITE_H_CLEARANCE, f'site polar H clash at B65/B177: {min_h:.3f} A')
    rec['clash_remediation']['min_site_polar_h_A'] = min_h

    # Verify all unique peptide LINKs (including ALA A0 - MSE A1 and CSX B177 flanks)
    for link in rec['peptide_links']:
        i, j = link['source_serials']
        a, b = sm[i], sm[j]
        link['exported_serials'] = [a, b]
        _check(bonds.get(tuple(sorted((a, b)))) == ('single', False),
               f'missing peptide bond {link["a"]} - {link["b"]}')

    # Verify FMN (-2), EPE (0), FMT (-1)
    for ch, num in FMN_SITES:
        site = [sm[i] for i, l in src.items() if l[17:20] == 'FMN' and l[21] == ch and int(l[22:26]) == num]
        _check(len(site) == 31 and sum(meta[s][0] for s in site) == -2, f'FMN {ch}{num} state mismatch')
    epe_s = [sm[i] for i, l in src.items() if l[17:20] == 'EPE' and l[21] == EPE_SITE[0] and int(l[22:26]) == EPE_SITE[1]]
    _check(len(epe_s) == 15 and sum(meta[s][0] for s in epe_s) == 0, 'EPE B303 state mismatch')
    fmt_s = [sm[i] for i, l in src.items() if l[17:20] == 'FMT' and l[21] == FMT_SITE[0] and int(l[22:26]) == FMT_SITE[1]]
    _check(len(fmt_s) == 3 and sum(meta[s][0] for s in fmt_s) == -1, 'FMT A303 state mismatch')
