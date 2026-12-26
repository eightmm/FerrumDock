"""Pinned experimental 7PRI_7TI receptor model (header-confirmed ASN B203 -- NAG B405).

Preserves global fdprep_glycan.LINK_RANGE_A intact and preserves every observed
heavy atom coordinate untouched (0.000 A shift).
- Verifies SHA-256 of raw 7PRI_7TI_protein.pdb, mmCIF header 7PRI.cif, and local
  CCD NAG.cif.
- Confirms all 5 _struct_conn N-glycosylation links (including covale5:
  ASN B203 ND2 -- NAG B405 C1 at 2.184 A), both CYS 45--235 disulfides, and all
  6 Zn-coordinating HIS links (A/B 117 NE2, 119 NE2, 142 ND1).
- Validates beta-D-GlcNAc stereochemistry (C1..C5 chiral volumes) and internal
  bond geometry across all 5 NAG residues.
- Holds NAG B405 out of the Meeko polymer view so unmodified fdprep_glycan
  processes the 4 normal N-glycans, then restores ASN B203 -- NAG B405 using
  Meeko's own MoleculePreparation on the peptide-capped G01 graph (verified
  against the reference G01 A74 site) and explicitly links ND2--C1 in fdmol-v1.
"""
from collections import Counter, defaultdict
import math
from pathlib import Path

import meeko_offline as pi
import fdprep_glycan as gly

POLICY = 'pb2-7pri-header-glycan-b203-v1'
SOURCE = '3b8b92ba7c704d3760ec7bfa803c55887fb67ece3a496abe733adcab027b2cc9'
HEADER = 'dd510db31a5a922c5a572e12fc10283f2b15fefba8872453efd7b4c15f0585cd'
CCD = {'NAG': 'eada750ebb20e7abd76ef486c0a8278e461309e1cdde415545bb1c63c09bfb0f'}

EXPECTED_GLYCANS = (
    ('ASN A  74 ', 'NAG A 402 ', 1.457),
    ('ASN A 189 ', 'NAG A 403 ', 1.451),
    ('ASN B 189 ', 'NAG B 403 ', 1.430),
    ('ASN B  74 ', 'NAG B 404 ', 1.446),
    ('ASN B 203 ', 'NAG B 405 ', 2.184),
)
EXPECTED_DISULFIDES = (
    ('CYS A  45 ', 'CYS A 235 ', 2.108),
    ('CYS B  45 ', 'CYS B 235 ', 2.096),
)
ZN_DONORS = (
    (' ZN A 401 ', 'HIS A 117 ', 'NE2', 'HID', 1.985),
    (' ZN A 401 ', 'HIS A 119 ', 'NE2', 'HID', 2.078),
    (' ZN A 401 ', 'HIS A 142 ', 'ND1', 'HIE', 2.044),
    (' ZN B 402 ', 'HIS B 117 ', 'NE2', 'HID', 1.974),
    (' ZN B 402 ', 'HIS B 119 ', 'NE2', 'HID', 2.066),
    (' ZN B 402 ', 'HIS B 142 ', 'ND1', 'HIE', 2.004),
)
ZN_HIS_VARIANTS = {
    'A:117': 'HID', 'A:119': 'HID', 'A:142': 'HIE',
    'B:117': 'HID', 'B:119': 'HID', 'B:142': 'HIE',
}
REMOVED_GOL = frozenset({'GOL B 401 '})
ASN_B203_SITE = 'ASN B 203 '
NAG_B405_SITE = 'NAG B 405 '
CHAIN_AUTH_TO_PDB = {'AAA': 'A', 'BBB': 'B'}


def _check(condition, message):
    if not condition:
        raise ValueError('7PRI: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(len(data) <= 2_000_000 and pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data


def _read_cif_header(path, digest):
    import gemmi
    raw = _pinned(path, digest).decode('utf-8')
    lines = raw.splitlines()
    # Research headers are truncated before _atom_site, leaving a trailing empty loop_.
    while lines and lines[-1].strip() in ('', '#', 'loop_'):
        lines.pop()
    return gemmi.cif.read_string('\n'.join(lines) + '\n').sole_block()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _coords(x):
    return ''.join(f'{v:8.3f}' for v in x)


def _parse_conect(lines):
    edges = set()
    for l in lines:
        if l.startswith('CONECT'):
            ids = [int(l[k:k + 5]) for k in range(6, len(l.rstrip('\r\n')), 5) if l[k:k + 5].strip()]
            for other in ids[1:]:
                edges.add((ids[0], other))
    return edges


def _nag_stereochemistry(atoms, nag_map, nd2_serial):
    """Verify beta-D-GlcNAc chiral volumes at C1..C5 and internal heavy bond lengths."""
    import numpy as np

    def p(name):
        return np.array(pi.xyz(atoms[nag_map[name]]))

    nd2 = np.array(pi.xyz(atoms[nd2_serial]))
    vols = dict(
        C1=float(np.dot(np.cross(p('O5') - p('C1'), p('C2') - p('C1')), nd2 - p('C1'))),
        C2=float(np.dot(np.cross(p('C1') - p('C2'), p('C3') - p('C2')), p('N2') - p('C2'))),
        C3=float(np.dot(np.cross(p('C2') - p('C3'), p('C4') - p('C3')), p('O3') - p('C3'))),
        C4=float(np.dot(np.cross(p('C3') - p('C4'), p('C5') - p('C4')), p('O4') - p('C4'))),
        C5=float(np.dot(np.cross(p('C4') - p('C5'), p('O5') - p('C5')), p('C6') - p('C5'))),
    )
    signs = {'C1': 1, 'C2': -1, 'C3': 1, 'C4': -1, 'C5': 1}
    for center, sign in signs.items():
        v = vols[center]
        _check(v * sign > 1.0, f'beta-D-GlcNAc stereochemistry check failed at {center}: vol={v:+.3f}')
    return {k: round(v, 3) for k, v in vols.items()}


def prepare(data, header_path, ccd_root):
    """Verify raw 7PRI, mmCIF header, NAG CCD, all 5 glycans, stereochemistry, and Zn donors."""
    _check(pi.sha256(data) == SOURCE, 'unverified source identity')
    import gemmi

    nag_ccd = gly.ccd_sugar(ccd_root, 'NAG')
    _check(nag_ccd['sha256'] == CCD['NAG'], 'NAG CCD sha256 mismatch')

    block = _read_cif_header(header_path, HEADER)
    conns = []
    for row in block.find(
        '_struct_conn.',
        ['id', 'conn_type_id', 'ptnr1_auth_asym_id', 'ptnr1_auth_seq_id', 'ptnr1_auth_comp_id', 'ptnr1_label_atom_id',
         'ptnr2_auth_asym_id', 'ptnr2_auth_seq_id', 'ptnr2_auth_comp_id', 'ptnr2_label_atom_id', 'pdbx_dist_value'],
    ):
        conns.append([gemmi.cif.as_string(x) for x in row])

    def norm_site(asym, seq, comp):
        ch = CHAIN_AUTH_TO_PDB.get(asym, asym)
        return f'{comp:>3s} {ch}{int(seq):4d} '

    header_covale = {}
    header_disulf = {}
    header_metalc = {}
    for cid, ctype, a1, s1, c1, at1, a2, s2, c2, at2, dist in conns:
        p1, p2 = (norm_site(a1, s1, c1), at1), (norm_site(a2, s2, c2), at2)
        d = float(dist)
        if ctype == 'covale':
            header_covale[frozenset((p1, p2))] = (cid, d)
        elif ctype == 'disulf':
            header_disulf[frozenset((p1, p2))] = (cid, d)
        elif ctype == 'metalc' and '7TI' not in (c1, c2):
            header_metalc[frozenset((p1, p2))] = (cid, d)

    lines = data.decode('ascii').splitlines(True)
    atoms = _atoms(data.decode('ascii'))
    edges = _parse_conect(lines)
    sites = defaultdict(dict)
    for ser, line in atoms.items():
        sites[line[17:27]][line[12:16].strip()] = ser

    glycan_audit = []
    for asn_site, nag_site, exp_d in EXPECTED_GLYCANS:
        key = frozenset(((asn_site, 'ND2'), (nag_site, 'C1')))
        _check(key in header_covale, f'missing header _struct_conn for {asn_site.strip()} -- {nag_site.strip()}')
        cid, hdr_d = header_covale[key]
        _check(abs(hdr_d - exp_d) < 0.002, f'header distance mismatch on {cid}: {hdr_d}')
        nd2_s = sites[asn_site]['ND2']
        c1_s = sites[nag_site]['C1']
        _check({(nd2_s, c1_s), (c1_s, nd2_s)} <= edges, f'missing reciprocal CONECT on {nag_site.strip()}')
        obs_d = math.dist(pi.xyz(atoms[nd2_s]), pi.xyz(atoms[c1_s]))
        _check(abs(obs_d - hdr_d) < 0.002, f'observed vs header distance mismatch on {nag_site.strip()}')
        nag_map = sites[nag_site]
        _check(set(nag_map) == set(nag_ccd['heavy']), f'incomplete heavy atoms in {nag_site.strip()}')
        for aname, ser in nag_map.items():
            _check(atoms[ser][76:78].strip().upper() == nag_ccd['heavy'][aname] and not atoms[ser][78:80].strip(),
                   f'element or charge mismatch in {nag_site.strip()} {aname}')
        for (a, b) in nag_ccd['bonds']:
            sa, sb = nag_map[a], nag_map[b]
            _check({(sa, sb), (sb, sa)} <= edges, f'missing internal CONECT {a}-{b} in {nag_site.strip()}')
            bd = math.dist(pi.xyz(atoms[sa]), pi.xyz(atoms[sb]))
            _check(1.18 < bd < 1.62, f'internal bond {a}-{b} out of range ({bd:.3f} A) in {nag_site.strip()}')
        vols = _nag_stereochemistry(atoms, nag_map, nd2_s)
        glycan_audit.append(dict(
            conn_id=cid,
            asn=asn_site,
            nag=nag_site,
            source_serials=[nd2_s, c1_s],
            header_distance_A=hdr_d,
            observed_distance_A=round(obs_d, 4),
            chiral_volumes_A3=vols,
        ))

    disulfide_audit = []
    for c1_site, c2_site, exp_d in EXPECTED_DISULFIDES:
        key = frozenset(((c1_site, 'SG'), (c2_site, 'SG')))
        _check(key in header_disulf, f'missing header disulf {c1_site.strip()} -- {c2_site.strip()}')
        cid, hdr_d = header_disulf[key]
        s1, s2 = sites[c1_site]['SG'], sites[c2_site]['SG']
        obs_d = math.dist(pi.xyz(atoms[s1]), pi.xyz(atoms[s2]))
        _check(abs(hdr_d - exp_d) < 0.002 and abs(obs_d - hdr_d) < 0.005, f'disulfide distance mismatch on {cid}')
        disulfide_audit.append(dict(conn_id=cid, sites=[c1_site, c2_site], source_serials=[s1, s2],
                                    header_distance_A=hdr_d, observed_distance_A=round(obs_d, 4)))

    zn_audit = []
    for zn_site, his_site, atom_name, state, exp_d in ZN_DONORS:
        key = frozenset(((zn_site, 'ZN'), (his_site, atom_name)))
        _check(key in header_metalc, f'missing header Zn coordination {zn_site.strip()} -- {his_site.strip()} {atom_name}')
        cid, hdr_d = header_metalc[key]
        zs, hs = sites[zn_site]['ZN'], sites[his_site][atom_name]
        obs_d = math.dist(pi.xyz(atoms[zs]), pi.xyz(atoms[hs]))
        _check(abs(hdr_d - exp_d) < 0.002 and abs(obs_d - hdr_d) < 0.005, f'Zn distance mismatch on {cid}')
        zn_audit.append(dict(conn_id=cid, zn=zn_site, donor_site=his_site, donor_atom=atom_name,
                             his_state=state, source_serials=[zs, hs],
                             header_distance_A=hdr_d, observed_distance_A=round(obs_d, 4)))

    record = dict(
        policy=POLICY,
        source_sha256=SOURCE,
        header_sha256=HEADER,
        ccd=dict(CCD),
        global_link_range_A=list(gly.LINK_RANGE_A),
        glycans_header_audit=glycan_audit,
        disulfides=disulfide_audit,
        zinc_coordination=zn_audit,
        zn_his_variants=dict(ZN_HIS_VARIANTS),
        limitations=(
            'Experimental receptor model retaining observed 2.184 A ASN B203 ND2 -- NAG B405 C1 '
            'coordinates with header-confirmed covalent bond restored without altering global '
            'fdprep_glycan.LINK_RANGE_A. Not metal coordination energy qualification or pKa prediction.'
        ),
    )
    return dict(ZN_HIS_VARIANTS), nag_ccd, record


def strip_for_meeko(working_bytes):
    """Hold NAG B405 out of the Meeko polymer view so unmodified fdprep_glycan handles the 4 normal sites."""
    lines = working_bytes.decode('ascii').splitlines(True)
    nag_lines = [l for l in lines if l.startswith('HETATM') and l[17:27] == NAG_B405_SITE]
    _check(len(nag_lines) == 14, f'expected 14 NAG B405 heavy lines, got {len(nag_lines)}')
    nag_serials = {int(l[6:11]) for l in nag_lines}
    view = []
    for l in lines:
        if l.startswith(('ATOM  ', 'HETATM')) and int(l[6:11]) in nag_serials:
            continue
        if l.startswith('CONECT'):
            ids = [int(l[k:k + 5]) for k in range(6, len(l.rstrip('\r\n')), 5) if l[k:k + 5].strip()]
            if ids[0] in nag_serials:
                continue
            kept = [ids[0]] + [x for x in ids[1:] if x not in nag_serials]
            if len(kept) < 2:
                continue
            l = 'CONECT' + ''.join(f'{x:5d}' for x in kept) + '\n'
        view.append(l)
    return ''.join(view).encode('ascii'), nag_lines


def _parameterize_b203_b405(working_bytes, nag_lines, nag_ccd):
    """Run Meeko MoleculePreparation on the exact peptide-capped ASN B203 -- NAG B405 molecule."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    work_atoms = _atoms(working_bytes.decode('ascii'))
    by_site = defaultdict(dict)
    for ser, line in work_atoms.items():
        by_site[line[17:27]][line[12:16].strip()] = line

    prev_site = next(k for k in by_site if k[4:10] == 'B 202 ')
    next_site = next(k for k in by_site if k[4:10] == 'B 204 ')
    asn_map = by_site[ASN_B203_SITE]
    nag_map = {l[12:16].strip(): l for l in nag_lines}
    _check(set(asn_map) == set(gly.ASN_ELEMENTS) and set(nag_map) == set(nag_ccd['heavy']),
           'unexpected ASN B203 or NAG B405 atom inventory')

    btypes = {
        'single': Chem.BondType.SINGLE,
        'double': Chem.BondType.DOUBLE,
        'triple': Chem.BondType.TRIPLE,
        'aromatic': Chem.BondType.AROMATIC,
    }
    rw = Chem.RWMol()
    idx = {}
    pos = {}

    def add_atom(key, elem, xyz_tuple):
        i = rw.AddAtom(Chem.Atom(elem))
        idx[key] = i
        pos[i] = xyz_tuple
        return i

    # Peptide caps matching Meeko N-term/C-term padding: prev CA-C(=O) and next N-CA.
    add_atom('CAP_PCA', 'C', pi.xyz(by_site[prev_site]['CA']))
    add_atom('CAP_PC', 'C', pi.xyz(by_site[prev_site]['C']))
    add_atom('CAP_PO', 'O', pi.xyz(by_site[prev_site]['O']))
    add_atom('CAP_NN', 'N', pi.xyz(by_site[next_site]['N']))
    add_atom('CAP_NCA', 'C', pi.xyz(by_site[next_site]['CA']))

    for aname, elem in sorted(gly.ASN_ELEMENTS.items()):
        add_atom(('ASN', aname), elem, pi.xyz(asn_map[aname]))
    for nname, elem in sorted(nag_ccd['heavy'].items()):
        add_atom(('NAG', nname), elem, pi.xyz(nag_map[nname]))

    rw.AddBond(idx['CAP_PCA'], idx['CAP_PC'], Chem.BondType.SINGLE)
    rw.AddBond(idx['CAP_PC'], idx['CAP_PO'], Chem.BondType.DOUBLE)
    rw.AddBond(idx['CAP_PC'], idx[('ASN', 'N')], Chem.BondType.SINGLE)
    rw.AddBond(idx[('ASN', 'C')], idx['CAP_NN'], Chem.BondType.SINGLE)
    rw.AddBond(idx['CAP_NN'], idx['CAP_NCA'], Chem.BondType.SINGLE)
    for (a, b), order in sorted(gly.ASN_BONDS.items()):
        rw.AddBond(idx[('ASN', a)], idx[('ASN', b)], btypes[order])
    for (a, b), order in sorted(nag_ccd['bonds'].items()):
        rw.AddBond(idx[('NAG', a)], idx[('NAG', b)], btypes[order])
    rw.AddBond(idx[('ASN', 'ND2')], idx[('NAG', 'C1')], Chem.BondType.SINGLE)

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, xyz_tuple in pos.items():
        conf.SetAtomPosition(i, Point3D(*xyz_tuple))
    mol.AddConformer(conf, assignId=True)
    mol_h = Chem.AddHs(mol, addCoords=True)

    # Confirm heavy coordinates did not move during AddHs.
    for i, xyz_tuple in pos.items():
        p_after = tuple(mol_h.GetConformer().GetAtomPosition(i))
        _check(math.dist(xyz_tuple, p_after) < 1e-6, 'heavy atom moved during B203/B405 AddHs')

    setups = pi.MoleculePreparation(rigid_macrocycles=True).prepare(mol_h)
    _check(len(setups) == 1, 'expected single Meeko setup for ASN B203 -- NAG B405')
    setup = setups[0]
    info_by_idx = {}
    for atom in setup.atoms:
        if atom.is_ignore:
            continue
        p = tuple(mol_h.GetConformer().GetAtomPosition(atom.index))
        info_by_idx[atom.index] = dict(
            ad_type=atom.atom_type,
            charge=float(atom.charge),
            xyz=tuple(round(v, 3) for v in p),
        )

    asn_params = {}
    for aname in gly.ASN_ELEMENTS:
        ai = idx[('ASN', aname)]
        asn_params[aname] = info_by_idx[ai]
    nag_params = {}
    for nname in nag_ccd['heavy']:
        ni = idx[('NAG', nname)]
        nag_params[nname] = info_by_idx[ni]

    # Collect polar H on ASN (N, ND2) and NAG (N2, O3, O4, O6).
    asn_h = {}
    for parent_name, h_label in (('N', 'H'), ('ND2', 'HD21')):
        pi_idx = idx[('ASN', parent_name)]
        hs = [n.GetIdx() for n in mol_h.GetAtomWithIdx(pi_idx).GetNeighbors() if n.GetAtomicNum() == 1]
        _check(len(hs) == 1 and hs[0] in info_by_idx, f'expected 1 polar H on ASN B203 {parent_name}')
        asn_h[h_label] = dict(parent=parent_name, **info_by_idx[hs[0]])

    nag_h = {}
    expected_nag_h = {'N2': 'HN2', 'O3': 'HO3', 'O4': 'HO4', 'O6': 'HO6'}
    for parent_name, h_label in expected_nag_h.items():
        pi_idx = idx[('NAG', parent_name)]
        hs = [n.GetIdx() for n in mol_h.GetAtomWithIdx(pi_idx).GetNeighbors() if n.GetAtomicNum() == 1]
        _check(len(hs) == 1 and hs[0] in info_by_idx, f'expected 1 polar H on NAG B405 {parent_name}')
        nag_h[h_label] = dict(parent=parent_name, **info_by_idx[hs[0]])

    return asn_params, asn_h, nag_params, nag_h


def _format_atom_name(name):
    return f' {name:<3}' if len(name) <= 3 else name[:4]


def restore(working_bytes, text, bonds, parents, metadata, nag_lines, nag_ccd, record):
    """Splice glycosylated ASN B203 and NAG B405 into the Meeko export with exact G01 parameters."""
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    asn_params, asn_h, nag_params, nag_h = _parameterize_b203_b405(working_bytes, nag_lines, nag_ccd)

    # Cross-check computed partial charges and AD4 types against Meeko's own G01 A74 reference!
    raw_out = _atoms(text)
    ref_g01 = {l[12:16].strip(): l for l in raw_out.values() if l[17:27] == 'G01 A  74 '}
    _check(len(ref_g01) == 28, 'missing reference G01 A74 site in Meeko output')
    max_q_diff = 0.0
    for aname, param in asn_params.items():
        rl = ref_g01[aname]
        _check(rl[77:].strip() == param['ad_type'], f'ASN B203 {aname} AD4 type disagrees with G01 A74')
        max_q_diff = max(max_q_diff, abs(float(rl[70:76]) - param['charge']))
    for nname, param in nag_params.items():
        rl = ref_g01['1' + nname]
        _check(rl[77:].strip() == param['ad_type'], f'NAG B405 {nname} AD4 type disagrees with G01 A74')
        max_q_diff = max(max_q_diff, abs(float(rl[70:76]) - param['charge']))
    _check(max_q_diff <= 0.002, f'B203/B405 Gasteiger charge mismatch vs G01 A74: {max_q_diff:.4f}')

    # Locate ASN B203 atoms in Meeko output; drop the extra unglycosylated amide H (keep 1 HD21).
    b203_lines = {l[12:16].strip(): s for s, l in raw_out.items() if l[17:27] == ASN_B203_SITE}
    nd2_old = b203_lines['ND2']
    old_nd2_hs = sorted(h for h, p in parents.items() if p == nd2_old)
    _check(len(old_nd2_hs) == 2, f'expected 2 unglycosylated ND2 hydrogens on ASN B203, got {len(old_nd2_hs)}')
    keep_hd21_old, drop_hd22_old = old_nd2_hs[0], old_nd2_hs[1]

    # Build new contiguous PDBQT lines (1..N) and serial remapping old -> new.
    new_lines = []
    old_to_new = {}
    for line in text.splitlines():
        if not line.startswith(('ATOM  ', 'HETATM')):
            new_lines.append(line)
            continue
        old_s = int(line[6:11])
        if old_s == drop_hd22_old:
            continue
        new_s = len(old_to_new) + 1
        old_to_new[old_s] = new_s
        if line[17:27] == ASN_B203_SITE:
            aname = line[12:16].strip()
            if aname in asn_params:
                p = asn_params[aname]
                line = f'{line[:6]}{new_s:5d}{line[11:70]}{p["charge"]:+6.3f} {p["ad_type"]:<2}'
            elif old_s == keep_hd21_old:
                p = asn_h['HD21']
                line = (f'ATOM  {new_s:5d} HD21 {ASN_B203_SITE}   {_coords(p["xyz"])}'
                        f'  1.00  0.00    {p["charge"]:+6.3f} {p["ad_type"]:<2}')
            else:
                p = asn_h['H']
                line = f'{line[:6]}{new_s:5d}{line[11:70]}{p["charge"]:+6.3f} {p["ad_type"]:<2}'
        else:
            line = f'{line[:6]}{new_s:5d}{line[11:]}'
        new_lines.append(line)

    # Remap bonds, parents, metadata after dropping drop_hd22_old.
    new_bonds = {}
    for (a, b), val in bonds.items():
        if drop_hd22_old in (a, b):
            continue
        new_bonds[tuple(sorted((old_to_new[a], old_to_new[b])))] = val
    new_parents = {
        old_to_new[h]: old_to_new[p]
        for h, p in parents.items() if h != drop_hd22_old
    }
    new_metadata = {
        old_to_new[s]: val
        for s, val in metadata.items() if s != drop_hd22_old
    }

    # Append NAG B405 14 heavy atoms (exact source coords) + 4 polar H.
    nag_heavy_serials = {}
    nag_raw_by_name = {l[12:16].strip(): l for l in nag_lines}
    for nname in sorted(nag_ccd['heavy']):
        s = len(new_metadata) + 1
        nag_heavy_serials[nname] = s
        raw_l = nag_raw_by_name[nname]
        p = nag_params[nname]
        _check(pi.xyz(raw_l) == p['xyz'], f'NAG B405 {nname} coordinate drift')
        new_lines.append(
            f'HETATM{s:5d} {_format_atom_name(nname)} {NAG_B405_SITE}   '
            f'{raw_l[30:54]}  1.00  0.00    {p["charge"]:+6.3f} {p["ad_type"]:<2}'
        )
        new_metadata[s] = (0, 0)

    nag_h_serials = {}
    for hname, hinfo in sorted(nag_h.items()):
        s = len(new_metadata) + 1
        nag_h_serials[hname] = s
        parent_s = nag_heavy_serials[hinfo['parent']]
        new_lines.append(
            f'HETATM{s:5d} {_format_atom_name(hname)} {NAG_B405_SITE}   '
            f'{_coords(hinfo["xyz"])}  1.00  0.00    {hinfo["charge"]:+6.3f} {hinfo["ad_type"]:<2}'
        )
        new_metadata[s] = (0, 0)
        new_parents[s] = parent_s
        new_bonds[tuple(sorted((s, parent_s)))] = ('single', False)

    for (a, b), order in sorted(nag_ccd['bonds'].items()):
        new_bonds[tuple(sorted((nag_heavy_serials[a], nag_heavy_serials[b])))] = (order, False)

    # Restore the header-confirmed covalent ASN B203 ND2 -- NAG B405 C1 single bond.
    nd2_new = old_to_new[nd2_old]
    c1_new = nag_heavy_serials['C1']
    new_bonds[tuple(sorted((nd2_new, c1_new)))] = ('single', False)

    # Check polar H clashes on ASN B203 and NAG B405; rotate only newly generated NAG OH if needed.
    rebuilt_text = '\n'.join(new_lines) + '\n'
    out = _atoms(rebuilt_text)
    ids = list(out)
    xyz = np.array([pi.xyz(out[s]) for s in ids])
    id_to_idx = {s: i for i, s in enumerate(ids)}
    focus_hs = {old_to_new[keep_hd21_old], *nag_h_serials.values()}
    moves = []
    for h in sorted(focus_hs):
        k = id_to_idx[h]
        o = new_parents[h]
        clashing = [
            m for m, s in enumerate(ids)
            if s != h and s in new_parents and math.dist(xyz[k], xyz[m]) < 1.60
        ]
        if not clashing:
            continue
        _check(out[o][12:16].strip() in ('O3', 'O4', 'O6'), f'unresolved polar H clash on {out[h][12:27].strip()}')
        carbon = [s for pair in new_bonds if o in pair for s in pair if s not in (h, o)]
        _check(len(carbon) == 1, 'invalid NAG OH axis')
        center = np.array(pi.xyz(out[o]))
        axis = center - np.array(pi.xyz(out[carbon[0]]))
        axis /= np.linalg.norm(axis)
        near = [m for m in np.flatnonzero(np.linalg.norm(xyz - center, axis=1) < 4.5) if ids[m] not in (h, o, carbon[0])]
        for degree in (60, -60, 120, -120, 180):
            point = np.round(center + Rotation.from_rotvec(axis * math.radians(degree)).apply(xyz[k] - center), 3)
            if all(math.dist(point, xyz[m]) >= (1.60 if ids[m] in new_parents else 1.50 if out[ids[m]][77:].strip() in ('OA', 'NA') else 2.0) for m in near):
                moves.append(dict(serial=h, parent=o, site=out[h][12:27].strip(), degrees=degree,
                                  before=xyz[k].tolist(), after=point.tolist()))
                xyz[k] = point
                out[h] = out[h][:30] + _coords(point) + out[h][54:]
                break
        else:
            raise ValueError(f'7PRI: no clear NAG B405 hydroxyl orientation for {out[h][12:27].strip()}')

    # Final check: zero polar H--H clash < 1.60 A involving ASN B203 or NAG B405.
    b203_b405_hs = [s for s in new_parents if out[s][17:27] in (ASN_B203_SITE, NAG_B405_SITE)]
    min_local_hh = min(
        math.dist(xyz[id_to_idx[h]], xyz[id_to_idx[other]])
        for h in b203_b405_hs for other in new_parents if other != h
    )
    _check(min_local_hh >= 1.60, f'polar H--H clash at ASN B203 / NAG B405 ({min_local_hh:.4f} A)')

    record['b203_b405_restoration'] = dict(
        reference_site='G01 A  74 ',
        max_gasteiger_charge_diff_vs_G01_A74=round(max_q_diff, 6),
        restored_bond=[nd2_new, c1_new],
        nag_b405_oh_moves=moves,
        min_local_polar_H_H_A=round(min_local_hh, 4),
    )
    final_text = ''.join((out[int(l[6:11])] if l.startswith(('ATOM  ', 'HETATM')) else l) + '\n' for l in new_lines)
    return final_text, new_bonds, new_parents, new_metadata, 14, 1


def validate(raw_data, working_bytes, text, serial_map, bonds, metadata, parents, glycans, nag_ccd, record):
    """Independently verify heavy bijection, all 5 glycans, disulfides, Zn donors, and charge diffs."""
    _check(pi.sha256(raw_data) == SOURCE, 'raw source identity mismatch during validation')
    raw = _atoms(raw_data.decode('ascii'))
    work = _atoms(working_bytes.decode('ascii'))
    out = _atoms(text)

    # 1. Exact observed heavy-atom bijection (4566 retained + 2 repaired THR A75/B75 CG2 = 4568).
    retained_raw = {s: l for s, l in raw.items() if l[76:78].strip() != 'H' and l[17:27] not in REMOVED_GOL}
    _check(len(retained_raw) == 4566, f'expected 4566 retained raw heavy atoms, got {len(retained_raw)}')
    _check(len(serial_map) == 4568 and len(set(serial_map.values())) == 4568, 'heavy serial_map cardinality mismatch')
    work_by_xyz = {pi.xyz(l): s for s, l in work.items() if l[76:78].strip() != 'H'}
    raw_to_out = {}
    for s, raw_line in retained_raw.items():
        ws = work_by_xyz.get(pi.xyz(raw_line))
        _check(ws is not None and ws in serial_map, f'missing retained raw heavy atom {s}')
        os_id = serial_map[ws]
        out_line = out[os_id]
        elem = {'A': 'C', 'NA': 'N', 'OA': 'O', 'SA': 'S'}.get(out_line[77:].strip(), out_line[77:].strip())
        _check(raw_line[76:78].strip().title() == elem and pi.xyz(out_line) == pi.xyz(raw_line),
               f'identity or coordinate mismatch at raw serial {s}')
        raw_to_out[s] = os_id

    # 2. Verify 4 normal glycans + 5th restored ASN B203 -- NAG B405 glycan.
    _check(len(glycans) == 4 and sum(len(g['sugars']) for g in glycans) == 4, 'expected 4 normal glycans')
    asn_ids = {raw[s][12:16].strip(): raw_to_out[s] for s in retained_raw if raw[s][17:27] == ASN_B203_SITE}
    nag_ids = {raw[s][12:16].strip(): raw_to_out[s] for s in retained_raw if raw[s][17:27] == NAG_B405_SITE}
    _check(len(asn_ids) == 8 and len(nag_ids) == 14, 'ASN B203 or NAG B405 heavy atom count mismatch')
    _check(bonds.get(tuple(sorted((asn_ids['ND2'], nag_ids['C1'])))) == ('single', False),
           'missing exported ASN B203 ND2 -- NAG B405 C1 bond')
    combined_heavy = set(asn_ids.values()) | set(nag_ids.values())
    exp_internal = {tuple(sorted((asn_ids[a], asn_ids[b]))): (o, False) for (a, b), o in gly.ASN_BONDS.items()}
    exp_internal.update({tuple(sorted((nag_ids[a], nag_ids[b]))): (o, False) for (a, b), o in nag_ccd['bonds'].items()})
    exp_internal[tuple(sorted((asn_ids['ND2'], nag_ids['C1'])))] = ('single', False)
    obs_internal = {e: v for e, v in bonds.items() if set(e) <= combined_heavy}
    _check(obs_internal == exp_internal, 'ASN B203 -- NAG B405 internal bond graph mismatch')

    ext_heavy = [
        (a if a in combined_heavy else b)
        for (a, b), v in bonds.items()
        if (a in combined_heavy) != (b in combined_heavy) and a not in parents and b not in parents
    ]
    _check(sorted(ext_heavy) == sorted((asn_ids['N'], asn_ids['C'])),
           'ASN B203 -- NAG B405 external heavy links must be peptide N and C only')
    _check(all(metadata[s] == (0, 0) for s in combined_heavy), 'non-neutral atom in ASN B203 -- NAG B405')
    attached = sorted(p for p in parents.values() if p in combined_heavy)
    expected_polar = sorted([asn_ids['N'], asn_ids['ND2'], nag_ids['N2'], nag_ids['O3'], nag_ids['O4'], nag_ids['O6']])
    _check(attached == expected_polar, 'polar H parent mismatch on ASN B203 -- NAG B405')

    # Verify all 5 header glycan links are single bonds in exported graph.
    for entry in record['glycans_header_audit']:
        a, b = raw_to_out[entry['source_serials'][0]], raw_to_out[entry['source_serials'][1]]
        entry['exported_serials'] = [a, b]
        _check(bonds.get(tuple(sorted((a, b)))) == ('single', False),
               f'missing exported glycan bond for {entry["nag"].strip()}')

    # 3. Verify both CYS 45 -- CYS 235 disulfides.
    for entry in record['disulfides']:
        a, b = raw_to_out[entry['source_serials'][0]], raw_to_out[entry['source_serials'][1]]
        entry['exported_serials'] = [a, b]
        _check(bonds.get(tuple(sorted((a, b)))) == ('single', False)
               and a not in parents.values() and b not in parents.values(),
               f'disulfide bond or H mismatch on {entry["conn_id"]}')

    # 4. Verify Zn ions (+2, no covalent bonds) and 6 unprotonated NA HIS donors.
    for entry in record['zinc_coordination']:
        zs, hs = raw_to_out[entry['source_serials'][0]], raw_to_out[entry['source_serials'][1]]
        entry['exported_serials'] = [zs, hs]
        _check(out[zs][77:].strip() == 'Zn' and metadata[zs] == (2, 0)
               and not any(zs in pair for pair in bonds), f'Zn identity/bond mismatch on {entry["conn_id"]}')
        d = math.dist(pi.xyz(out[zs]), pi.xyz(out[hs]))
        _check(hs not in parents.values() and out[hs][77:].strip() == 'NA' and 1.85 < d < 2.20,
               f'Zn donor protonation or type mismatch on {entry["conn_id"]}')

    # 5. Verify polar H--H clearance around ASN B203 and NAG B405.
    b203_b405_hs = [h for h, p in parents.items() if p in combined_heavy]
    _check(all(metadata[h] == (0, 0) for h in b203_b405_hs), 'non-neutral polar H on B203/B405')
    min_local_hh = min(
        math.dist(pi.xyz(out[h]), pi.xyz(out[other]))
        for h in b203_b405_hs for other in parents if other != h
    )
    _check(min_local_hh >= 1.60, f'polar H--H clash at ASN B203 / NAG B405 ({min_local_hh:.4f} A)')

    # 6. Record all source annotated charge differences (ARG, HIS only).
    diffs = []
    for s, raw_line in sorted(retained_raw.items()):
        q = raw_line[78:80].strip()
        if not q:
            continue
        src_q = int(q[::-1])
        out_s = raw_to_out[s]
        mod_q = metadata[out_s][0]
        if src_q != mod_q:
            _check(raw_line[17:20] in ('ARG', 'HIS'),
                   f'unexpected charge conflict at raw serial {s} ({raw_line[12:27].strip()})')
            diffs.append(dict(
                source_serial=s,
                exported_serial=out_s,
                site=raw_line[12:27].strip(),
                source=q,
                model=mod_q,
            ))
    record['charge_differences'] = diffs
