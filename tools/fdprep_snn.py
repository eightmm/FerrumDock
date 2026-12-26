"""Fail-closed isolated pilot for internal SNN-GLY succinimide composites.

Scope (experimental; requires independently pinned header LINK evidence):
- Handles only internal L-3-aminosuccinimide (CCD SNN) followed immediately on
  the same chain by a nitrogen-less GLY (heavy atoms CA, C, O only), where
  SNN N1 acts as the shared tertiary imide nitrogen bonded to GLY CA.
- No-op when no SNN records are present in the input PDB.
- Requires the exact pinned local CCD SNN definition (SHA-256
  a0a3aeff9bbdfd91941a71d1dc848fec3fe43727081a4187ca345efe3cd54691) and CCD
  alternate atom names (C2, C3, N3, O2) corresponding to (C, CA, N, O).
- Polymer linkages around SNN-GLY (prev.C-SNN.N3, SNN internal, SNN.N1-GLY.CA,
  GLY.C-next.N) lack explicit CONECT records in PDB sources such as 7P1F_KFN.
  This pilot documents that absence explicitly and validates every internal
  bond, flank peptide link, trigonal planarity, signed C3 chirality against
  CCD, and absence of competing linkages or unexpected CONECT edges.
- Never synthesizes a GLY N atom, never deletes observed atoms or hydrogens,
  and never relaxes geometry gates for coverage.

Meeko 0.8.0 limitation:
- Stock ResidueChemTemplates.create_from_defaults() defines N-term and C-term
  padders with reactant SMARTS [C:1](=[O:2])[C:3][N:4], which matches twice in
  an SNN-GLY composite (C2(=O2)-C3-N3 and C(=O)-CA-N1) and fails in stock
  meeko_receptor.convert() with multiple padding outcomes. The optional
  padders() helper provides open-valence-restricted padders only for SNN.
"""
from collections import defaultdict
import json
import math
from pathlib import Path

import meeko_offline as pi

POLICY = 'snn-gly-header-links-v1'
PINNED_SNN_SHA256 = 'a0a3aeff9bbdfd91941a71d1dc848fec3fe43727081a4187ca345efe3cd54691'

# CCD SNN atom_id -> alt_atom_id mapping required for heavy atoms.
CCD_SNN_ALT_MAP = {
    'N1': 'N1',
    'C': 'C2',
    'CA': 'C3',
    'N': 'N3',
    'C4': 'C4',
    'C5': 'C5',
    'O': 'O2',
    'O5': 'O5',
}
CCD_SNN_REQUIRED_ALT = frozenset({'C2', 'C3', 'N3', 'O2'})

SNN_HEAVY_ELEMENTS = {
    'N1': 'N', 'C2': 'C', 'C3': 'C', 'N3': 'N',
    'C4': 'C', 'C5': 'C', 'O2': 'O', 'O5': 'O',
}
GLY_HEAVY_ELEMENTS = {'CA': 'C', 'C': 'C', 'O': 'O'}
COMPOSITE_HEAVY_ELEMENTS = {**SNN_HEAVY_ELEMENTS, **GLY_HEAVY_ELEMENTS}

# Observed SNN H aliases -> (template H name, heavy parent).
# HN on N1 is explicitly forbidden because N1 is bonded to GLY CA.
SNN_H_ALIASES = {
    'H': ('HN3', 'N3'),
    'HN3': ('HN3', 'N3'),
    'HN31': ('HN3', 'N3'),
    'H2': ('HN3', 'N3'),
    'HN32': ('HN3', 'N3'),
    'HA': ('H3', 'C3'),
    'H3': ('H3', 'C3'),
    'H41': ('H41', 'C4'),
    'H42': ('H42', 'C4'),
}
GLY_H_PARENTS = {'HA2': 'CA', 'HA3': 'CA'}

STANDARD_FLANK_RESIDUES = frozenset({
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
    'HID', 'HIE', 'HIP', 'CYX',
})

# Physical stereochemical gates (fixed, not tuned for coverage).
PEPTIDE_LINK_RANGE_A = (1.20, 1.55)
IMIDE_CA_LINK_RANGE_A = (1.30, 1.60)
CC_BOND_RANGE_A = (1.35, 1.68)
CN_BOND_RANGE_A = (1.20, 1.60)
CO_DOUBLE_RANGE_A = (1.10, 1.35)
H_BOND_RANGE_A = (0.70, 1.30)
MAX_PLANE_OFFSET_A = 0.20
MIN_CHIRAL_VOLUME_A3 = 0.50
COMPETING_LINK_CUTOFF_A = 2.00
MIN_INTERNAL_NONBONDED_A = 2.00


def edge(a, b):
    return tuple(sorted((a, b)))


EXPECTED_SNN_BONDS = {
    edge('N1', 'C2'): 'single',
    edge('N1', 'C5'): 'single',
    edge('C2', 'C3'): 'single',
    edge('C2', 'O2'): 'double',
    edge('C3', 'N3'): 'single',
    edge('C3', 'C4'): 'single',
    edge('C4', 'C5'): 'single',
    edge('C5', 'O5'): 'double',
}
EXPECTED_COMPOSITE_BONDS = {
    **EXPECTED_SNN_BONDS,
    edge('N1', 'CA'): 'single',
    edge('CA', 'C'): 'single',
    edge('C', 'O'): 'double',
}
EXPECTED_POLAR_H_PARENTS = ('N3',)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v):
    return math.sqrt(_dot(v, v))


def signed_chirality_volume(center, a, b, c):
    """Signed volume ((a - center) x (b - center)) . (c - center) in A^3."""
    return _dot(_cross(_sub(a, center), _sub(b, center)), _sub(c, center))


def plane_offset(point, a, b, c):
    """Perpendicular distance from `point` to the plane defined by (a, b, c)."""
    normal = _cross(_sub(b, a), _sub(c, a))
    mag = _norm(normal)
    if mag < 1e-8:
        raise ValueError('degenerate trigonal plane')
    return abs(_dot(_sub(point, a), normal)) / mag


def _format_atom_name(name):
    if not 1 <= len(name) <= 4:
        raise ValueError(f'internal PDB atom name out of range: {name!r}')
    return f' {name:<3}' if len(name) <= 3 else name


def _parse_conect(line):
    ids = [int(line[k:k + 5]) for k in range(6, len(line.rstrip('\r\n')), 5) if line[k:k + 5].strip()]
    if len(ids) < 2 or any(i <= 0 for i in ids):
        raise ValueError('malformed CONECT record')
    return ids


def _bond_range(a, b, order):
    pair = edge(a, b)
    if pair == edge('N1', 'CA'):
        return IMIDE_CA_LINK_RANGE_A
    elems = tuple(sorted((COMPOSITE_HEAVY_ELEMENTS[a], COMPOSITE_HEAVY_ELEMENTS[b])))
    if elems == ('C', 'O') and order == 'double':
        return CO_DOUBLE_RANGE_A
    if elems == ('C', 'N') and order == 'single':
        return CN_BOND_RANGE_A
    if elems == ('C', 'C') and order == 'single':
        return CC_BOND_RANGE_A
    raise ValueError(f'unexpected composite bond specification: {a}-{b} ({order})')


def ccd_snn(root):
    """Load and verify the exact pinned local CCD SNN definition."""
    if root is None:
        raise ValueError('local CCD directory required for SNN')
    import gemmi

    root = Path(root)
    index_path = root / 'ccd.json'
    cif_path = root / 'ccd' / 'SNN.cif'
    if not index_path.is_file() or not cif_path.is_file():
        raise ValueError('missing local CCD files for SNN')
    entries = json.loads(index_path.read_text(encoding='utf-8'))
    entry = entries.get('SNN')
    if not isinstance(entry, dict) or entry.get('name') != 'SNN':
        raise ValueError('missing or mismatched ccd.json entry for SNN')
    raw = cif_path.read_bytes()
    digest = pi.sha256(raw)
    if digest != PINNED_SNN_SHA256 or entry.get('sha256') != PINNED_SNN_SHA256:
        raise ValueError(
            f'CCD SNN sha256 mismatch: expected {PINNED_SNN_SHA256}, '
            f'got file={digest} index={entry.get("sha256")!r}'
        )

    block = gemmi.cif.read_string(raw).sole_block()
    comp_id = gemmi.cif.as_string(block.find_value('_chem_comp.id') or '')
    if comp_id != 'SNN':
        raise ValueError(f'CCD component id mismatch for SNN: {comp_id!r}')
    comp_charge = gemmi.cif.as_string(block.find_value('_chem_comp.pdbx_formal_charge') or '0')
    if comp_charge not in ('0', '', '?'):
        raise ValueError(f'unexpected formal charge on CCD SNN: {comp_charge!r}')

    def rows(category, columns):
        for row in block.find(f'_chem_comp_{category}.', columns):
            yield [gemmi.cif.as_string(x) for x in row]

    id_to_alt = {}
    heavy, hydrogens = {}, set()
    stereo_by_alt = {}
    model_xyz, ideal_xyz = {}, {}
    for row in rows('atom', [
        'atom_id', 'alt_atom_id', 'type_symbol', 'charge', 'pdbx_stereo_config',
        'model_Cartn_x', 'model_Cartn_y', 'model_Cartn_z',
        'pdbx_model_Cartn_x_ideal', 'pdbx_model_Cartn_y_ideal', 'pdbx_model_Cartn_z_ideal',
    ]):
        atom_id, alt_id, symbol, charge, stereo = row[:5]
        if not atom_id or not alt_id:
            raise ValueError('missing atom_id or alt_atom_id in CCD SNN')
        if atom_id in id_to_alt or alt_id in heavy or alt_id in hydrogens:
            raise ValueError(f'duplicate CCD SNN atom {atom_id!r}/{alt_id!r}')
        if charge not in ('0', '', '?'):
            raise ValueError(f'nonzero CCD SNN atom charge on {atom_id}: {charge!r}')
        elem = symbol.upper()
        id_to_alt[atom_id] = alt_id
        if elem == 'H':
            hydrogens.add(alt_id)
        else:
            heavy[alt_id] = elem
            stereo_by_alt[alt_id] = stereo
            m_pos = tuple(float(v) for v in row[5:8])
            i_pos = tuple(float(v) for v in row[8:11])
            if not (all(map(math.isfinite, m_pos)) and all(map(math.isfinite, i_pos))):
                raise ValueError(f'nonfinite CCD SNN coordinates on {atom_id}')
            model_xyz[alt_id] = m_pos
            ideal_xyz[alt_id] = i_pos

    for atom_id, expected_alt in CCD_SNN_ALT_MAP.items():
        if id_to_alt.get(atom_id) != expected_alt:
            raise ValueError(
                f'CCD SNN alternate atom name mismatch for {atom_id}: '
                f'expected {expected_alt!r}, got {id_to_alt.get(atom_id)!r}'
            )
    if not CCD_SNN_REQUIRED_ALT <= set(heavy):
        raise ValueError('CCD SNN missing required alternate atom names C2, C3, N3, O2')
    if heavy != SNN_HEAVY_ELEMENTS:
        raise ValueError('CCD SNN heavy atoms or elements differ from expected succinimide graph')
    if stereo_by_alt.get('C3') != 'S':
        raise ValueError(f'CCD SNN C3 stereo config must be S, got {stereo_by_alt.get("C3")!r}')

    ideal_chiral = signed_chirality_volume(ideal_xyz['C3'], ideal_xyz['N3'], ideal_xyz['C2'], ideal_xyz['C4'])
    model_chiral = signed_chirality_volume(model_xyz['C3'], model_xyz['N3'], model_xyz['C2'], model_xyz['C4'])
    if (abs(ideal_chiral) < MIN_CHIRAL_VOLUME_A3 or abs(model_chiral) < MIN_CHIRAL_VOLUME_A3
            or ideal_chiral * model_chiral <= 0.0):
        raise ValueError('CCD SNN ideal and model chirality volumes disagree or are degenerate')

    order_map = {'SING': 'single', 'DOUB': 'double', 'TRIP': 'triple'}
    heavy_bonds, h_parent = {}, {}
    for a_id, b_id, order, aromatic in rows('bond', ['atom_id_1', 'atom_id_2', 'value_order', 'pdbx_aromatic_flag']):
        if a_id not in id_to_alt or b_id not in id_to_alt:
            raise ValueError(f'unknown CCD SNN bond atom {a_id!r}-{b_id!r}')
        a, b = id_to_alt[a_id], id_to_alt[b_id]
        kind = 'aromatic' if aromatic == 'Y' else order_map.get(order)
        if kind is None:
            raise ValueError(f'unsupported CCD SNN bond order {a}-{b}: {order!r}')
        if a in heavy and b in heavy:
            e = edge(a, b)
            if e in heavy_bonds:
                raise ValueError(f'duplicate CCD SNN bond {a}-{b}')
            heavy_bonds[e] = kind
        elif (a in heavy) != (b in heavy):
            h_atom, p_atom = (a, b) if a in hydrogens else (b, a)
            if kind != 'single' or h_atom in h_parent:
                raise ValueError(f'invalid CCD SNN hydrogen bond {a}-{b}')
            h_parent[h_atom] = p_atom
        else:
            raise ValueError(f'unexpected H-H bond in CCD SNN: {a}-{b}')

    if heavy_bonds != EXPECTED_SNN_BONDS:
        raise ValueError('CCD SNN heavy bond topology differs from expected succinimide graph')

    return dict(
        name='SNN',
        sha256=digest,
        alt_map=dict(CCD_SNN_ALT_MAP),
        heavy=heavy,
        bonds=heavy_bonds,
        h_parent=h_parent,
        stereo_c3='S',
        ideal_chiral_volume=ideal_chiral,
        model_chiral_volume=model_chiral,
    )


def padders():
    """Open-valence-restricted Meeko 0.8.0 peptide padders for SNN-GLY composites.

    Stock Meeko 0.8.0 N-term and C-term padders use [C:1](=[O:2])[C:3][N:4],
    which matches both C2(=O2)-C3-N3 and C(=O)-CA-N1 inside an SNN-GLY
    composite monomer. Requiring the open valence (h1) on the reacting N or C
    selects only the true terminal link atom.
    """
    from meeko.polymer import ResiduePadder
    return {
        'SNN-N-term': ResiduePadder(
            '[C:1](=[O:2])[C:3][N;h1:4]>>[C:1](=[O:2])[C:3][N:4][C:11](=[O:12])[C:13]',
            '[C:11](=[O:12])[C:13]N',
            auto_blunt=True,
        ),
        'SNN-C-term': ResiduePadder(
            '[C;h1:1](=[O:2])[C:3][N:4]>>[C:11][N:12][C:1](=[O:2])[C:3][N:4]',
            'C(=O)[C:11][N:12]',
            auto_blunt=True,
        ),
    }


def build_template(ccd):
    """Build and independently verify a Meeko 0.8.0 ResidueTemplate for internal SNN-GLY."""
    from rdkit import Chem
    from meeko.polymer import ResidueTemplate

    bond_types = {
        'single': Chem.BondType.SINGLE,
        'double': Chem.BondType.DOUBLE,
        'triple': Chem.BondType.TRIPLE,
        'aromatic': Chem.BondType.AROMATIC,
    }
    rdkit_orders = {v: k for k, v in bond_types.items()}

    rw = Chem.RWMol()
    idx = {}
    for name, elem in COMPOSITE_HEAVY_ELEMENTS.items():
        idx[name] = rw.AddAtom(Chem.Atom(elem))
    expected_bonds = {**ccd['bonds'], edge('N1', 'CA'): 'single', edge('CA', 'C'): 'single', edge('C', 'O'): 'double'}
    if expected_bonds != EXPECTED_COMPOSITE_BONDS:
        raise ValueError('CCD SNN bonds do not match expected SNN-GLY composite graph')
    for (a, b), order in sorted(expected_bonds.items()):
        rw.AddBond(idx[a], idx[b], bond_types[order])

    # Explicit hydrogens on internal SNN-GLY:
    # - N3 has 1 amide H (HN3) and 1 open valence for N-term peptide bond to prev.C.
    # - N1 is tertiary imide bonded to C2, C5, GLY.CA (0 hydrogens).
    # - C3 has H3; C4 has H41, H42; GLY CA has HA2, HA3.
    # - GLY C has 1 open valence for C-term peptide bond to next.N.
    for parent, hname in (
        ('N3', 'HN3'),
        ('C3', 'H3'),
        ('C4', 'H41'),
        ('C4', 'H42'),
        ('CA', 'HA2'),
        ('CA', 'HA3'),
    ):
        hi = rw.AddAtom(Chem.Atom('H'))
        idx[hname] = hi
        rw.AddBond(idx[parent], hi, Chem.BondType.SINGLE)

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    implicit = {a.GetIdx() for a in mol.GetAtoms() if a.GetNumImplicitHs() > 0}
    if implicit != {idx['N3'], idx['C']}:
        raise ValueError('constructed SNN-GLY template has unexpected open valences')

    smiles = Chem.MolToSmiles(mol)
    order = [int(x) for x in mol.GetProp('_smilesAtomOutputOrder').strip('[],').split(',') if x]
    if len(order) != mol.GetNumAtoms():
        raise ValueError('SMILES atom output order length mismatch')
    names_by_old = {v: k for k, v in idx.items()}
    ordered_names = [names_by_old[old] for old in order]
    inv = {old: new for new, old in enumerate(order)}
    link_labels = {inv[idx['N3']]: 'SNN-N-term', inv[idx['C']]: 'SNN-C-term'}

    tpl = ResidueTemplate(smiles, link_labels, ordered_names)

    actual_heavy = {
        ordered_names[a.GetIdx()]: a.GetSymbol()
        for a in tpl.mol.GetAtoms() if a.GetAtomicNum() != 1
    }
    actual_bonds = {}
    for bond in tpl.mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetAtomicNum() != 1 and b.GetAtomicNum() != 1:
            actual_bonds[edge(ordered_names[a.GetIdx()], ordered_names[b.GetIdx()])] = rdkit_orders[bond.GetBondType()]
    actual_polar_h = []
    for atom in tpl.mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            (nbr,) = atom.GetNeighbors()
            if nbr.GetSymbol() in ('N', 'O'):
                actual_polar_h.append(ordered_names[nbr.GetIdx()])

    if (actual_heavy != COMPOSITE_HEAVY_ELEMENTS
            or actual_bonds != EXPECTED_COMPOSITE_BONDS
            or sorted(actual_polar_h) != list(EXPECTED_POLAR_H_PARENTS)):
        raise ValueError('constructed SNN-GLY ResidueTemplate disagrees with verified CCD heavy/polar-H graph')

    return tpl, dict(COMPOSITE_HEAVY_ELEMENTS), dict(EXPECTED_COMPOSITE_BONDS), list(EXPECTED_POLAR_H_PARENTS)


def _next_template_code(used_resnames):
    for i in range(1, 100):
        code = f'S{i:02d}'
        if code not in used_resnames:
            used_resnames.add(code)
            return code
    raise ValueError('exhausted synthetic SNN-GLY template residue codes')


def _parse_site_id(site):
    resname = site[:3].strip()
    chain = site[4]
    resseq = int(site[5:9])
    icode = site[9]
    return resname, chain, resseq, icode


def verify_links(header, entry, digest, decisions):
    """Match all SNN LINK endpoints and identity symmetry, never coordinates."""
    if len(header) > 2_000_000 or pi.sha256(header) != digest:
        raise ValueError('SNN header SHA-256 or length mismatch')
    lines = header.decode('ascii').splitlines()
    if (not lines or not lines[0].startswith('HEADER') or len(entry) != 4
            or not entry.isalnum() or lines[0][62:66] != entry
            or any(l.startswith(('ATOM  ', 'HETATM', 'MODEL ', 'HEADER')) for l in lines[1:])):
        raise ValueError('expected a matching coordinate-free PDB header')
    expected = {}
    for d in decisions:
        prev = d['prev_flank']
        expected[edge((prev['site'], 'C'), (d['snn'], 'N'))] = prev['distance_A']
        expected[edge((d['snn'], 'N1'), (d['gly'], 'CA'))] = d['imide_link']['distance_A']
    if not decisions or len(expected) != 2 * len(decisions):
        raise ValueError('missing or duplicate SNN sites')
    for l in lines:
        if not l.startswith('LINK  ') or 'SNN' not in (l[17:20], l[47:50]):
            continue
        if (len(l) < 78 or l[16] != ' ' or l[46] != ' '
                or l[59:65].strip() != '1555' or l[66:72].strip() != '1555'):
            raise ValueError('alternate or symmetry-related SNN linkage')
        pair = edge((l[17:27], l[12:16].strip()), (l[47:57], l[42:46].strip()))
        length = float(l[73:78])
        if pair not in expected or not math.isfinite(length) or abs(length - expected.pop(pair)) > 0.01:
            raise ValueError('unexpected SNN LINK endpoints or distance')
    if expected:
        raise ValueError('missing SNN LINK evidence')
    for d in decisions:
        d.update(header_entry=entry, header_sha256=digest, polymer_links_source='pinned-LINK-and-geometry')


def assemble(data: bytes, root: Path, evidence):
    """Build a Meeko-only combined-monomer view for internal SNN-GLY succinimide sites.

    No-op returning (data, {}, []) when no SNN records are present.
    The original PDB remains authoritative: no synthetic GLY N is created, no
    observed atoms or hydrogens are dropped, and uncertain geometry is rejected.
    """
    text = data.decode('ascii')
    lines = text.splitlines(True)
    if not any(line.startswith(('ATOM  ', 'HETATM')) and line[17:20].strip() == 'SNN' for line in lines):
        return data, {}, []

    sites = defaultdict(dict)
    site_lines = defaultdict(list)
    reskey_to_site = {}
    site_order = []
    records = {}
    links = set()
    used_resnames = set()
    ter_lines = set()

    for lineno, line in enumerate(lines, 1):
        if not line.rstrip('\r\n').isprintable():
            raise ValueError(f'control character on PDB line {lineno}')
        if line.startswith(('MODEL ', 'ENDMDL')):
            raise ValueError('select a single PDB model before SNN-GLY assembly')
        if line.startswith(('LINK  ', 'MODRES', 'ANISOU', 'SSBOND')):
            raise ValueError('extra linkage metadata requires review')
        if line.startswith('TER'):
            if line.strip() == 'TER':
                ter_lines.add(lineno)
            continue
        if line.startswith('CONECT'):
            ids = _parse_conect(line)
            links.update(edge(ids[0], other) for other in ids[1:])
            continue
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        if len(line.rstrip('\r\n')) < 78 or line[11] != ' ':
            raise ValueError(f'invalid PDB columns on line {lineno}')
        serial = int(line[6:11])
        atom_name = line[12:16].strip()
        site = line[17:27]
        resname = line[17:20].strip()
        elem = line[76:78].strip().upper()
        pos = pi.xyz(line)
        if (serial <= 0 or serial in records or not atom_name or atom_name in sites.get(site, ())
                or line[16] != ' ' or not elem.isalpha() or elem in ('D', 'T')
                or not all(map(math.isfinite, pos))):
            raise ValueError(f'ambiguous PDB atom, altloc, isotope, or serial on line {lineno}')
        if site not in sites:
            site_order.append(site)
        reskey = line[21:27]
        if reskey in reskey_to_site and reskey_to_site[reskey] != site:
            raise ValueError(f'ambiguous residue name at {reskey!r}')
        reskey_to_site[reskey] = site
        sites[site][atom_name] = serial
        site_lines[site].append(lineno)
        records[serial] = line
        used_resnames.add(resname)

    snn_indices = [i for i, site in enumerate(site_order) if site[:3].strip() == 'SNN']
    if not snn_indices:
        return data, {}, []

    ccd = ccd_snn(root)
    code = _next_template_code(used_resnames)
    tpl, exp_heavy, exp_bonds, exp_polar_h = build_template(ccd)
    templates = {code: tpl}

    adj = defaultdict(set)
    for a, b in links:
        if a in records and b in records:
            adj[a].add(b)
            adj[b].add(a)

    all_heavy_records = [
        (s, line[17:27], line[12:16].strip(), pi.xyz(line))
        for s, line in records.items()
        if line[76:78].strip().upper() != 'H'
    ]

    decisions = []
    replace_site = {}
    h_renames = {}
    used_gly_sites = set()

    for pos_idx in snn_indices:
        snn_site = site_order[pos_idx]
        snn_res, snn_chain, snn_num, snn_icode = _parse_site_id(snn_site)
        if snn_icode != ' ':
            raise ValueError(f'{snn_site}: insertion codes are unsupported for SNN-GLY pilot')
        if pos_idx == 0 or pos_idx + 2 >= len(site_order):
            raise ValueError(f'{snn_site}: SNN-GLY must be strictly internal with preceding and following flanks')

        prev_site = site_order[pos_idx - 1]
        gly_site = site_order[pos_idx + 1]
        next_site = site_order[pos_idx + 2]
        if gly_site in used_gly_sites:
            raise ValueError(f'{gly_site}: duplicate SNN-GLY assignment')
        used_gly_sites.add(gly_site)

        prev_res, prev_chain, prev_num, prev_icode = _parse_site_id(prev_site)
        gly_res, gly_chain, gly_num, gly_icode = _parse_site_id(gly_site)
        next_res, next_chain, next_num, next_icode = _parse_site_id(next_site)

        if (prev_chain != snn_chain or prev_num != snn_num - 1 or prev_icode != ' '
                or prev_res not in STANDARD_FLANK_RESIDUES):
            raise ValueError(f'{snn_site}: invalid preceding same-chain flank {prev_site!r}')
        if gly_res != 'GLY' or gly_chain != snn_chain or gly_num != snn_num + 1 or gly_icode != ' ':
            raise ValueError(f'{snn_site}: expected consecutive same-chain GLY, got {gly_site!r}')
        if (next_chain != snn_chain or next_num != gly_num + 1 or next_icode != ' '
                or next_res not in STANDARD_FLANK_RESIDUES):
            raise ValueError(f'{snn_site}: invalid following same-chain flank {next_site!r}')

        # Verify record contiguity. PDB writers may emit a bare TER before nonstandard SNN
        # (observed in 7P1F_KFN between ASP127 and SNN128), but no TER is permitted inside
        # SNN-GLY or between GLY and next flank.
        for label, s_key in (('SNN', snn_site), ('GLY', gly_site), ('prev', prev_site), ('next', next_site)):
            idxs = site_lines[s_key]
            if idxs != list(range(idxs[0], idxs[-1] + 1)):
                raise ValueError(f'{s_key}: non-contiguous {label} residue records')

        between_prev_snn = list(range(site_lines[prev_site][-1] + 1, site_lines[snn_site][0]))
        if between_prev_snn and not (len(between_prev_snn) == 1 and between_prev_snn[0] in ter_lines):
            raise ValueError(f'{snn_site}: unexpected records between {prev_site!r} and {snn_site!r}')
        preceding_ter = bool(between_prev_snn)

        if site_lines[gly_site][0] != site_lines[snn_site][-1] + 1:
            raise ValueError(f'{snn_site}: non-adjacent SNN and GLY records')
        if site_lines[next_site][0] != site_lines[gly_site][-1] + 1:
            raise ValueError(f'{gly_site}: non-adjacent GLY and following flank records')

        # Validate SNN atoms (exact heavy set using CCD alt names, no HN on N1, at most one amide H on N3).
        snn_heavy, snn_h = {}, {}
        for atom_name, serial in sites[snn_site].items():
            line = records[serial]
            elem = line[76:78].strip().upper()
            occ = float(line[54:60])
            if not line.startswith('ATOM  ') or line[78:80].strip() or not 0.0 < occ <= 1.0:
                raise ValueError(f'{snn_site}: invalid record type, charge, or occupancy on {atom_name}')
            if elem == 'H':
                snn_h[atom_name] = serial
            else:
                snn_heavy[atom_name] = serial

        if set(snn_heavy) != set(SNN_HEAVY_ELEMENTS):
            raise ValueError(f'{snn_site}: SNN heavy atoms must match CCD alternate names {sorted(SNN_HEAVY_ELEMENTS)}')
        for atom_name, serial in snn_heavy.items():
            if records[serial][76:78].strip().upper() != SNN_HEAVY_ELEMENTS[atom_name]:
                raise ValueError(f'{snn_site}: element mismatch on {atom_name}')

        seen_snn_tpl_h = {}
        for h_name, h_serial in snn_h.items():
            if h_name == 'HN':
                raise ValueError(f'{snn_site}: unexpected imide hydrogen HN on shared N1')
            if h_name not in SNN_H_ALIASES:
                raise ValueError(f'{snn_site}: unexpected SNN hydrogen {h_name}')
            tpl_h, parent_name = SNN_H_ALIASES[h_name]
            if tpl_h in seen_snn_tpl_h:
                raise ValueError(f'{snn_site}: excess hydrogen on SNN {parent_name} ({seen_snn_tpl_h[tpl_h]}, {h_name})')
            seen_snn_tpl_h[tpl_h] = h_name
            h_dist = math.dist(pi.xyz(records[h_serial]), pi.xyz(records[snn_heavy[parent_name]]))
            if not H_BOND_RANGE_A[0] <= h_dist <= H_BOND_RANGE_A[1]:
                raise ValueError(f'{snn_site}: unexpected H bond length {h_dist:.3f} A for {h_name}')
            h_renames[h_serial] = tpl_h

        # Validate GLY atoms (exact heavy set CA, C, O; no N atom; no amide H).
        gly_heavy, gly_h = {}, {}
        for atom_name, serial in sites[gly_site].items():
            line = records[serial]
            elem = line[76:78].strip().upper()
            occ = float(line[54:60])
            if not line.startswith('ATOM  ') or line[78:80].strip() or not 0.0 < occ <= 1.0:
                raise ValueError(f'{gly_site}: invalid record type, charge, or occupancy on {atom_name}')
            if elem == 'H':
                gly_h[atom_name] = serial
            else:
                gly_heavy[atom_name] = serial

        if 'N' in gly_heavy:
            raise ValueError(f'{gly_site}: GLY already contains N; not a shared-N1 SNN-GLY succinimide')
        if set(gly_heavy) != set(GLY_HEAVY_ELEMENTS):
            raise ValueError(f'{gly_site}: GLY heavy atoms must be exactly CA, C, O')
        for atom_name, serial in gly_heavy.items():
            if records[serial][76:78].strip().upper() != GLY_HEAVY_ELEMENTS[atom_name]:
                raise ValueError(f'{gly_site}: element mismatch on {atom_name}')

        for h_name, h_serial in gly_h.items():
            if h_name not in GLY_H_PARENTS:
                raise ValueError(f'{gly_site}: unexpected GLY hydrogen {h_name}')
            parent_name = GLY_H_PARENTS[h_name]
            h_dist = math.dist(pi.xyz(records[h_serial]), pi.xyz(records[gly_heavy[parent_name]]))
            if not H_BOND_RANGE_A[0] <= h_dist <= H_BOND_RANGE_A[1]:
                raise ValueError(f'{gly_site}: unexpected H bond length {h_dist:.3f} A for {h_name}')

        # Validate internal flanks (prev.C and next.N).
        prev_amap = sites[prev_site]
        next_amap = sites[next_site]
        if 'OXT' in prev_amap or not {'CA', 'C', 'O'} <= set(prev_amap):
            raise ValueError(f'{prev_site}: preceding flank lacks internal backbone CA/C/O or is C-terminal')
        if not {'N', 'CA', 'C'} <= set(next_amap):
            raise ValueError(f'{next_site}: following flank lacks backbone N/CA/C')
        prev_c_serial = prev_amap['C']
        next_n_serial = next_amap['N']
        for flank_site, flank_serial, expected_elem in (
            (prev_site, prev_c_serial, 'C'),
            (next_site, next_n_serial, 'N'),
        ):
            fline = records[flank_serial]
            occ = float(fline[54:60])
            if (not fline.startswith('ATOM  ') or fline[76:78].strip().upper() != expected_elem
                    or fline[78:80].strip() or not 0.0 < occ <= 1.0):
                raise ValueError(f'{flank_site}: invalid flank link atom')

        # Assemble combined heavy serial map and verify distinct coordinates.
        serials = {**snn_heavy, **gly_heavy}
        if set(serials) != set(exp_heavy):
            raise ValueError(f'{snn_site}: assembled heavy atom map differs from template')
        coords = {name: pi.xyz(records[s]) for name, s in serials.items()}
        if len(set(coords.values())) != len(coords):
            raise ValueError(f'{snn_site}: coincident heavy atom coordinates')

        # Check CONECT records touching SNN or GLY: polymer links are normally absent from
        # CONECT, but any present CONECT must be a subset of the exact expected covalent graph.
        composite_serials = set(sites[snn_site].values()) | set(sites[gly_site].values())
        allowed_conect = {edge(serials[a], serials[b]) for a, b in exp_bonds}
        allowed_conect.add(edge(prev_c_serial, serials['N3']))
        allowed_conect.add(edge(serials['C'], next_n_serial))
        for h_name, h_serial in snn_h.items():
            allowed_conect.add(edge(h_serial, snn_heavy[SNN_H_ALIASES[h_name][1]]))
        for h_name, h_serial in gly_h.items():
            allowed_conect.add(edge(h_serial, gly_heavy[GLY_H_PARENTS[h_name]]))

        conect_edges = set()
        for a, b in links:
            if a in composite_serials or b in composite_serials:
                if a not in records or b not in records:
                    raise ValueError(f'{snn_site}: unresolved CONECT partner ({a}, {b})')
                if edge(a, b) not in allowed_conect:
                    raise ValueError(f'{snn_site}: unexpected or competing CONECT edge ({a}, {b})')
                conect_edges.add(edge(a, b))

        # Validate all internal bond lengths.
        internal_lengths = {}
        for (a, b), order in sorted(exp_bonds.items()):
            dist = math.dist(coords[a], coords[b])
            lo, hi = _bond_range(a, b, order)
            if not lo <= dist <= hi:
                raise ValueError(
                    f'{snn_site}: internal bond {a}-{b} ({order}) length {dist:.4f} A '
                    f'outside [{lo:.2f}, {hi:.2f}] A'
                )
            internal_lengths[f'{a}-{b}'] = dist

        # Validate internal non-bonded heavy separations.
        heavy_names = sorted(coords)
        for i, a in enumerate(heavy_names):
            for b in heavy_names[i + 1:]:
                if edge(a, b) in exp_bonds:
                    continue
                nb_dist = math.dist(coords[a], coords[b])
                if nb_dist < MIN_INTERNAL_NONBONDED_A:
                    raise ValueError(
                        f'{snn_site}: internal non-bonded heavy clash {a}-{b} ({nb_dist:.4f} A)'
                    )

        # Validate flank peptide link distances.
        prev_c_pos = pi.xyz(records[prev_c_serial])
        next_n_pos = pi.xyz(records[next_n_serial])
        prev_dist = math.dist(prev_c_pos, coords['N3'])
        next_dist = math.dist(coords['C'], next_n_pos)
        if not PEPTIDE_LINK_RANGE_A[0] <= prev_dist <= PEPTIDE_LINK_RANGE_A[1]:
            raise ValueError(
                f'{snn_site}: preceding peptide link {prev_site}:C-N3 length {prev_dist:.4f} A '
                f'outside {PEPTIDE_LINK_RANGE_A}'
            )
        if not PEPTIDE_LINK_RANGE_A[0] <= next_dist <= PEPTIDE_LINK_RANGE_A[1]:
            raise ValueError(
                f'{gly_site}: following peptide link C-{next_site}:N length {next_dist:.4f} A '
                f'outside {PEPTIDE_LINK_RANGE_A}'
            )

        # Validate trigonal planarity at shared imide N1, C2, C5, and GLY C.
        planarity = {
            'N1': plane_offset(coords['N1'], coords['C2'], coords['C5'], coords['CA']),
            'C2': plane_offset(coords['C2'], coords['C3'], coords['O2'], coords['N1']),
            'C5': plane_offset(coords['C5'], coords['C4'], coords['O5'], coords['N1']),
            'C': plane_offset(coords['C'], coords['CA'], coords['O'], next_n_pos),
        }
        for center_name, offset in planarity.items():
            if offset > MAX_PLANE_OFFSET_A:
                raise ValueError(
                    f'{snn_site}: trigonal center {center_name} out-of-plane offset '
                    f'{offset:.4f} A exceeds {MAX_PLANE_OFFSET_A:.2f} A'
                )

        # Validate signed C3 chirality against pinned CCD SNN.
        obs_chiral = signed_chirality_volume(coords['C3'], coords['N3'], coords['C2'], coords['C4'])
        if abs(obs_chiral) < MIN_CHIRAL_VOLUME_A3 or obs_chiral * ccd['ideal_chiral_volume'] <= 0.0:
            raise ValueError(
                f'{snn_site}: C3 signed chirality {obs_chiral:.4f} A^3 disagrees with '
                f'CCD SNN (S, ideal={ccd["ideal_chiral_volume"]:.4f} A^3)'
            )

        # Reject any competing external heavy-atom linkage within COMPETING_LINK_CUTOFF_A.
        allowed_external_pairs = {
            (serials['N3'], prev_c_serial),
            (serials['C'], next_n_serial),
        }
        for comp_name, comp_serial in serials.items():
            comp_pos = coords[comp_name]
            for ext_serial, ext_site, ext_name, ext_pos in all_heavy_records:
                if ext_site in (snn_site, gly_site):
                    continue
                if (comp_serial, ext_serial) in allowed_external_pairs:
                    continue
                ext_dist = math.dist(comp_pos, ext_pos)
                if ext_dist < COMPETING_LINK_CUTOFF_A:
                    raise ValueError(
                        f'{snn_site}: competing external heavy contact '
                        f'{comp_name} ({comp_serial}) -- {ext_site}:{ext_name} ({ext_serial}) '
                        f'at {ext_dist:.4f} A'
                    )

        original_atoms = {
            **{n: [snn_site, n, s] for n, s in snn_heavy.items()},
            **{n: [gly_site, n, s] for n, s in gly_heavy.items()},
        }
        replace_site[snn_site] = code + snn_site[3:]
        replace_site[gly_site] = code + snn_site[3:]

        decisions.append(dict(
            policy=POLICY,
            template=code,
            snn=snn_site,
            gly=gly_site,
            prev_flank=dict(site=prev_site, atom='C', c_serial=prev_c_serial, distance_A=prev_dist),
            next_flank=dict(site=next_site, atom='N', n_serial=next_n_serial, distance_A=next_dist),
            imide_link=dict(from_atom='N1', to_atom='CA', distance_A=internal_lengths['CA-N1']),
            preceding_ter=preceding_ter,
            polymer_links_source='geometry-validated-no-conect' if not conect_edges else 'geometry-and-conect-validated',
            conect_edges_present=len(conect_edges),
            internal_bond_lengths_A=internal_lengths,
            planarity_offsets_A=planarity,
            chirality=dict(
                center='C3',
                neighbors=['N3', 'C2', 'C4'],
                observed_volume_A3=obs_chiral,
                ccd_ideal_volume_A3=ccd['ideal_chiral_volume'],
                ccd_model_volume_A3=ccd['model_chiral_volume'],
                ccd_stereo_config=ccd['stereo_c3'],
            ),
            serials=serials,
            original_atoms=original_atoms,
            coordinates={n: list(p) for n, p in coords.items()},
            expected_bonds=[[a, b, order] for (a, b), order in sorted(exp_bonds.items())],
            polar_h_parents=list(exp_polar_h),
            ccd={'SNN': ccd['sha256']},
            ccd_alt_map=dict(ccd['alt_map']),
        ))

    result = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            site = line[17:27]
            if site in replace_site:
                serial = int(line[6:11])
                atom_field = _format_atom_name(h_renames[serial]) if serial in h_renames else line[12:16]
                result.append('ATOM  ' + line[6:12] + atom_field + ' ' + replace_site[site] + line[27:])
                continue
        result.append(line)

    entry, digest, filename = evidence
    with Path(filename).open('rb') as f:
        verify_links(f.read(2_000_001), entry, digest, decisions)
    return ''.join(result).encode('ascii'), templates, decisions


def validate(decisions, serial_map, bonds, metadata, parents):
    """Verify exported heavy graph, exact peptide flank neighbors, charges, and polar H parent counts."""
    if not decisions:
        raise ValueError('no SNN-GLY decisions to validate')
    seen_global = set()
    for decision in decisions:
        label = f'{decision["snn"]}+{decision["gly"]}'
        ids = {}
        seen_out = set()
        for name, orig_serial in decision['serials'].items():
            if orig_serial not in serial_map:
                raise ValueError(f'{label}: missing exported serial for {name} ({orig_serial})')
            out_serial = serial_map[orig_serial]
            if out_serial in seen_out or out_serial in seen_global:
                raise ValueError(f'{label}: duplicate exported serial {out_serial}')
            seen_out.add(out_serial)
            seen_global.add(out_serial)
            ids[name] = out_serial

        if set(ids) != set(COMPOSITE_HEAVY_ELEMENTS):
            raise ValueError(f'{label}: exported heavy atom set differs from SNN-GLY composite')

        prev_orig = decision['prev_flank']['c_serial']
        next_orig = decision['next_flank']['n_serial']
        if prev_orig not in serial_map or next_orig not in serial_map:
            raise ValueError(f'{label}: missing exported serial for peptide flank atom')
        prev_c_out = serial_map[prev_orig]
        next_n_out = serial_map[next_orig]

        heavy = set(ids.values())
        if prev_c_out in heavy or next_n_out in heavy or prev_c_out == next_n_out:
            raise ValueError(f'{label}: invalid exported peptide flank serials')

        # 1. Exact internal heavy bond graph (bond orders and non-rotatable).
        expected_internal = {edge(ids[a], ids[b]): (order, False) for a, b, order in decision['expected_bonds']}
        observed_internal = {k: v for k, v in bonds.items() if set(k) <= heavy}
        if expected_internal != observed_internal:
            raise ValueError(
                f'{label}: SNN-GLY heavy bond mismatch: '
                f'{set(expected_internal.items()) ^ set(observed_internal.items())}'
            )

        # 2. Exact external heavy neighbors: only prev.C-N3 and C-next.N (both single, non-rotatable).
        external_heavy = {}
        for (a, b), value in bonds.items():
            if (a in heavy) != (b in heavy) and a not in parents and b not in parents:
                external_heavy[edge(a, b)] = value
        expected_external = {
            edge(ids['N3'], prev_c_out): ('single', False),
            edge(ids['C'], next_n_out): ('single', False),
        }
        if external_heavy != expected_external:
            raise ValueError(
                f'{label}: unexpected external heavy neighbors: '
                f'expected {expected_external}, got {external_heavy}'
            )

        # 3. Exact formal charge (0) and isotope (0) on all 11 composite heavy atoms.
        for name, out_serial in ids.items():
            if out_serial not in metadata or metadata[out_serial] != (0, 0):
                raise ValueError(f'{label}: unexpected charge or isotope on {name}: {metadata.get(out_serial)}')

        # 4. Exact polar hydrogen parent counts (N3: 1, all others including N1: 0).
        parent_counts = defaultdict(int)
        for h_serial, p_serial in parents.items():
            if p_serial not in heavy:
                continue
            if bonds.get(edge(h_serial, p_serial)) != ('single', False):
                raise ValueError(f'{label}: missing or non-single polar H bond {h_serial}-{p_serial}')
            h_degree = sum(1 for a, b in bonds if a == h_serial or b == h_serial)
            if h_degree != 1:
                raise ValueError(f'{label}: polar H {h_serial} has unexpected bond degree {h_degree}')
            if metadata.get(h_serial) != (0, 0):
                raise ValueError(f'{label}: unexpected charge or isotope on polar H {h_serial}')
            parent_counts[p_serial] += 1

        expected_counts = defaultdict(int)
        for p_name in decision['polar_h_parents']:
            expected_counts[ids[p_name]] += 1
        if dict(parent_counts) != dict(expected_counts):
            raise ValueError(
                f'{label}: unexpected polar H parent counts: '
                f'expected {dict(expected_counts)}, got {dict(parent_counts)}'
            )

        decision['output_serials'] = ids
        decision['output_flanks'] = {'prev_c': prev_c_out, 'next_n': next_n_out}
