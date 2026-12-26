"""Fail-closed exact graph adapter for explicit Asn-NAG(-BMA/FUC/NAG) glycans.

Constructs Meeko 0.8.0 combined-monomer ResidueTemplate entries from verified
local CCD definitions. Never deletes hydrogens, omits atoms, or infers links
from distances.
"""
from collections import defaultdict
import json
import math
from pathlib import Path

import meeko_offline as pi

POLICY = 'asn-glycan-exact-v1'
SUGARS = frozenset({'NAG', 'BMA', 'FUC'})
SUGAR_PREFIXES = '123456789'
LINK_RANGE_A = (1.20, 1.65)
H_BOND_RANGE_A = (0.70, 1.30)

ASN_ELEMENTS = {
    'N': 'N', 'CA': 'C', 'C': 'C', 'O': 'O',
    'CB': 'C', 'CG': 'C', 'OD1': 'O', 'ND2': 'N',
}
ASN_HEAVY = frozenset(ASN_ELEMENTS)
ASN_H_PARENTS = {
    'H': 'N', 'HA': 'CA', 'HB2': 'CB', 'HB3': 'CB',
    'HD21': 'ND2', 'HD22': 'ND2',
}


def edge(a, b):
    return tuple(sorted((a, b)))


ASN_BONDS = {
    edge('C', 'O'): 'double',
    edge('C', 'CA'): 'single',
    edge('CA', 'N'): 'single',
    edge('CA', 'CB'): 'single',
    edge('CB', 'CG'): 'single',
    edge('CG', 'OD1'): 'double',
    edge('CG', 'ND2'): 'single',
}


def _format_atom_name(name):
    if not 1 <= len(name) <= 4:
        raise ValueError(f'internal PDB atom name out of range: {name!r}')
    return f' {name:<3}' if len(name) <= 3 else name


def _parse_conect(line):
    ids = [int(line[k:k + 5]) for k in range(6, len(line.rstrip('\r\n')), 5) if line[k:k + 5].strip()]
    if len(ids) < 2 or any(i <= 0 for i in ids):
        raise ValueError('malformed CONECT record')
    return ids


def ccd_sugar(root, name):
    """Load and verify a linked-ready sugar heavy/H graph from checked local CCD."""
    if name not in SUGARS:
        raise ValueError(f'unsupported glycan component: {name}')
    if root is None:
        raise ValueError(f'local CCD directory required for {name}')
    import gemmi

    root = Path(root)
    index_path = root / 'ccd.json'
    cif_path = root / 'ccd' / f'{name}.cif'
    if not index_path.is_file() or not cif_path.is_file():
        raise ValueError(f'missing local CCD files for {name}')
    entries = json.loads(index_path.read_text(encoding='utf-8'))
    entry = entries.get(name)
    if not isinstance(entry, dict) or entry.get('name') != name:
        raise ValueError(f'missing or mismatched ccd.json entry for {name}')
    raw = cif_path.read_bytes()
    digest = pi.sha256(raw)
    if entry.get('sha256') != digest:
        raise ValueError(f'CCD sha256 mismatch for {name}')

    block = gemmi.cif.read_string(raw).sole_block()
    comp_id = gemmi.cif.as_string(block.find_value('_chem_comp.id') or '')
    if comp_id != name:
        raise ValueError(f'CCD component id mismatch for {name}: {comp_id!r}')
    comp_charge = gemmi.cif.as_string(block.find_value('_chem_comp.pdbx_formal_charge') or '0')
    if comp_charge not in ('0', '', '?'):
        raise ValueError(f'unexpected formal charge on CCD {name}: {comp_charge!r}')

    def rows(category, columns):
        for row in block.find(f'_chem_comp_{category}.', columns):
            yield [gemmi.cif.as_string(x) for x in row]

    heavy, hydrogens = {}, set()
    for atom_id, symbol, charge in rows('atom', ['atom_id', 'type_symbol', 'charge']):
        if not atom_id or len(atom_id) > 3:
            raise ValueError(f'unsupported CCD atom name {name}:{atom_id!r}')
        if atom_id in heavy or atom_id in hydrogens:
            raise ValueError(f'duplicate CCD atom {name}:{atom_id}')
        if charge not in ('0', '', '?'):
            raise ValueError(f'nonzero CCD atom charge on {name}:{atom_id}: {charge!r}')
        elem = symbol.upper()
        if elem == 'H':
            hydrogens.add(atom_id)
        else:
            heavy[atom_id] = elem

    order_map = {'SING': 'single', 'DOUB': 'double', 'TRIP': 'triple'}
    heavy_bonds, h_parent = {}, {}
    for a, b, order, aromatic in rows('bond', ['atom_id_1', 'atom_id_2', 'value_order', 'pdbx_aromatic_flag']):
        if a not in heavy and a not in hydrogens:
            raise ValueError(f'unknown CCD bond atom {name}:{a}')
        if b not in heavy and b not in hydrogens:
            raise ValueError(f'unknown CCD bond atom {name}:{b}')
        kind = 'aromatic' if aromatic == 'Y' else order_map.get(order)
        if kind is None:
            raise ValueError(f'unsupported CCD bond order {name}:{a}-{b} {order!r}')
        if a in heavy and b in heavy:
            e = edge(a, b)
            if e in heavy_bonds:
                raise ValueError(f'duplicate CCD bond {name}:{a}-{b}')
            heavy_bonds[e] = kind
        elif (a in heavy) != (b in heavy):
            h_atom, p_atom = (a, b) if a in hydrogens else (b, a)
            if kind != 'single' or h_atom in h_parent:
                raise ValueError(f'invalid CCD hydrogen bond {name}:{a}-{b}')
            h_parent[h_atom] = p_atom
        else:
            raise ValueError(f'unexpected H-H bond in CCD {name}:{a}-{b}')

    if heavy.get('C1') != 'C' or heavy.get('O1') != 'O':
        raise ValueError(f'CCD {name} lacks C1/O1 anomeric pair')
    o1_neighbors = [b if a == 'O1' else a for a, b in heavy_bonds if 'O1' in (a, b)]
    if o1_neighbors != ['C1'] or heavy_bonds[edge('C1', 'O1')] != 'single':
        raise ValueError(f'CCD {name} O1 is not a single-bonded leaving hydroxyl on C1')

    linked_heavy = {k: v for k, v in heavy.items() if k != 'O1'}
    linked_bonds = {k: v for k, v in heavy_bonds.items() if 'O1' not in k}
    linked_h_parent = {h: p for h, p in h_parent.items() if p != 'O1'}

    o_hs = defaultdict(list)
    for h, p in linked_h_parent.items():
        if linked_heavy[p] == 'O':
            o_hs[p].append(h)
    hydroxyls = {o: hs[0] for o, hs in o_hs.items() if len(hs) == 1}
    if not hydroxyls:
        raise ValueError(f'CCD {name} has no hydroxyl linkage oxygens')

    return dict(
        name=name,
        sha256=digest,
        heavy=linked_heavy,
        bonds=linked_bonds,
        h_parent=linked_h_parent,
        hydroxyls=hydroxyls,
    )


def _flatten_tree(tree_spec, parent_atom='ND2', out=None):
    """Deterministic pre-order flattening of a canonical glycan tree spec."""
    if out is None:
        out = []
    idx = len(out)
    if idx >= len(SUGAR_PREFIXES):
        raise ValueError(f'glycan tree exceeds maximum supported depth/size ({len(SUGAR_PREFIXES)})')
    prefix = SUGAR_PREFIXES[idx]
    resname, children = tree_spec
    linked_oxygens = tuple(o_name for o_name, _ in children)
    out.append((prefix, resname, parent_atom, linked_oxygens))
    for o_name, child_spec in children:
        _flatten_tree(child_spec, f'{prefix}{o_name}', out)
    return out


def build_template(tree_spec, ccd_map):
    """Build and independently verify a Meeko 0.8.0 ResidueTemplate for an Asn-glycan tree."""
    from rdkit import Chem
    from meeko.polymer import ResidueTemplate

    bond_types = {
        'single': Chem.BondType.SINGLE,
        'double': Chem.BondType.DOUBLE,
        'triple': Chem.BondType.TRIPLE,
        'aromatic': Chem.BondType.AROMATIC,
    }
    rdkit_orders = {v: k for k, v in bond_types.items()}

    nodes = _flatten_tree(tree_spec)
    rw = Chem.RWMol()
    idx = {}
    expected_heavy = dict(ASN_ELEMENTS)
    expected_bonds = dict(ASN_BONDS)
    expected_polar_h = ['N', 'ND2']

    for name, elem in ASN_ELEMENTS.items():
        idx[name] = rw.AddAtom(Chem.Atom(elem))
    for (a, b), order in ASN_BONDS.items():
        rw.AddBond(idx[a], idx[b], bond_types[order])
    for parent, hname in (('N', 'H'), ('CA', 'HA'), ('CB', 'HB2'), ('CB', 'HB3'), ('ND2', 'HD21')):
        hi = rw.AddAtom(Chem.Atom('H'))
        idx[hname] = hi
        rw.AddBond(idx[parent], hi, Chem.BondType.SINGLE)

    for prefix, resname, parent_atom, linked_oxygens in nodes:
        sugar = ccd_map[resname]
        for atom_name, elem in sorted(sugar['heavy'].items()):
            internal = f'{prefix}{atom_name}'
            if internal in idx:
                raise ValueError(f'internal atom name collision: {internal}')
            idx[internal] = rw.AddAtom(Chem.Atom(elem))
            expected_heavy[internal] = elem
        for (a, b), order in sorted(sugar['bonds'].items()):
            ia, ib = f'{prefix}{a}', f'{prefix}{b}'
            rw.AddBond(idx[ia], idx[ib], bond_types[order])
            expected_bonds[edge(ia, ib)] = order
        c1 = f'{prefix}C1'
        rw.AddBond(idx[parent_atom], idx[c1], Chem.BondType.SINGLE)
        expected_bonds[edge(parent_atom, c1)] = 'single'

        linked_h = {sugar['hydroxyls'][o] for o in linked_oxygens}
        for h_name, p_name in sorted(sugar['h_parent'].items()):
            if h_name in linked_h:
                continue
            internal_h = f'{prefix}{h_name}'
            internal_p = f'{prefix}{p_name}'
            if internal_h in idx:
                raise ValueError(f'internal hydrogen name collision: {internal_h}')
            hi = rw.AddAtom(Chem.Atom('H'))
            idx[internal_h] = hi
            rw.AddBond(idx[internal_p], hi, Chem.BondType.SINGLE)
            if sugar['heavy'][p_name] in ('N', 'O'):
                expected_polar_h.append(internal_p)

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    implicit = {a.GetIdx() for a in mol.GetAtoms() if a.GetNumImplicitHs() > 0}
    if implicit != {idx['C'], idx['N']}:
        raise ValueError('constructed glycan template has unexpected open valences')

    smiles = Chem.MolToSmiles(mol)
    order = [int(x) for x in mol.GetProp('_smilesAtomOutputOrder').strip('[],').split(',') if x]
    if len(order) != mol.GetNumAtoms():
        raise ValueError('SMILES atom output order length mismatch')
    names_by_old = {v: k for k, v in idx.items()}
    ordered_names = [names_by_old[old] for old in order]
    inv = {old: new for new, old in enumerate(order)}
    link_labels = {inv[idx['C']]: 'C-term', inv[idx['N']]: 'N-term'}

    tpl = ResidueTemplate(smiles, link_labels, ordered_names)

    actual_heavy = {ordered_names[a.GetIdx()]: a.GetSymbol()
                    for a in tpl.mol.GetAtoms() if a.GetAtomicNum() != 1}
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

    if (actual_heavy != expected_heavy or actual_bonds != expected_bonds
            or sorted(actual_polar_h) != sorted(expected_polar_h)):
        raise ValueError('constructed ResidueTemplate disagrees with verified CCD heavy/polar-H graph')

    return tpl, expected_heavy, expected_bonds, sorted(expected_polar_h)


def _next_template_code(used_resnames):
    for i in range(1, 100):
        code = f'G{i:02d}'
        if code not in used_resnames:
            used_resnames.add(code)
            return code
    raise ValueError('exhausted synthetic glycan template residue codes')


def assemble_if_present(data: bytes, root: Path):
    """Dispatch only for supported sugar records, including malformed or free sites."""
    if any(line.startswith(('ATOM  ', 'HETATM')) and line[17:20].strip() in SUGARS
           for line in data.decode('ascii').splitlines()):
        return assemble(data, root)
    return data, {}, []


def assemble(data: bytes, root: Path):
    """Build a Meeko-only combined-monomer view for explicit Asn-NAG glycan trees.

    The original PDB remains authoritative. No hydrogens are deleted and no
    atoms or linkages are silently omitted.
    """
    lines = data.decode('ascii').splitlines(True)
    sites = defaultdict(dict)
    site_lines = defaultdict(list)
    reskey_to_site = {}
    site_order = []
    records = {}
    links = set()
    used_resnames = set()

    for lineno, line in enumerate(lines, 1):
        if not line.rstrip('\r\n').isprintable():
            raise ValueError(f'control character on PDB line {lineno}')
        if line.startswith(('MODEL ', 'ENDMDL')):
            raise ValueError('select a single PDB model before glycan assembly')
        if line.startswith(('LINK  ', 'MODRES', 'ANISOU', 'SSBOND')):
            raise ValueError('extra linkage metadata requires review')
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

    sugar_sites = [site for site in site_order if site[:3].strip() in SUGARS]
    if not sugar_sites:
        raise ValueError('no linked glycan sites')

    sugar_site_set = set(sugar_sites)
    adj = defaultdict(set)
    for a, b in links:
        if a not in records or b not in records:
            if a in records and records[a][17:27] in sugar_site_set:
                raise ValueError(f'unresolved CONECT partner for glycan atom {a}')
            if b in records and records[b][17:27] in sugar_site_set:
                raise ValueError(f'unresolved CONECT partner for glycan atom {b}')
            continue
        adj[a].add(b)
        adj[b].add(a)

    needed_sugars = sorted({site[:3].strip() for site in sugar_sites})
    ccd_map = {name: ccd_sugar(root, name) for name in needed_sugars}

    # Validate each sugar residue's composition, internal graph, and external linkages.
    parent_of = {}          # sugar_site -> (parent_site, parent_atom, distance_A)
    children_of = defaultdict(dict)  # parent_site -> {parent_atom: child_sugar_site}
    sugar_atoms = {}        # sugar_site -> (heavy_map, h_map)

    for site in sugar_sites:
        resname = site[:3].strip()
        ccd = ccd_map[resname]
        amap = sites[site]
        heavy_map, h_map = {}, {}
        for atom_name, serial in amap.items():
            line = records[serial]
            elem = line[76:78].strip().upper()
            occ = float(line[54:60])
            if (not line.startswith('HETATM') or line[78:80].strip()
                    or not 0.0 < occ <= 1.0):
                raise ValueError(f'{site}: invalid record type, charge, or occupancy on {atom_name}')
            if elem == 'H':
                h_map[atom_name] = serial
            else:
                heavy_map[atom_name] = serial

        if set(heavy_map) != set(ccd['heavy']):
            raise ValueError(f'{site}: sugar heavy atoms do not match linked CCD {resname}')
        for atom_name, serial in heavy_map.items():
            if records[serial][76:78].strip().upper() != ccd['heavy'][atom_name]:
                raise ValueError(f'{site}: element mismatch on {atom_name}')

        heavy_serials = set(heavy_map.values())
        serial_to_name = {s: n for n, s in amap.items()}
        obs_internal_heavy = {
            edge(serial_to_name[a], serial_to_name[b])
            for a in heavy_serials for b in adj[a] if b in heavy_serials and a < b
        }
        if obs_internal_heavy != set(ccd['bonds']):
            raise ValueError(f'{site}: source sugar CONECT topology differs from CCD {resname}')

        # Inspect external CONECTs from this sugar.
        c1_serial = heavy_map['C1']
        c1_external = [nb for nb in adj[c1_serial] if records[nb][17:27] != site]
        if len(c1_external) != 1:
            raise ValueError(f'{site}: expected exactly one explicit C1 glycosidic CONECT')
        p_serial = c1_external[0]
        p_line = records[p_serial]
        p_site = p_line[17:27]
        p_atom = p_line[12:16].strip()
        p_res = p_site[:3].strip()
        dist = math.dist(pi.xyz(records[c1_serial]), pi.xyz(p_line))
        if not LINK_RANGE_A[0] <= dist <= LINK_RANGE_A[1]:
            raise ValueError(f'{site}: unexpected glycosidic bond length {dist:.3f} A to {p_site}:{p_atom}')

        if p_res == 'ASN':
            if resname != 'NAG' or p_atom != 'ND2':
                raise ValueError(f'{site}: only NAG C1 may link to ASN ND2 (got {resname}->{p_res}:{p_atom})')
        elif p_site in sugar_site_set:
            if p_atom not in ccd_map[p_res]['hydroxyls']:
                raise ValueError(f'{site}: invalid parent sugar linkage atom {p_site}:{p_atom}')
        else:
            raise ValueError(f'{site}: unsupported glycosidic partner {p_site}:{p_atom}')

        if p_atom in children_of[p_site]:
            raise ValueError(f'{p_site}:{p_atom} has multiple glycosidic children')
        parent_of[site] = (p_site, p_atom, dist)
        children_of[p_site][p_atom] = site

        for atom_name, serial in heavy_map.items():
            if atom_name == 'C1':
                continue
            ext = [nb for nb in adj[serial] if records[nb][17:27] != site]
            if not ext:
                continue
            if atom_name not in ccd['hydroxyls'] or len(ext) != 1:
                raise ValueError(f'{site}: unexpected external CONECT on {atom_name}')
            child_line = records[ext[0]]
            if child_line[17:27] not in sugar_site_set or child_line[12:16].strip() != 'C1':
                raise ValueError(f'{site}: external CONECT on {atom_name} must target a linked sugar C1')

        for h_name, h_serial in h_map.items():
            if h_name not in ccd['h_parent']:
                raise ValueError(f'{site}: unexpected sugar hydrogen {h_name}')
            exp_parent = heavy_map[ccd['h_parent'][h_name]]
            if any(records[nb][17:27] != site for nb in adj[h_serial]):
                raise ValueError(f'{site}: external CONECT on hydrogen {h_name}')
            if adj[h_serial] and adj[h_serial] != {exp_parent}:
                raise ValueError(f'{site}: hydrogen {h_name} CONECT disagrees with CCD parent')
            h_dist = math.dist(pi.xyz(records[h_serial]), pi.xyz(records[exp_parent]))
            if not H_BOND_RANGE_A[0] <= h_dist <= H_BOND_RANGE_A[1]:
                raise ValueError(f'{site}: unexpected H bond length {h_dist:.3f} A for {h_name}')

        sugar_atoms[site] = (heavy_map, h_map)

    # Check no excess hydroxyl H on linked sugar oxygens, and verify every sugar reaches a root ASN without cycles.
    asn_sites = []
    seen_asn = set()
    for site in sugar_sites:
        resname = site[:3].strip()
        ccd = ccd_map[resname]
        _, h_map = sugar_atoms[site]
        for linked_o in children_of[site]:
            forbidden_h = ccd['hydroxyls'][linked_o]
            if forbidden_h in h_map:
                raise ValueError(f'{site}: excess hydroxyl hydrogen {forbidden_h} on linked {linked_o}')

        visited = set()
        cur = site
        while cur in parent_of:
            if cur in visited:
                raise ValueError(f'cyclic glycan linkage involving {cur}')
            visited.add(cur)
            cur = parent_of[cur][0]
        if cur[:3].strip() != 'ASN':
            raise ValueError(f'{site}: glycan tree does not root at ASN (found {cur})')
        if cur not in seen_asn:
            seen_asn.add(cur)
            asn_sites.append(cur)

    # Order ASN sites by PDB appearance.
    asn_order = [site for site in site_order if site in seen_asn]

    # Validate each root ASN and assemble its canonical tree.
    templates = {}
    spec_to_info = {}
    decisions = []
    replace_asn = {}
    insert_after = {}
    removed_sugars = set()

    def build_spec(s_site):
        resname = s_site[:3].strip()
        kids = tuple(
            (o_name, build_spec(children_of[s_site][o_name]))
            for o_name in sorted(children_of[s_site])
        )
        return (resname, kids)

    def collect_sites(s_site, out=None):
        if out is None:
            out = []
        out.append(s_site)
        for o_name in sorted(children_of[s_site]):
            collect_sites(children_of[s_site][o_name], out)
        return out

    for asn_site in asn_order:
        asn_indices = site_lines[asn_site]
        if asn_indices != list(range(asn_indices[0], asn_indices[-1] + 1)):
            raise ValueError(f'{asn_site}: non-contiguous ASN residue records')
        amap = sites[asn_site]
        heavy_map, h_map = {}, {}
        for atom_name, serial in amap.items():
            line = records[serial]
            elem = line[76:78].strip().upper()
            occ = float(line[54:60])
            if (not line.startswith('ATOM  ') or line[78:80].strip()
                    or not 0.0 < occ <= 1.0):
                raise ValueError(f'{asn_site}: invalid record type, charge, or occupancy on {atom_name}')
            if elem == 'H':
                h_map[atom_name] = serial
            else:
                heavy_map[atom_name] = serial

        if set(heavy_map) != ASN_HEAVY:
            raise ValueError(f'{asn_site}: incomplete or modified ASN heavy atoms')
        for atom_name, serial in heavy_map.items():
            if records[serial][76:78].strip().upper() != ASN_ELEMENTS[atom_name]:
                raise ValueError(f'{asn_site}: element mismatch on {atom_name}')

        if set(children_of[asn_site]) != {'ND2'}:
            raise ValueError(f'{asn_site}: expected exactly one NAG link on ASN ND2')
        root_nag = children_of[asn_site]['ND2']
        nd2_serial = heavy_map['ND2']
        for atom_name, serial in heavy_map.items():
            ext = [nb for nb in adj[serial] if records[nb][17:27] != asn_site]
            if atom_name == 'ND2':
                if ext != [sugar_atoms[root_nag][0]['C1']]:
                    raise ValueError(f'{asn_site}: unexpected external CONECT on ND2')
            elif ext:
                raise ValueError(f'{asn_site}: unexpected external CONECT on {atom_name}')

        if 'HD21' in h_map and 'HD22' in h_map:
            raise ValueError(f'{asn_site}: excess amide hydrogen on glycosylated ASN ND2')
        for h_name, h_serial in h_map.items():
            if h_name not in ASN_H_PARENTS:
                raise ValueError(f'{asn_site}: unexpected ASN hydrogen {h_name}')
            exp_parent = heavy_map[ASN_H_PARENTS[h_name]]
            if any(records[nb][17:27] != asn_site for nb in adj[h_serial]):
                raise ValueError(f'{asn_site}: external CONECT on hydrogen {h_name}')
            if adj[h_serial] and adj[h_serial] != {exp_parent}:
                raise ValueError(f'{asn_site}: hydrogen {h_name} CONECT disagrees with ASN parent')
            h_dist = math.dist(pi.xyz(records[h_serial]), pi.xyz(records[exp_parent]))
            if not H_BOND_RANGE_A[0] <= h_dist <= H_BOND_RANGE_A[1]:
                raise ValueError(f'{asn_site}: unexpected H bond length {h_dist:.3f} A for {h_name}')

        tree_spec = build_spec(root_nag)
        ordered_sugars = collect_sites(root_nag)
        if len(ordered_sugars) > len(SUGAR_PREFIXES):
            raise ValueError(f'{asn_site}: glycan tree exceeds maximum supported size ({len(SUGAR_PREFIXES)})')

        if tree_spec not in spec_to_info:
            code = _next_template_code(used_resnames)
            tpl, exp_heavy, exp_bonds, exp_polar_h = build_template(tree_spec, ccd_map)
            templates[code] = tpl
            spec_to_info[tree_spec] = (code, exp_heavy, exp_bonds, exp_polar_h)
        code, exp_heavy, exp_bonds, exp_polar_h = spec_to_info[tree_spec]

        serials = dict(heavy_map)
        original_atoms = {n: [asn_site, n, s] for n, s in heavy_map.items()}
        sugar_records_out = []
        sugar_meta = []
        used_ccd = {}

        for pref, s_site in zip(SUGAR_PREFIXES, ordered_sugars):
            s_res = s_site[:3].strip()
            p_site, p_atom, dist = parent_of[s_site]
            s_heavy, s_h = sugar_atoms[s_site]
            removed_sugars.add(s_site)
            used_ccd[s_res] = ccd_map[s_res]['sha256']
            sugar_meta.append(dict(
                site=s_site,
                resname=s_res,
                prefix=pref,
                parent_site=p_site,
                parent_atom=p_atom,
                distance_A=dist,
                ccd_sha256=ccd_map[s_res]['sha256'],
            ))
            for orig_name, serial in sites[s_site].items():
                internal = f'{pref}{orig_name}'
                if orig_name in s_heavy:
                    serials[internal] = serial
                    original_atoms[internal] = [s_site, orig_name, serial]
                raw_line = records[serial]
                sugar_records_out.append(
                    'ATOM  ' + raw_line[6:12] + _format_atom_name(internal)
                    + ' ' + code + asn_site[3:] + raw_line[27:]
                )

        if set(serials) != set(exp_heavy):
            raise ValueError(f'{asn_site}: assembled heavy atom map differs from template')
        coords = {n: list(pi.xyz(records[s])) for n, s in serials.items()}
        if len({tuple(p) for p in coords.values()}) != len(coords):
            raise ValueError(f'{asn_site}: coincident heavy atom coordinates')

        replace_asn[asn_site] = code + asn_site[3:]
        last_asn_serial = list(sites[asn_site].values())[-1]
        insert_after[last_asn_serial] = sugar_records_out
        decisions.append(dict(
            policy=POLICY,
            template=code,
            asn=asn_site,
            sugars=sugar_meta,
            serials=serials,
            original_atoms=original_atoms,
            coordinates=coords,
            expected_bonds=[[a, b, order] for (a, b), order in sorted(exp_bonds.items())],
            polar_h_parents=list(exp_polar_h),
            ccd=used_ccd,
        ))

    if len(removed_sugars) != len(sugar_sites):
        raise ValueError('unassigned glycan residue remaining after assembly')

    result = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            site = line[17:27]
            if site in removed_sugars:
                continue
            if site in replace_asn:
                result.append('ATOM  ' + line[6:17] + replace_asn[site] + line[27:])
                extra = insert_after.get(int(line[6:11]))
                if extra:
                    result.extend(extra)
                continue
        result.append(line)

    return ''.join(result).encode('ascii'), templates, decisions


def validate(decisions, serial_map, bonds, metadata, parents):
    """Verify exported heavy graph, peptide links, charges, and polar H state."""
    if not decisions:
        raise ValueError('no glycan decisions to validate')
    seen_global = set()
    for decision in decisions:
        ids = {}
        seen_out = set()
        for name, orig_serial in decision['serials'].items():
            if orig_serial not in serial_map:
                raise ValueError(f'{decision["asn"]}: missing exported serial for {name} ({orig_serial})')
            out_serial = serial_map[orig_serial]
            if out_serial in seen_out or out_serial in seen_global:
                raise ValueError(f'{decision["asn"]}: duplicate exported serial {out_serial}')
            seen_out.add(out_serial)
            seen_global.add(out_serial)
            ids[name] = out_serial

        heavy = set(ids.values())
        expected = {edge(ids[a], ids[b]): (order, False) for a, b, order in decision['expected_bonds']}
        observed = {k: v for k, v in bonds.items() if set(k) <= heavy}
        if expected != observed:
            raise ValueError(
                f'{decision["asn"]}: glycan heavy bond mismatch: '
                f'{set(expected.items()) ^ set(observed.items())}'
            )

        links = []
        for (a, b), value in bonds.items():
            if (a in heavy) != (b in heavy) and a not in parents and b not in parents:
                if value != ('single', False):
                    raise ValueError(f'{decision["asn"]}: unexpected non-single external bond')
                links.append(a if a in heavy else b)
        if sorted(links) != sorted((ids['N'], ids['C'])):
            raise ValueError(f'{decision["asn"]}: expected only the two peptide links on ASN N and C')

        for name, out_serial in ids.items():
            if out_serial not in metadata or metadata[out_serial] != (0, 0):
                raise ValueError(f'{decision["asn"]}: unexpected charge or isotope on {name}: {metadata.get(out_serial)}')

        attached = []
        for h_serial, p_serial in parents.items():
            if p_serial in heavy:
                if bonds.get(edge(h_serial, p_serial)) != ('single', False):
                    raise ValueError(f'{decision["asn"]}: missing or non-single polar H bond {h_serial}-{p_serial}')
                if metadata.get(h_serial) != (0, 0):
                    raise ValueError(f'{decision["asn"]}: unexpected charge or isotope on polar H {h_serial}')
                attached.append(p_serial)
        expected_attached = sorted(ids[name] for name in decision['polar_h_parents'])
        if sorted(attached) != expected_attached:
            raise ValueError(f'{decision["asn"]}: unexpected polar hydrogen state on glycosylated ASN')

        decision['output_serials'] = ids
