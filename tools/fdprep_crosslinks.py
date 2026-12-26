"""Fail-closed explicit two-point covalent crosslink adapter for Meeko 0.8.0.

Supports verified local-CCD two-point linkers:
- JWG: CYS SG -- JWG C5 (thioether) and LYS NZ -- JWG C1 (amide, leaving O5 absent)
- RF6: CYS SG -- RF6 C (thioether) and CYS SG -- RF6 C7 (thioether)

Preserves every protein residue and linker as its own Meeko monomer template
connected by verified inter-monomer CONECT edges and uniquely scoped padders.
Never removes observed hydrogens, never infers links from distances, and never
overrides stock Meeko padders.
"""
from collections import defaultdict
import json
import math
from pathlib import Path

import meeko_offline as pi

POLICY = 'crosslink-explicit-v1'
SUPPORTED_LINKERS = frozenset({'JWG', 'RF6'})
CCD_FINGERPRINTS = {
    'JWG': '74421475af2faa9455a26a96674e64533d899e29a2547a682058faf53501edcf',
    'RF6': '755b1268622c23b6340621eec20f1c1ac377fd98f7ff7a69ac10185ab0c756b9',
}

THIOETHER_RANGE_A = (1.60, 2.05)
AMIDE_RANGE_A = (1.20, 1.50)
HEAVY_BOND_RANGE_A = (1.10, 1.85)
PEPTIDE_RANGE_A = (1.00, 1.90)
H_BOND_RANGE_A = (0.70, 1.30)

STOCK_PADDERS = frozenset({'5-prime', '3-prime', 'N-term', 'C-term', 'dissulfide'})

PADDER_SPECS = {
    'xlink_jwg_cys_sg': (
        '[C:1][S&h1:2]>>[C:1][S:2][C:11]([C:12]=[O:13])[C:14]',
        '[C&h1:11]([C:12]=[O:13])[C:14]',
    ),
    'xlink_jwg_c5': (
        '[C:1](=[O:2])[C&h1:3][C:4]>>[C:1](=[O:2])[C:3]([C:4])[S:11][C:12]',
        '[S&h1:11][C:12]',
    ),
    'xlink_jwg_lys_nz': (
        '[C:1][N&h1:2]>>[C:1][N:2][C:11](=[O:12])[C:13]',
        '[C&h1:11](=[O:12])[C:13]',
    ),
    'xlink_jwg_c1': (
        '[C:1][C&h1:2](=[O:3])>>[C:1][C:2](=[O:3])[N:11][C:12]',
        '[N&h1:11][C:12]',
    ),
    'xlink_rf6_cys_sg': (
        '[C:1][S&h1:2]>>[C:1][S:2][C:11][C:12]',
        '[C&h1:11][C:12]',
    ),
    'xlink_rf6_c': (
        '[C:1][C&h1:2]>>[C:1][C:2][S:11][C:12]',
        '[S&h1:11][C:12]',
    ),
}

CYS_HEAVY = {'N': 'N', 'CA': 'C', 'C': 'C', 'O': 'O', 'CB': 'C', 'SG': 'S'}
LYS_HEAVY = {
    'N': 'N', 'CA': 'C', 'C': 'C', 'O': 'O',
    'CB': 'C', 'CG': 'C', 'CD': 'C', 'CE': 'C', 'NZ': 'N',
}

CYS_H_PARENTS = {
    'internal': {'H': 'N', 'HA': 'CA', 'HB2': 'CB', 'HB3': 'CB'},
    'nterm': {'H1': 'N', 'H2': 'N', 'H3': 'N', 'HA': 'CA', 'HB2': 'CB', 'HB3': 'CB'},
    'cterm': {'H': 'N', 'HA': 'CA', 'HB2': 'CB', 'HB3': 'CB'},
}
LYS_H_PARENTS = {
    'internal': {
        'H': 'N', 'HA': 'CA', 'HB2': 'CB', 'HB3': 'CB',
        'HG2': 'CG', 'HG3': 'CG', 'HD2': 'CD', 'HD3': 'CD',
        'HE2': 'CE', 'HE3': 'CE', 'HZ': 'NZ', 'HZ1': 'NZ', 'HZ2': 'NZ', 'HZ3': 'NZ',
    },
    'nterm': {
        'H1': 'N', 'H2': 'N', 'H3': 'N', 'HA': 'CA', 'HB2': 'CB', 'HB3': 'CB',
        'HG2': 'CG', 'HG3': 'CG', 'HD2': 'CD', 'HD3': 'CD',
        'HE2': 'CE', 'HE3': 'CE', 'HZ': 'NZ', 'HZ1': 'NZ', 'HZ2': 'NZ', 'HZ3': 'NZ',
    },
    'cterm': {
        'H': 'N', 'HA': 'CA', 'HB2': 'CB', 'HB3': 'CB',
        'HG2': 'CG', 'HG3': 'CG', 'HD2': 'CD', 'HD3': 'CD',
        'HE2': 'CE', 'HE3': 'CE', 'HZ': 'NZ', 'HZ1': 'NZ', 'HZ2': 'NZ', 'HZ3': 'NZ',
    },
}


def edge(a, b):
    return tuple(sorted((a, b)))


def _parse_conect(line):
    ids = [int(line[k:k + 5]) for k in range(6, len(line.rstrip('\r\n')), 5) if line[k:k + 5].strip()]
    if len(ids) < 2 or any(i <= 0 for i in ids):
        raise ValueError('malformed CONECT record')
    return ids


def padders():
    """Return uniquely scoped Meeko 0.8.0 padders for explicit crosslinks.

    None of these keys overlap stock Meeko padders (N-term, C-term, 5-prime,
    3-prime, dissulfide). Each padder disambiguates symmetric link atoms by
    exact atom index rather than taking the first substructure match.
    """
    from rdkit import Chem
    from meeko.polymer import (
        NoAtomMapWarning,
        ResiduePadder,
        rdkit_logger,
        react_and_map,
    )

    class ScopedCrosslinkPadder(ResiduePadder):
        """ResiduePadder with exact-atom disambiguation for symmetric linkers."""

        def __call__(
            self,
            target_mol,
            adjacent_mol=None,
            target_required_atom_index=None,
            adjacent_required_atom_index=None,
        ):
            if adjacent_mol is None:
                raise RuntimeError('scoped crosslink padder requires an explicit bonded partner')
            if target_required_atom_index is None or adjacent_required_atom_index is None:
                raise RuntimeError('scoped crosslink padder requires explicit link atom indices')
            if not self._check_target_mol(target_mol):
                raise RuntimeError('target monomer does not match scoped crosslink padder reactant SMARTS')
            hits = [
                h for h in adjacent_mol.GetSubstructMatches(self.adjacent_smartsmol)
                if adjacent_required_atom_index in h
            ]
            if len(hits) != 1:
                raise RuntimeError(
                    f'expected 1 adjacent match containing atom {adjacent_required_atom_index}, got {len(hits)}'
                )
            hit = hits[0]

            filtr = NoAtomMapWarning()
            rdkit_logger.addFilter(filtr)
            try:
                outcomes = react_and_map((target_mol,), self.rxn)
            finally:
                rdkit_logger.removeFilter(filtr)

            if len(outcomes) > 1:
                matched = []
                for product, idxmap in outcomes:
                    atom_idx = idxmap['atom_idx']
                    if target_required_atom_index not in atom_idx:
                        continue
                    target_in_prod = atom_idx.index(target_required_atom_index)
                    nbrs = [n.GetIdx() for n in product.GetAtomWithIdx(target_in_prod).GetNeighbors()]
                    if any(atom_idx[n] is None for n in nbrs):
                        matched.append((product, idxmap))
                outcomes = matched
            if len(outcomes) != 1:
                raise RuntimeError(
                    f'expected 1 padding outcome at atom {target_required_atom_index}, got {len(outcomes)}'
                )
            padded_mol, idxmap = outcomes[0]
            mapidx = idxmap['atom_idx']
            padding_heavy = [
                i for i, j in enumerate(mapidx)
                if j is None and padded_mol.GetAtomWithIdx(i).GetAtomicNum() != 1
            ]

            adjacent_coords = adjacent_mol.GetConformer().GetPositions()
            for atom in self.adjacent_smartsmol.GetAtoms():
                if not atom.HasProp('molAtomMapNumber'):
                    continue
                j = atom.GetIntProp('molAtomMapNumber')
                k = idxmap['new_atom_label'].index(j)
                l = self.adjacent_smartsmol_mapidx[j]
                padded_mol.GetConformer().SetAtomPosition(k, adjacent_coords[hit[l]])
            padded_mol.UpdatePropertyCache()
            Chem.SanitizeMol(padded_mol)
            padded_h = Chem.AddHs(padded_mol, onlyOnAtoms=padding_heavy, addCoords=True)
            return padded_h, mapidx

    result = {}
    for key, (rxn_smarts, adj_smarts) in PADDER_SPECS.items():
        if key in STOCK_PADDERS:
            raise ValueError(f'scoped padder collides with stock padder: {key}')
        result[key] = ScopedCrosslinkPadder(rxn_smarts, adj_smarts, auto_blunt=False)
    return result


def ccd_linker(root, name):
    """Load and verify a supported two-point linker graph from checked local CCD."""
    if name not in SUPPORTED_LINKERS:
        raise ValueError(f'unsupported crosslink component: {name}')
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
    if entry.get('sha256') != digest or digest != CCD_FINGERPRINTS[name]:
        raise ValueError(f'unqualified or mismatched CCD sha256 for {name}')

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

    heavy, hydrogens, leaving = {}, set(), set()
    for atom_id, symbol, charge, leave_flag in rows(
        'atom', ['atom_id', 'type_symbol', 'charge', 'pdbx_leaving_atom_flag']
    ):
        if not atom_id or len(atom_id) > 4:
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
        if leave_flag == 'Y':
            leaving.add(atom_id)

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

    if name == 'JWG':
        if 'O5' not in leaving or heavy.get('O5') != 'O' or heavy.get('C1') != 'C':
            raise ValueError('CCD JWG lacks leaving O5 on C1')
        o5_nbrs = [b if a == 'O5' else a for a, b in heavy_bonds if 'O5' in (a, b)]
        if o5_nbrs != ['C1'] or heavy_bonds[edge('C1', 'O5')] != 'single':
            raise ValueError('CCD JWG O5 is not a single-bonded leaving hydroxyl on C1')
        linked_heavy = {k: v for k, v in heavy.items() if k != 'O5'}
        linked_bonds = {k: v for k, v in heavy_bonds.items() if 'O5' not in k}
        linked_h_parent = {h: p for h, p in h_parent.items() if p != 'O5'}
        max_h_per_heavy = defaultdict(int)
        for p in linked_h_parent.values():
            max_h_per_heavy[p] += 1
        if max_h_per_heavy['C5'] != 2 or max_h_per_heavy['C1'] != 0:
            raise ValueError('CCD JWG C5/C1 hydrogen counts do not match thioether/amide linker')
        max_h_per_heavy['C5'] = 1  # one H displaced by CYS SG thioether bond
        return dict(
            name=name,
            sha256=digest,
            heavy=linked_heavy,
            bonds=linked_bonds,
            h_parent=linked_h_parent,
            max_h=dict(max_h_per_heavy),
        )

    # RF6: all 11 heavy atoms retained; one H displaced on C and one on C7.
    if heavy.get('C') != 'C' or heavy.get('C7') != 'C':
        raise ValueError('CCD RF6 lacks C/C7 ethyl link carbons')
    max_h_per_heavy = defaultdict(int)
    for p in h_parent.values():
        max_h_per_heavy[p] += 1
    if max_h_per_heavy['C'] != 3 or max_h_per_heavy['C7'] != 3:
        raise ValueError('CCD RF6 C/C7 hydrogen counts do not match diethyl linker')
    max_h_per_heavy['C'] = 2
    max_h_per_heavy['C7'] = 2
    return dict(
        name=name,
        sha256=digest,
        heavy=heavy,
        bonds=heavy_bonds,
        h_parent=h_parent,
        max_h=dict(max_h_per_heavy),
    )


def _template_summary(tpl):
    """Extract and verify heavy elements, bond orders, charges, polar H, open valences."""
    from rdkit import Chem

    order_map = {
        Chem.BondType.SINGLE: 'single',
        Chem.BondType.DOUBLE: 'double',
        Chem.BondType.TRIPLE: 'triple',
        Chem.BondType.AROMATIC: 'aromatic',
    }
    names = tpl.atom_names
    elements = {}
    formal = {}
    open_valences = set()
    for atom in tpl.mol.GetAtoms():
        idx = atom.GetIdx()
        name = names[idx]
        if atom.GetAtomicNum() != 1:
            elements[name] = atom.GetSymbol()
            if atom.GetFormalCharge():
                formal[name] = atom.GetFormalCharge()
        if atom.GetNumImplicitHs() > 0:
            open_valences.add(name)
    orders = {}
    for bond in tpl.mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetAtomicNum() != 1 and b.GetAtomicNum() != 1:
            orders[edge(names[a.GetIdx()], names[b.GetIdx()])] = order_map[bond.GetBondType()]
    polar = []
    for atom in tpl.mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            (nbr,) = atom.GetNeighbors()
            if nbr.GetSymbol() in ('N', 'O', 'S'):
                polar.append(names[nbr.GetIdx()])
    return elements, orders, formal, sorted(polar), open_valences


def _build_jwg_template(ccd):
    from meeko.polymer import ResidueTemplate

    smiles = 'O=CC([H])([H])C([H])([H])N([H])C(=O)C([H])C([H])([H])C(=O)O[H]'
    names = 'O1 C1 C2 H6 H7 C3 H8 H9 N1 H5 C4 O2 C5 H1 C6 H3 H4 C7 O3 O4 H10'.split()
    tpl = ResidueTemplate(smiles, {1: 'xlink_jwg_c1', 12: 'xlink_jwg_c5'}, names)
    elements, orders, formal, polar, open_valences = _template_summary(tpl)
    if (
        elements != ccd['heavy']
        or orders != ccd['bonds']
        or formal != {}
        or polar != ['N1', 'O4']
        or open_valences != {'C1', 'C5'}
    ):
        raise ValueError('constructed JWG template disagrees with verified CCD graph')
    return tpl, elements, orders, formal, polar


def _build_rf6_template(ccd):
    from meeko.polymer import ResidueTemplate

    smiles = 'N([H])([H])c1nc(C([H])([H])C([H])[H])c([H])c(C([H])([H])C([H])[H])n1'
    names = 'N2 H6 H7 C3 N C2 C1 H11 H12 C H8 H9 C5 H13 C4 C6 H1 H2 C7 H3 H4 N1'.split()
    tpl = ResidueTemplate(smiles, {9: 'xlink_rf6_c', 18: 'xlink_rf6_c'}, names)
    elements, orders, formal, polar, open_valences = _template_summary(tpl)
    if (
        elements != ccd['heavy']
        or orders != ccd['bonds']
        or formal != {}
        or polar != ['N2', 'N2']
        or open_valences != {'C', 'C7'}
    ):
        raise ValueError('constructed RF6 template disagrees with verified CCD graph')
    return tpl, elements, orders, formal, polar


def _build_cys_template(terminal, sg_label):
    from meeko.polymer import ResidueTemplate

    if terminal == 'internal':
        smiles = 'C(=O)C([H])(N[H])C([H])([H])S'
        names = 'C O CA HA N H CB HB2 HB3 SG'.split()
        link_labels = {0: 'C-term', 4: 'N-term', 9: sg_label}
        expected_open = {'C', 'N', 'SG'}
        expected_formal = {}
        expected_polar = ['N']
    elif terminal == 'nterm':
        smiles = 'C(=O)C([H])([N+]([H])([H])[H])C([H])([H])S'
        names = 'C O CA HA N H1 H2 H3 CB HB2 HB3 SG'.split()
        link_labels = {0: 'C-term', 11: sg_label}
        expected_open = {'C', 'SG'}
        expected_formal = {'N': 1}
        expected_polar = ['N', 'N', 'N']
    elif terminal == 'cterm':
        smiles = 'C(=O)([O-])C([H])(N[H])C([H])([H])S'
        names = 'C O OXT CA HA N H CB HB2 HB3 SG'.split()
        link_labels = {5: 'N-term', 10: sg_label}
        expected_open = {'N', 'SG'}
        expected_formal = {'OXT': -1}
        expected_polar = ['N']
    else:
        raise ValueError(f'unsupported CYS terminal state: {terminal!r}')

    tpl = ResidueTemplate(smiles, link_labels, names)
    elements, orders, formal, polar, open_valences = _template_summary(tpl)
    expected_heavy = dict(CYS_HEAVY)
    if terminal == 'cterm':
        expected_heavy['OXT'] = 'O'
    if (
        elements != expected_heavy
        or formal != expected_formal
        or polar != expected_polar
        or open_valences != expected_open
    ):
        raise ValueError(f'constructed CYS ({terminal}) crosslink template failed verification')
    return tpl, elements, orders, formal, polar


def _build_lys_template(terminal, nz_label):
    from meeko.polymer import ResidueTemplate

    if terminal == 'internal':
        smiles = 'C(=O)C([H])(N[H])C([H])([H])C([H])([H])C([H])([H])C([H])([H])N[H]'
        names = 'C O CA HA N H CB HB3 HB2 CG HG2 HG3 CD HD2 HD3 CE HE2 HE3 NZ HZ'.split()
        link_labels = {0: 'C-term', 4: 'N-term', 18: nz_label}
        expected_open = {'C', 'N', 'NZ'}
        expected_formal = {}
        expected_polar = ['N', 'NZ']
    elif terminal == 'nterm':
        smiles = 'C(=O)C([H])([N+]([H])([H])[H])C([H])([H])C([H])([H])C([H])([H])C([H])([H])N[H]'
        names = 'C O CA HA N H1 H2 H3 CB HB3 HB2 CG HG2 HG3 CD HD2 HD3 CE HE2 HE3 NZ HZ'.split()
        link_labels = {0: 'C-term', 20: nz_label}
        expected_open = {'C', 'NZ'}
        expected_formal = {'N': 1}
        expected_polar = ['N', 'N', 'N', 'NZ']
    elif terminal == 'cterm':
        smiles = 'C(=O)([O-])C([H])(N[H])C([H])([H])C([H])([H])C([H])([H])C([H])([H])N[H]'
        names = 'C O OXT CA HA N H CB HB3 HB2 CG HG2 HG3 CD HD2 HD3 CE HE2 HE3 NZ HZ'.split()
        link_labels = {5: 'N-term', 19: nz_label}
        expected_open = {'N', 'NZ'}
        expected_formal = {'OXT': -1}
        expected_polar = ['N', 'NZ']
    else:
        raise ValueError(f'unsupported LYS terminal state: {terminal!r}')

    tpl = ResidueTemplate(smiles, link_labels, names)
    elements, orders, formal, polar, open_valences = _template_summary(tpl)
    expected_heavy = dict(LYS_HEAVY)
    if terminal == 'cterm':
        expected_heavy['OXT'] = 'O'
    if (
        elements != expected_heavy
        or formal != expected_formal
        or polar != expected_polar
        or open_valences != expected_open
    ):
        raise ValueError(f'constructed LYS ({terminal}) crosslink template failed verification')
    return tpl, elements, orders, formal, polar


def _next_template_code(used_resnames):
    for i in range(1, 100):
        code = f'X{i:02d}'
        if code not in used_resnames:
            used_resnames.add(code)
            return code
    raise ValueError('exhausted synthetic crosslink template residue codes')


def _reserved_resnames(used_in_pdb):
    from meeko.polymer import ResidueChemTemplates

    defaults = ResidueChemTemplates.create_from_defaults()
    reserved = set(used_in_pdb)
    reserved.update(defaults.residue_templates)
    reserved.update(defaults.ambiguous)
    return reserved


def _detect_peptide_neighbors(site, polymer_segments, sites, records):
    """Determine terminal state and exact same-chain peptide neighbor serials without crossing TER."""
    amap = sites[site]
    if 'N' not in amap or 'C' not in amap:
        raise ValueError(f'{site}: missing backbone N or C atom')
    n_serial, c_serial = amap['N'], amap['C']
    has_oxt = 'OXT' in amap

    loc = None
    for seg in polymer_segments:
        if site in seg:
            loc = (seg, seg.index(site))
            break
    if loc is None:
        raise ValueError(f'{site}: linked protein residue not found in ATOM polymer segment')
    seg, idx = loc
    chain = site[4]

    prev_c = None
    if idx > 0:
        prev_site = seg[idx - 1]
        if prev_site[4] == chain and 'C' in sites[prev_site]:
            cand = sites[prev_site]['C']
            d = math.dist(pi.xyz(records[cand]), pi.xyz(records[n_serial]))
            if PEPTIDE_RANGE_A[0] <= d <= PEPTIDE_RANGE_A[1]:
                prev_c = cand

    next_n = None
    if idx + 1 < len(seg):
        next_site = seg[idx + 1]
        if next_site[4] == chain and 'N' in sites[next_site]:
            cand = sites[next_site]['N']
            d = math.dist(pi.xyz(records[c_serial]), pi.xyz(records[cand]))
            if PEPTIDE_RANGE_A[0] <= d <= PEPTIDE_RANGE_A[1]:
                next_n = cand

    if has_oxt and next_n is not None:
        raise ValueError(f'{site}: conflicting OXT on residue with C-terminal peptide neighbor')
    if prev_c is not None and next_n is not None:
        terminal = 'internal'
    elif prev_c is None and next_n is not None and not has_oxt:
        terminal = 'nterm'
    elif prev_c is not None and next_n is None and has_oxt:
        terminal = 'cterm'
    else:
        raise ValueError(
            f'{site}: unsupported or incomplete backbone terminal state '
            f'(prev_c={prev_c is not None}, next_n={next_n is not None}, has_oxt={has_oxt})'
        )
    return terminal, prev_c, next_n


def _validate_partner(
    site,
    expected_resname,
    link_atom,
    linker_serial,
    polymer_segments,
    sites,
    site_lines,
    records,
    adj,
    claimed_partners,
):
    if site in claimed_partners:
        raise ValueError(f'{site}: protein residue already claimed by another crosslink')
    if site[:3].strip() != expected_resname:
        raise ValueError(f'{site}: expected {expected_resname} crosslink partner, got {site[:3].strip()}')
    indices = site_lines[site]
    if indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError(f'{site}: non-contiguous partner residue records')

    terminal, prev_c, next_n = _detect_peptide_neighbors(site, polymer_segments, sites, records)
    amap = sites[site]
    heavy_map, h_map = {}, {}
    charge_annotations = {}
    for atom_name, serial in amap.items():
        line = records[serial]
        elem = line[76:78].strip().upper()
        occ = float(line[54:60])
        charge_col = line[78:80].strip()
        if not line.startswith('ATOM  ') or not 0.0 < occ <= 1.0:
            raise ValueError(f'{site}: invalid record type or occupancy on {atom_name}')
        if charge_col:
            # Stock PB2 PDBs carry generic '1+' on every LYS NZ (just as on every HIS ND1).
            # Never alter charges to force a fit; allow only stock '1+' on LYS NZ and record it.
            if expected_resname == 'LYS' and atom_name == 'NZ' and charge_col == '1+':
                charge_annotations[atom_name] = charge_col
            else:
                raise ValueError(
                    f'{site}: unexpected formal charge annotation {charge_col!r} on {atom_name}'
                )
        if elem == 'H':
            h_map[atom_name] = serial
        else:
            heavy_map[atom_name] = serial

    expected_heavy = dict(CYS_HEAVY if expected_resname == 'CYS' else LYS_HEAVY)
    if terminal == 'cterm':
        expected_heavy['OXT'] = 'O'
    if set(heavy_map) != set(expected_heavy):
        raise ValueError(f'{site}: incomplete or modified {expected_resname} heavy atoms')
    for atom_name, serial in heavy_map.items():
        if records[serial][76:78].strip().upper() != expected_heavy[atom_name]:
            raise ValueError(f'{site}: element mismatch on {atom_name}')

    # Validate external CONECTs on partner heavy atoms.
    for atom_name, serial in heavy_map.items():
        ext = [nb for nb in adj[serial] if records[nb][17:27] != site]
        if atom_name == link_atom:
            if ext != [linker_serial]:
                raise ValueError(f'{site}: unexpected external CONECT on {link_atom}')
        elif atom_name == 'N' and prev_c is not None and ext == [prev_c]:
            continue
        elif atom_name == 'C' and next_n is not None and ext == [next_n]:
            continue
        elif ext:
            raise ValueError(f'{site}: unexpected external CONECT on {atom_name}')

    # Validate observed hydrogens without deleting any.
    allowed_h = (CYS_H_PARENTS if expected_resname == 'CYS' else LYS_H_PARENTS)[terminal]
    nz_hs = []
    for h_name, h_serial in h_map.items():
        if expected_resname == 'CYS' and h_name == 'HG':
            raise ValueError(f'{site}: conflicting observed thiol hydrogen HG on crosslinked CYS SG')
        if h_name not in allowed_h:
            raise ValueError(f'{site}: unexpected observed hydrogen {h_name} for {expected_resname} ({terminal})')
        parent_name = allowed_h[h_name]
        if expected_resname == 'LYS' and parent_name == 'NZ':
            nz_hs.append(h_name)
        exp_parent = heavy_map[parent_name]
        if any(records[nb][17:27] != site for nb in adj[h_serial]):
            raise ValueError(f'{site}: external CONECT on hydrogen {h_name}')
        if adj[h_serial] and adj[h_serial] != {exp_parent}:
            raise ValueError(f'{site}: hydrogen {h_name} CONECT disagrees with parent {parent_name}')
        h_dist = math.dist(pi.xyz(records[h_serial]), pi.xyz(records[exp_parent]))
        if not H_BOND_RANGE_A[0] <= h_dist <= H_BOND_RANGE_A[1]:
            raise ValueError(f'{site}: unexpected H bond length {h_dist:.3f} A for {h_name}')
    if expected_resname == 'LYS' and len(nz_hs) > 1:
        raise ValueError(f'{site}: excess observed hydrogens {sorted(nz_hs)} on amide-linked LYS NZ')

    claimed_partners.add(site)
    return dict(
        site=site,
        resname=expected_resname,
        terminal=terminal,
        link_atom=link_atom,
        heavy_map=heavy_map,
        prev_c=prev_c,
        next_n=next_n,
        charge_annotations=charge_annotations,
    )


def assemble_checked(data: bytes, root: Path):
    """Only publish models consistent with every explicit partner charge."""
    view, templates, decisions = assemble(data, root)
    for site in decisions:
        for partner in site['partners']:
            for name, annotation in partner['source_charge_annotations'].items():
                charge = int(annotation[-1] + annotation[:-1])
                if partner['formal'].get(name, 0) != charge:
                    raise ValueError(f"{partner['site']} {name}: explicit charge {annotation} "
                                     'conflicts with crosslink template')
    return view, templates, decisions


def assemble(data: bytes, root: Path):
    """Build a Meeko-only view preserving each protein residue and linker as its own template.

    Returns (data, {}, []) unchanged when no supported crosslink residue is present.
    """
    text = data.decode('ascii')
    lines = text.splitlines(True)

    if not any(
        line.startswith(('ATOM  ', 'HETATM')) and line[17:20].strip() in SUPPORTED_LINKERS
        for line in lines
    ):
        return data, {}, []

    sites = defaultdict(dict)
    site_lines = defaultdict(list)
    reskey_to_site = {}
    site_order = []
    records = {}
    links = set()
    used_resnames = set()
    polymer_segments = []
    current_seg = []

    for lineno, line in enumerate(lines, 1):
        if not line.rstrip('\r\n').isprintable():
            raise ValueError(f'control character on PDB line {lineno}')
        if line.startswith(('MODEL ', 'ENDMDL')):
            raise ValueError('select a single PDB model before crosslink assembly')
        if line.startswith(('LINK  ', 'MODRES', 'ANISOU', 'SSBOND')):
            raise ValueError('extra linkage metadata requires review')
        if line.startswith('TER'):
            if current_seg:
                polymer_segments.append(current_seg)
                current_seg = []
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
        if (
            serial <= 0
            or serial in records
            or not atom_name
            or atom_name in sites.get(site, ())
            or line[16] != ' '
            or not elem.isalpha()
            or elem in ('D', 'T')
            or not all(map(math.isfinite, pos))
        ):
            raise ValueError(f'ambiguous PDB atom, altloc, isotope, or serial on line {lineno}')
        if site not in sites:
            site_order.append(site)
            if line.startswith('ATOM  '):
                current_seg.append(site)
        reskey = line[21:27]
        if reskey in reskey_to_site and reskey_to_site[reskey] != site:
            raise ValueError(f'ambiguous residue name at {reskey!r}')
        reskey_to_site[reskey] = site
        sites[site][atom_name] = serial
        site_lines[site].append(lineno)
        records[serial] = line
        used_resnames.add(resname)

    if current_seg:
        polymer_segments.append(current_seg)

    linker_sites = [site for site in site_order if site[:3].strip() in SUPPORTED_LINKERS]
    linker_site_set = set(linker_sites)

    adj = defaultdict(set)
    for a, b in links:
        if a not in records or b not in records:
            if a in records and records[a][17:27] in linker_site_set:
                raise ValueError(f'unresolved CONECT partner for crosslink atom {a}')
            if b in records and records[b][17:27] in linker_site_set:
                raise ValueError(f'unresolved CONECT partner for crosslink atom {b}')
            continue
        adj[a].add(b)
        adj[b].add(a)

    needed_linkers = sorted({site[:3].strip() for site in linker_sites})
    ccd_map = {name: ccd_linker(root, name) for name in needed_linkers}
    reserved = _reserved_resnames(used_resnames)

    templates = {}
    template_cache = {}  # key -> (tag, tpl, elements, orders, formal, polar)
    replace_site = {}    # site -> tag
    reorder_linker = {}  # site -> ordered list of source serials
    claimed_partners = set()
    decisions = []

    def get_or_register(cache_key, builder):
        if cache_key in template_cache:
            return template_cache[cache_key]
        tag = _next_template_code(reserved)
        tpl, elements, orders, formal, polar = builder()
        templates[tag] = tpl
        val = (tag, tpl, elements, orders, formal, polar)
        template_cache[cache_key] = val
        return val

    for site in linker_sites:
        resname = site[:3].strip()
        ccd = ccd_map[resname]
        indices = site_lines[site]
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(f'{site}: non-contiguous crosslink residue records')

        amap = sites[site]
        heavy_map, h_map = {}, {}
        for atom_name, serial in amap.items():
            line = records[serial]
            elem = line[76:78].strip().upper()
            occ = float(line[54:60])
            if not line.startswith('HETATM') or line[78:80].strip() or not 0.0 < occ <= 1.0:
                raise ValueError(f'{site}: invalid record type, charge, or occupancy on {atom_name}')
            if elem == 'H':
                h_map[atom_name] = serial
            else:
                heavy_map[atom_name] = serial

        if set(heavy_map) != set(ccd['heavy']):
            raise ValueError(f'{site}: linker heavy atoms do not match linked CCD {resname}')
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
            raise ValueError(f'{site}: source linker CONECT topology differs from CCD {resname}')
        for a, b in ccd['bonds']:
            d = math.dist(pi.xyz(records[heavy_map[a]]), pi.xyz(records[heavy_map[b]]))
            if not HEAVY_BOND_RANGE_A[0] <= d <= HEAVY_BOND_RANGE_A[1]:
                raise ValueError(f'{site}: internal bond {a}-{b} distance {d:.3f} A out of range')

        # Validate observed hydrogens on linker without deleting any.
        obs_h_counts = defaultdict(int)
        for h_name, h_serial in h_map.items():
            if h_name not in ccd['h_parent']:
                raise ValueError(f'{site}: unexpected or leaving hydrogen {h_name} on linked {resname}')
            p_name = ccd['h_parent'][h_name]
            obs_h_counts[p_name] += 1
            if obs_h_counts[p_name] > ccd['max_h'].get(p_name, 0):
                raise ValueError(f'{site}: excess observed hydrogen {h_name} on linked atom {p_name}')
            exp_parent = heavy_map[p_name]
            if any(records[nb][17:27] != site for nb in adj[h_serial]):
                raise ValueError(f'{site}: external CONECT on hydrogen {h_name}')
            if adj[h_serial] and adj[h_serial] != {exp_parent}:
                raise ValueError(f'{site}: hydrogen {h_name} CONECT disagrees with CCD parent {p_name}')
            h_dist = math.dist(pi.xyz(records[h_serial]), pi.xyz(records[exp_parent]))
            if not H_BOND_RANGE_A[0] <= h_dist <= H_BOND_RANGE_A[1]:
                raise ValueError(f'{site}: unexpected H bond length {h_dist:.3f} A for {h_name}')

        # Collect all external heavy CONECTs from linker.
        ext_links = {}
        for atom_name, serial in heavy_map.items():
            ext = [nb for nb in adj[serial] if records[nb][17:27] != site]
            if ext:
                if len(ext) != 1:
                    raise ValueError(f'{site}: expected single external CONECT on {atom_name}, got {len(ext)}')
                ext_links[atom_name] = ext[0]

        if resname == 'JWG':
            if set(ext_links) != {'C5', 'C1'}:
                raise ValueError(
                    f'{site}: JWG requires explicit two-point CONECTs on C5 and C1 only (got {sorted(ext_links)})'
                )
            c5_partner_serial = ext_links['C5']
            c1_partner_serial = ext_links['C1']
            c5_line, c1_line = records[c5_partner_serial], records[c1_partner_serial]
            if c5_line[12:16].strip() != 'SG':
                raise ValueError(f'{site}: JWG C5 must link to CYS SG (got {c5_line[17:27]}:{c5_line[12:16].strip()})')
            if c1_line[12:16].strip() != 'NZ':
                raise ValueError(f'{site}: JWG C1 must link to LYS NZ (got {c1_line[17:27]}:{c1_line[12:16].strip()})')
            d_cys = math.dist(pi.xyz(records[heavy_map['C5']]), pi.xyz(c5_line))
            d_lys = math.dist(pi.xyz(records[heavy_map['C1']]), pi.xyz(c1_line))
            if not THIOETHER_RANGE_A[0] <= d_cys <= THIOETHER_RANGE_A[1]:
                raise ValueError(f'{site}: JWG C5-SG bond length {d_cys:.3f} A out of range')
            if not AMIDE_RANGE_A[0] <= d_lys <= AMIDE_RANGE_A[1]:
                raise ValueError(f'{site}: JWG C1-NZ bond length {d_lys:.3f} A out of range')

            p_cys = _validate_partner(
                c5_line[17:27], 'CYS', 'SG', heavy_map['C5'],
                polymer_segments, sites, site_lines, records, adj, claimed_partners,
            )
            p_lys = _validate_partner(
                c1_line[17:27], 'LYS', 'NZ', heavy_map['C1'],
                polymer_segments, sites, site_lines, records, adj, claimed_partners,
            )

            l_tag, l_tpl, _, l_orders, l_formal, l_polar = get_or_register(
                ('JWG',), lambda c=ccd: _build_jwg_template(c)
            )
            cys_tag, _, _, cys_orders, cys_formal, cys_polar = get_or_register(
                ('CYS', p_cys['terminal'], 'xlink_jwg_cys_sg'),
                lambda term=p_cys['terminal']: _build_cys_template(term, 'xlink_jwg_cys_sg'),
            )
            lys_tag, _, _, lys_orders, lys_formal, lys_polar = get_or_register(
                ('LYS', p_lys['terminal'], 'xlink_jwg_lys_nz'),
                lambda term=p_lys['terminal']: _build_lys_template(term, 'xlink_jwg_lys_nz'),
            )

            partner_specs = [
                (p_cys, cys_tag, cys_orders, cys_formal, cys_polar, 'C5', d_cys),
                (p_lys, lys_tag, lys_orders, lys_formal, lys_polar, 'C1', d_lys),
            ]
        else:
            # RF6: double CYS SG -- RF6 C / C7
            if set(ext_links) != {'C', 'C7'}:
                raise ValueError(
                    f'{site}: RF6 requires explicit two-point CONECTs on C and C7 only (got {sorted(ext_links)})'
                )
            partner_specs = []
            l_tag, l_tpl, _, l_orders, l_formal, l_polar = get_or_register(
                ('RF6',), lambda c=ccd: _build_rf6_template(c)
            )
            for linker_atom in ('C', 'C7'):
                p_serial = ext_links[linker_atom]
                p_line = records[p_serial]
                if p_line[12:16].strip() != 'SG':
                    raise ValueError(
                        f'{site}: RF6 {linker_atom} must link to CYS SG '
                        f'(got {p_line[17:27]}:{p_line[12:16].strip()})'
                    )
                dist = math.dist(pi.xyz(records[heavy_map[linker_atom]]), pi.xyz(p_line))
                if not THIOETHER_RANGE_A[0] <= dist <= THIOETHER_RANGE_A[1]:
                    raise ValueError(f'{site}: RF6 {linker_atom}-SG bond length {dist:.3f} A out of range')
                p_info = _validate_partner(
                    p_line[17:27], 'CYS', 'SG', heavy_map[linker_atom],
                    polymer_segments, sites, site_lines, records, adj, claimed_partners,
                )
                cys_tag, _, _, cys_orders, cys_formal, cys_polar = get_or_register(
                    ('CYS', p_info['terminal'], 'xlink_rf6_cys_sg'),
                    lambda term=p_info['terminal']: _build_cys_template(term, 'xlink_rf6_cys_sg'),
                )
                partner_specs.append((p_info, cys_tag, cys_orders, cys_formal, cys_polar, linker_atom, dist))

        replace_site[site] = l_tag
        # Emit linker heavy atoms in template order (keeping original serials/coords)
        # followed by any observed H in source order so terminal O3/O4 matching is deterministic.
        ordered_heavy = [heavy_map[n] for n in l_tpl.atom_names if n in heavy_map]
        ordered_h = [s for n, s in amap.items() if n in h_map]
        reorder_linker[site] = ordered_heavy + ordered_h

        partner_decisions = []
        link_decisions = []
        for p_info, p_tag, p_orders, p_formal, p_polar, linker_atom, dist in partner_specs:
            replace_site[p_info['site']] = p_tag
            partner_decisions.append(dict(
                site=p_info['site'],
                resname=p_info['resname'],
                tag=p_tag,
                terminal=p_info['terminal'],
                link_atom=p_info['link_atom'],
                linker_atom=linker_atom,
                distance_A=round(dist, 6),
                serials=dict(p_info['heavy_map']),
                orders=[[a, b, order] for (a, b), order in sorted(p_orders.items())],
                formal=dict(p_formal),
                polar=list(p_polar),
                prev_c_serial=p_info['prev_c'],
                next_n_serial=p_info['next_n'],
                source_charge_annotations=dict(p_info['charge_annotations']),
            ))
            link_decisions.append(dict(
                partner_site=p_info['site'],
                partner_atom=p_info['link_atom'],
                partner_serial=p_info['heavy_map'][p_info['link_atom']],
                linker_site=site,
                linker_atom=linker_atom,
                linker_serial=heavy_map[linker_atom],
                order='single',
                distance_A=round(dist, 6),
            ))

        decisions.append(dict(
            policy=POLICY,
            linker=dict(
                site=site,
                resname=resname,
                tag=l_tag,
                ccd={resname: ccd['sha256']},
                serials=dict(heavy_map),
                orders=[[a, b, order] for (a, b), order in sorted(l_orders.items())],
                formal=dict(l_formal),
                polar=list(l_polar),
            ),
            partners=partner_decisions,
            links=link_decisions,
        ))

    # Build Meeko-only PDB view preserving original serials, coordinates, and CONECTs.
    emitted_linkers = set()
    result = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            site = line[17:27]
            if site in reorder_linker:
                if site not in emitted_linkers:
                    emitted_linkers.add(site)
                    tag = replace_site[site]
                    for s in reorder_linker[site]:
                        rec = records[s]
                        result.append(rec[:17] + tag + rec[20:])
                continue
            if site in replace_site:
                result.append(line[:17] + replace_site[site] + line[20:])
                continue
        result.append(line)

    return ''.join(result).encode('ascii'), templates, decisions


def _check_monomer_export(label, rec, serial_map, bonds, metadata, parents, expected_external_edges):
    ids = {}
    for name, src_serial in rec['serials'].items():
        if src_serial not in serial_map:
            raise ValueError(f'{label}: missing exported heavy serial for {name} (source {src_serial})')
        ids[name] = serial_map[src_serial]
    heavy = set(ids.values())
    if len(heavy) != len(ids):
        raise ValueError(f'{label}: non-injective heavy serial mapping')

    # Verify exact internal heavy bond topology and orders.
    expected_internal = {edge(ids[a], ids[b]): (order, False) for a, b, order in rec['orders']}
    observed_internal = {e: v for e, v in bonds.items() if set(e) <= heavy}
    if expected_internal != observed_internal:
        names = {i: n for n, i in ids.items()}
        diff = [
            (names[i], names[j], expected_internal.get((i, j)), observed_internal.get((i, j)))
            for i, j in sorted(expected_internal.keys() | observed_internal.keys())
            if expected_internal.get((i, j)) != observed_internal.get((i, j))
        ]
        raise ValueError(f'{label}: internal heavy bond mismatch: {diff}')

    # Verify exact formal charges and zero isotopes.
    observed_formal = {}
    for name, out_serial in ids.items():
        if out_serial not in metadata:
            raise ValueError(f'{label}: missing exported metadata for {name} (serial {out_serial})')
        charge, isotope = metadata[out_serial]
        if isotope:
            raise ValueError(f'{label}: unexpected isotope {isotope} on {name}')
        if charge:
            observed_formal[name] = charge
    if observed_formal != rec['formal']:
        raise ValueError(f'{label}: formal charge mismatch (expected {rec["formal"]}, got {observed_formal})')

    # Verify exact polar-H parents.
    observed_polar = sorted(p for p in parents.values() if p in heavy)
    expected_polar = sorted(ids[n] for n in rec['polar'])
    if observed_polar != expected_polar:
        raise ValueError(f'{label}: polar hydrogen assignment mismatch')

    # Verify exact external heavy bonds (inter-monomer crosslinks + peptide neighbors).
    observed_external = {}
    for (i, j), val in bonds.items():
        if (i in heavy) != (j in heavy) and i not in parents and j not in parents:
            observed_external[edge(i, j)] = val
    expected_external = {edge(a, b): ('single', False) for a, b in expected_external_edges}
    if observed_external != expected_external:
        raise ValueError(
            f'{label}: external heavy bond mismatch '
            f'(expected {sorted(expected_external)}, got {sorted(observed_external)})'
        )

    rec['output_serials'] = ids
    return ids


def validate(decisions, serial_map, bonds, metadata, parents):
    """Verify exported linker and partner graphs, charges, polar H, and peptide/crosslink edges."""
    for rec in decisions:
        linker = rec['linker']
        linker_site = linker['site']

        expected_linker_ext = []
        for link in rec['links']:
            p_src, l_src = link['partner_serial'], link['linker_serial']
            if p_src not in serial_map or l_src not in serial_map:
                raise ValueError(f'{linker_site}: missing exported crosslink endpoint serial')
            expected_linker_ext.append(edge(serial_map[p_src], serial_map[l_src]))

        _check_monomer_export(
            f'crosslink linker {linker_site}',
            linker,
            serial_map,
            bonds,
            metadata,
            parents,
            expected_linker_ext,
        )

        for partner in rec['partners']:
            p_site = partner['site']
            link_entry = next(
                (lk for lk in rec['links'] if lk['partner_site'] == p_site),
                None,
            )
            if link_entry is None:
                raise ValueError(f'{p_site}: missing crosslink record')
            p_ext = [edge(serial_map[link_entry['partner_serial']], serial_map[link_entry['linker_serial']])]
            if partner['prev_c_serial'] is not None:
                if partner['prev_c_serial'] not in serial_map:
                    raise ValueError(f'{p_site}: missing exported N-neighbor C serial')
                p_ext.append(edge(serial_map[partner['serials']['N']], serial_map[partner['prev_c_serial']]))
            if partner['next_n_serial'] is not None:
                if partner['next_n_serial'] not in serial_map:
                    raise ValueError(f'{p_site}: missing exported C-neighbor N serial')
                p_ext.append(edge(serial_map[partner['serials']['C']], serial_map[partner['next_n_serial']]))

            _check_monomer_export(
                f'crosslink partner {p_site}',
                partner,
                serial_map,
                bonds,
                metadata,
                parents,
                p_ext,
            )
