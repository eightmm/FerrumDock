"""Narrow experimental component templates. No distance-only crosslinks."""
from collections import defaultdict
import math

import meeko_offline as pi
from linked_plp import edge

# Parent and partner residues, crosslink atom names, acceptable observed lengths,
# side-chain continuation beyond CB, atom names, nonzero formal charges.
ADDUCTS = {
    'SGM': ('CYS', 'SG', 'S1', (1.85, 2.20), 'SSC([H])([H])C([H])(O[H])C([H])([H])O[H]',
            'SG S1 C1 H11 H12 C2 H2 O2 HO2 C3 H31 H32 O3 HO3', {}),
    'FFQ': ('CYS', 'SG', 'C1', (1.65, 1.95), 'SC([H])(C([H])([H])[H])C([H])(O[H])P(=O)([O-])[O-]',
            'SG C1 H1 C3 H31 H32 H33 C2 H2 O1 HO1 P1 O3 O2 O4', {'O2': -1, 'O4': -1}),
    'LAC': ('TYR', 'OH', 'C2', (1.27, 1.55),
            'c1c([H])c([H])c(OC(O[H])(C([H])([H])[H])C(=O)[O-])c([H])c1[H]',
            'CG CD1 HD1 CE1 HE1 CZ OH C2 O2 HO2 C3 H31 H32 H33 C1 O1 OXT CE2 HE2 CD2 HD2', {'OXT': -1}),
}
FINGERPRINTS = {
    'TYS': '12de5124ea078d1f61f58634078764e08b33dcdc4f6c58a6ccc52f2bb1f10978',
    'GLC': '07eedff69de20c995d0aaf1f582bc6b9ecbf63bd6b4702dbb5141dcb3ab0f260',
    'FRU': '703e377c5b9ececb7d03266cbe4d49b0fa9c2eacc1f975d09613afee12f165ad',
    'FMT': 'e560b138d397db4cb201c07b0d7693f7767aaaff832b2e490063fad2330d38aa',
    'SGM': 'ad8b21259ebfa500d42e0c0c4835db83ce438a9db00f9065f0b9b2ac6738c05a',
    'FFQ': '89c7a79273d70244a9c7eb2f5395cf245a4f5ec104d2678bf1ee65d1ddda4865',
    'LAC': '5cca9a107b7ac1f26ac1661727c555bf917288a1bc35a84b59eb7a8aab7386c5',
}


def _adduct_template(comp, root):
    from meeko.polymer import ResidueTemplate
    import gemmi
    parent, left, right, _, suffix, rest, _ = ADDUCTS[comp]
    data = (root / 'ccd' / (comp + '.cif')).read_bytes()
    if pi.sha256(data) != FINGERPRINTS[comp]:
        raise ValueError(f'unqualified CCD revision: {comp}')
    block = gemmi.cif.read_string(data).sole_block()
    # LAC uses the older PDB labels in these records. Require the exact
    # element and adjacency graph after translating only this component.
    rename = {'C': 'C1', 'CA': 'C2', 'CB': 'C3', 'O': 'O1', 'OHN': 'O2'} if comp == 'LAC' else {}
    elems = {rename.get(n, n): e for n, e in block.find('_chem_comp_atom.', ['atom_id', 'type_symbol']) if e != 'H'}
    bonds = {}
    for a, b, order in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order']):
        a, b = rename.get(a, a), rename.get(b, b)
        if a in elems and b in elems:
            bonds[edge(a, b)] = {'SING': 'single', 'DOUB': 'double'}[order]
    names = ('C O CA HA N H CB HB3 HB2 ' + rest).split()
    tpl = ResidueTemplate('C(=O)C([H])(N[H])C([H])([H])' + suffix, {0: 'C-term', 4: 'N-term'}, names)
    if not elems.keys() <= set(names):
        raise ValueError('CCD component names not represented')
    parent_tpl = pi.ResidueChemTemplates.create_from_defaults().residue_templates[parent]
    _, parent_graph, _ = _graph(parent_tpl)
    actual, graph, _ = _graph(tpl)
    if graph != {**parent_graph, **bonds, edge(left, right): 'single'} or any(actual[n] != e for n, e in elems.items()):
        raise ValueError(f'invalid CCD or parent template graph for {comp}')
    return tpl, elems


def _graph(tpl):
    names = tpl.atom_names
    elements = {names[a.GetIdx()]: a.GetSymbol() for a in tpl.mol.GetAtoms() if a.GetAtomicNum() != 1}
    graph, parents = pi.graph_from(tpl.mol, dict(enumerate(range(len(names)))))
    orders = {edge(names[i], names[j]): o for (i, j), (o, _) in graph.items()
              if names[i] in elements and names[j] in elements}
    polar = sorted(names[i] for i in parents.values() if elements[names[i]] != 'C')
    return elements, orders, polar


def _sulfotyrosine(root, source, records):
    """Internal TYS, explicit sulfate proton only. Match all CCD H parents."""
    import gemmi
    from meeko.polymer import ResidueTemplate
    data = (root / 'ccd/TYS.cif').read_bytes()
    if pi.sha256(data) != FINGERPRINTS['TYS']:
        raise ValueError('unqualified TYS CCD')
    block = gemmi.cif.read_string(data).sole_block()
    elements = {n: e for n, e in block.find('_chem_comp_atom.', ['atom_id', 'type_symbol'])
                if n not in ('H2', 'OXT', 'HXT')}
    if set(source) != set(elements):
        raise ValueError('requires complete internal TYS with explicit HO3')
    for name, serial in source.items():
        line = records[serial]
        if (not line.startswith('ATOM  ') or line[76:78].strip() != elements[name]
                or line[78:80].strip() or not 0 < float(line[54:60]) <= 1):
            raise ValueError('untrusted TYS record')
    expected = {}
    for a, b, order, aromatic in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order', 'pdbx_aromatic_flag']):
        if a not in elements or b not in elements:
            continue
        length = math.dist(pi.xyz(records[source[a]]), pi.xyz(records[source[b]]))
        lo, hi = (0.7, 1.2) if 'H' in (elements[a], elements[b]) else (1.1, 1.85)
        if not lo <= length <= hi:
            raise ValueError(f'TYS {a}-{b} distance out of range')
        expected[edge(a, b)] = 'aromatic' if aromatic == 'Y' else {'SING': 'single', 'DOUB': 'double'}[order]
    names = 'C O CA HA N H CB HB3 HB2 CG CD1 HD1 CE1 HE1 CZ OH S O1 O2 O3 HO3 CE2 HE2 CD2 HD2'.split()
    tpl = ResidueTemplate('C(=O)C([H])(N[H])C([H])([H])c1c([H])c([H])c(OS(=O)(=O)O[H])c([H])c1[H]',
                          {0: 'C-term', 4: 'N-term'}, names)
    graph, _ = pi.graph_from(tpl.mol, dict(enumerate(range(len(names)))))
    if {edge(names[i], names[j]): v[0] for (i, j), v in graph.items()} != expected:
        raise ValueError('TYS template differs from CCD')
    return tpl, {n: i for n, i in source.items() if elements[n] != 'H'}


def _zwitterion(name):
    from meeko.polymer import ResidueTemplate
    if name == 'GLY':
        suffix, names = '([H])[H]', 'HA2 HA3'
    else:
        suffix, names = '([H])C([H])([H])[H]', 'HA CB HB1 HB2 HB3'
    return ResidueTemplate('[N+]([H])([H])([H])C(C(=O)[O-])' + suffix, {},
                           ('N H1 H2 H3 CA C O OXT ' + names).split())


def _sucrose(root):
    """GLC C1 – FRU O2 explicitly connected; no other glycosidic linkage."""
    import gemmi
    from meeko.polymer import ResidueTemplate
    elements, required = {}, {}
    for name, prefix in [('GLC', 'G'), ('FRU', 'F')]:
        data = (root / 'ccd' / (name + '.cif')).read_bytes()
        if pi.sha256(data) != FINGERPRINTS[name]:
            raise ValueError('unqualified sugar CCD')
        block = gemmi.cif.read_string(data).sole_block()
        for atom, elem in block.find('_chem_comp_atom.', ['atom_id', 'type_symbol']):
            if elem != 'H' and (name, atom) != ('GLC', 'O1'):
                elements[prefix + atom] = elem
        for a, b, order in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order']):
            if prefix + a in elements and prefix + b in elements:
                if order != 'SING':
                    raise ValueError('unexpected sugar bond order')
                required[edge(prefix + a, prefix + b)] = 'single'
    required[edge('GC1', 'FO2')] = 'single'
    text = ('C1([H])(OC2(C([H])([H])O[H])C([H])(O[H])C([H])(O[H])C([H])(C([H])([H])O[H])O2)'
            'C([H])(O[H])C([H])(O[H])C([H])(O[H])C([H])(C([H])([H])O[H])O1')
    names = ('GC1 H1 FO2 FC2 FC1 H2 H3 FO1 H4 FC3 H5 FO3 H6 FC4 H7 FO4 H8 FC5 H9 FC6 H10 H11 FO6 H12 FO5 '
             'GC2 H13 GO2 H14 GC3 H15 GO3 H16 GC4 H17 GO4 H18 GC5 H19 GC6 H20 H21 GO6 H22 GO5').split()
    tpl = ResidueTemplate(text, {}, names)
    if _graph(tpl)[:2] != (elements, required):
        raise ValueError('sucrose graph differs from CCD')
    return tpl


def assemble(data, root, *, kdo=None):
    lines = data.decode('ascii').splitlines(True)
    sites, records, edges = defaultdict(dict), {}, set()
    for line in lines:
        if line.startswith('CONECT'):
            i = int(line[6:11])
            edges.update(edge(i, int(line[k:k+5])) for k in range(11, len(line.rstrip()), 5) if line[k:k+5].strip())
        if line.startswith(('ATOM  ', 'HETATM')):
            s, site, name = int(line[6:11]), line[17:27], line[12:16].strip()
            if s in records or name in sites[site] or line[16] != ' ':
                raise ValueError('ambiguous atom or site for component preparation')
            sites[site][name] = s
            records[s] = line
    tags, templates, decisions, moved, extra = {}, {}, [], set(), {}
    reviewed = {}
    if kdo:
        import fdprep_kdo
        for sg, c2 in kdo['sg_c2']:
            if (sg not in records or c2 not in records or records[sg][12:20] != ' SG  CYS'
                    or records[c2][12:20] != ' C2  KDO' or any(sg in e for e in edges)):
                raise ValueError('KDO assignment must name unlinked CYS.SG and KDO.C2')
            reviewed[c2] = sg
    for site, source in sites.items():
        comp = site[:3]
        ids = set(source.values())
        links = [pair for pair in edges if len(ids.intersection(pair)) == 1]
        if kdo and comp == 'KDO':
            if source.get('C2') not in reviewed or links:
                raise ValueError('unassigned or already linked KDO')
            sg = reviewed.pop(source['C2'])
            target, tag, charges = records[sg][17:27], 'XKD', {'O1B': -1}
            if target in tags:
                raise ValueError('multiple adducts at CYS')
            tpl, mapping = fdprep_kdo.build(root, comp, sites[target], source, records)
            moved.update(ids)
            extra[list(sites[target].values())[-1]] = [source[n] for n in tpl.atom_names if n in source]
        elif kdo and comp == 'CSO':
            if any(ids.intersection(e) for e in edges):
                raise ValueError('explicit CSO connections require review')
            target, tag, charges = site, 'XSO', {}
            tpl, mapping = fdprep_kdo.build(root, comp, {}, source, records)
        elif comp == 'TYS':
            if any(ids.intersection(e) for e in edges):
                raise ValueError('explicit TYS connectivity requires review')
            target, tag, charges = site, 'XTY', {}
            tpl, mapping = _sulfotyrosine(root, source, records)
        elif comp == 'FMT' and not links and set(source) == {'C', 'H', 'O1', 'O2', 'HO2'}:
            from meeko.polymer import ResidueTemplate
            if pi.sha256((root / 'ccd/FMT.cif').read_bytes()) != FINGERPRINTS['FMT']:
                raise ValueError('unqualified formic acid CCD')
            target, tag, charges = site, 'XFA', {}
            tpl = ResidueTemplate('C([H])(=O)O[H]', {}, ['C', 'H', 'O1', 'O2', 'HO2'])
            expected = {edge(source[a], source[b]) for a, b in [('C', 'O1'), ('C', 'O2'), ('C', 'H'), ('O2', 'HO2')]}
            if expected != {e for e in edges if ids.intersection(e)}:
                raise ValueError('unverified formic acid connectivity')
            if any(records[source[n]][76:78].strip() != 'H' for n in ('H', 'HO2')):
                raise ValueError('invalid formic acid hydrogen identity')
            mapping = {k: source[k] for k in ('C', 'O1', 'O2')}
        elif comp == 'GLC' and len(links) == 1 and source.get('C1') in links[0]:
            oxygen, = set(links[0]) - ids
            other = records[oxygen][17:27]
            if other[:3] != 'FRU' or sites[other].get('O2') != oxygen:
                continue
            target, tpl, charges, tag = site, _sucrose(root), {}, 'XSU'
            mapping = {p + n: i for p, g in [('G', source), ('F', sites[other])] for n, i in g.items()}
            expected = {edge(mapping[a], mapping[b]) for a, b in _graph(tpl)[1] if a in mapping and b in mapping}
            if expected != {e for e in edges if set(mapping.values()).intersection(e)}:
                raise ValueError('unexpected disaccharide connectivity')
            length = math.dist(pi.xyz(records[oxygen]), pi.xyz(records[source['C1']]))
            if not 1.25 <= length <= 1.60:
                raise ValueError('unexpected glycosidic bond length')
            moved.update(sites[other].values())
            extra[list(source.values())[-1]] = list(sites[other].values())
        elif comp in ADDUCTS and links:
            parent, left, right, limits, _, _, charges = ADDUCTS[comp]
            if len(links) != 1 or source.get(right) not in links[0]:
                raise ValueError('unexpected extra or misplaced component linkage')
            anchor, = set(links[0]) - ids
            if anchor not in records:
                raise ValueError('dangling crosslink')
            target = records[anchor][17:27]
            if target[:3] != parent or sites[target].get(left) != anchor or target in tags:
                raise ValueError('invalid adduct parent')
            tpl, partner = _adduct_template(comp, root)
            if set(source) != set(partner) or set(source).intersection(sites[target]):
                raise ValueError('adduct site not an exact heavy component')
            length = math.dist(pi.xyz(records[anchor]), pi.xyz(records[source[right]]))
            if not limits[0] <= length <= limits[1]:
                raise ValueError('invalid adduct link length')
            mapping = {**sites[target], **source}
            tag = {'LAC': 'XLA', 'SGM': 'XSG', 'FFQ': 'XFQ'}[comp]
            moved.update(ids)
            # Meeko matches equivalent terminal oxygens by traversal order.
            # Present the partner in template order (FFQ O3 precedes O2),
            # keeping source serials/coordinates and verifying every order below.
            extra[list(sites[target].values())[-1]] = [source[n] for n in tpl.atom_names if n in source]
        elif comp in ('GLY', 'ALA') and 'OXT' in source and not links and 'N' in source:
            # Do not relabel a standard C-terminal residue or coordinated ligand.
            positions = [pi.xyz(records[s]) for s in ids]
            if any(min(math.dist(pi.xyz(l), p) for p in positions) < 2.5 for i, l in records.items()
                   if i not in ids and l[76:78].strip() != 'H'):
                continue
            target = site
            tpl, mapping = _zwitterion(comp), source
            charges = {'N': 1, 'OXT': -1}
            tag = 'XGL' if comp == 'GLY' else 'XAL'
        else:
            continue
        if any(l.startswith(('LINK  ', 'SSBOND', 'MODRES', 'ANISOU')) for l in lines):
            raise ValueError('additional component connectivity metadata requires review')
        if any(s[:3] == tag for s in sites):
            raise ValueError('component tag collision')
        elements, orders, polar = _graph(tpl)
        if set(mapping) != set(elements):
            raise ValueError('incomplete or hydrogenated component')
        for name, serial in mapping.items():
            line = records[serial]
            if (line[76:78].strip() != elements[name] or not 0 < float(line[54:60]) <= 1
                    or line[78:80].strip() or line[26] != ' '):
                raise ValueError('element/charge/occupancy ambiguity for adduct or amino acid')
        if site != target:
            expected = {edge(mapping[a], mapping[b]) for a, b in orders if a in source or b in source}
            if tag == 'XKD':
                # This edge is supplied by the reviewed assignment, not CONECT.
                expected.remove(edge(mapping['SG'], mapping['C2']))
            if expected != {e for e in edges if ids.intersection(e)}:
                raise ValueError('adduct connectivity differs from source')
        tags[target] = tag
        templates[tag] = tpl
        decisions.append(dict(site=site, parent=target, serials=mapping, tag=tag, formal=charges,
                              orders=[[a, b, order] for (a, b), order in orders.items()], polar=polar))
    if reviewed:
        raise ValueError('unused KDO link assignment')
    if not decisions:
        return data, templates, decisions
    result = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            s, site = int(line[6:11]), line[17:27]
            if s in moved:
                continue
            if site in tags:
                for i in [s, *extra.get(s, [])]:
                    l = records[i]
                    if tags[site] == 'XSU':
                        atomname = l[17] + l[12:16].strip()
                        l = l[:12] + f' {atomname:<3}' + l[16:]
                    result.append('ATOM  ' + l[6:17] + tags[site] + site[3:] + l[27:])
                continue
        result.append(line)
    return ''.join(result).encode(), templates, decisions


def validate(decisions, serial_map, bonds, metadata, parents):
    for rec in decisions:
        ids = {name: serial_map[i] for name, i in rec['serials'].items()}
        heavy = set(ids.values())
        expected = {edge(ids[a], ids[b]): (order, False) for a, b, order in rec['orders']}
        observed = {e: v for e, v in bonds.items() if set(e) <= heavy}
        if expected != observed:
            names = {i: n for n, i in ids.items()}
            diff = [(names[i], names[j], expected.get((i, j)), observed.get((i, j)))
                    for i, j in sorted(expected.keys() | observed.keys())
                    if expected.get((i, j)) != observed.get((i, j))]
            raise ValueError(f'component output bond mismatch at {rec["site"]}: {diff}')
        external = []
        for (i, j), pair in bonds.items():
            if (i in heavy) != (j in heavy) and i not in parents and j not in parents:
                if pair != ('single', False):
                    raise ValueError('unexpected external bond order')
                external.append(i if i in heavy else j)
        internal = rec['parent'] != rec['site'] or rec.get('tag') in ('XTY', 'XSO')
        wanted = [ids['N'], ids['C']] if internal else []
        if sorted(external) != sorted(wanted):
            raise ValueError('unexpected external component link')
        if {n: metadata[i][0] for n, i in ids.items() if metadata[i][0]} != rec['formal']:
            raise ValueError('component formal charge mismatch')
        if sorted(p for p in parents.values() if p in heavy) != sorted(ids[n] for n in rec['polar']):
            raise ValueError('component hydrogen assignment mismatch')
        rec['output_serials'] = ids
