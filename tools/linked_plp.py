"""Experimental, opt-in Schiff-base template. Do not infer links from distances."""
from collections import defaultdict
import math

import meeko_offline as pi

POLICY = 'llp-iminium-phosphate2-v1'
CCD = {'LLP': '3e414b697f7ed70d6f1e2e82563c9c7983e0112c40beffb6fc1d5cb2e74b83a0',
       'PLP': '51f6577d9a5a5cf987490584eb62084b6bb5d7a8729887bd612af41bc289b2b0'}
LYS = set('N CA C O CB CG CD CE NZ'.split())
ALIASES = {"C2'": 'C2A', "C4'": 'C4A', "C5'": 'C5A', **{f'OP{i}': f'O{i}P' for i in range(1, 5)}}


def edge(a, b):
    return tuple(sorted((a, b)))


def ccd_graph(root, name):
    import gemmi
    data = (root / 'ccd' / (name + '.cif')).read_bytes()
    if pi.sha256(data) != CCD[name]:
        raise ValueError(f'unqualified {name} CCD revision')
    block = gemmi.cif.read_string(data).sole_block()
    def rows(category, columns):
        for row in block.find('_chem_comp_' + category + '.', columns):
            yield [gemmi.cif.as_string(x) for x in row]
    atoms = {ALIASES.get(n, n): e for n, e in rows('atom', ['atom_id', 'type_symbol'])
             if e != 'H' and n != 'OXT'}
    bonds = {}
    for a, b, order, aromatic in rows('bond', ['atom_id_1', 'atom_id_2', 'value_order', 'pdbx_aromatic_flag']):
        a, b = ALIASES.get(a, a), ALIASES.get(b, b)
        if a in atoms and b in atoms:
            bonds[edge(a, b)] = 'aromatic' if aromatic == 'Y' else {'SING': 'single', 'DOUB': 'double'}[order]
    return atoms, bonds


def template(root):
    from meeko.polymer import ResidueTemplate
    atoms, bonds = ccd_graph(root, 'LLP')
    free, free_bonds = ccd_graph(root, 'PLP')
    free.pop('O4A')
    if (free_bonds.pop(edge('O4A', 'C4A')) != 'double' or bonds[edge('NZ', 'C4A')] != 'double'
            or atoms.keys() - free.keys() != LYS or any(atoms[n] != e for n, e in free.items())
            or {k: v for k, v in bonds.items() if set(k) <= free.keys()} != free_bonds):
        raise ValueError('incompatible free and linked PLP graphs')
    # Explicit H except the two peptide link positions. This state differs
    # from isolated neutral CCD LLP: iminium +1, two phosphate oxygens -1.
    smiles = ('C(=O)C([H])(N[H])C([H])([H])C([H])([H])C([H])([H])C([H])([H])'
              '[N+]([H])=C([H])c1c(O[H])c(C([H])([H])[H])nc([H])c1C([H])([H])OP(=O)([O-])[O-]')
    names = ('C O CA HA N H CB HB3 HB2 CG HG2 HG3 CD HD2 HD3 CE HE2 HE3 NZ HZ C4A H4A '
             'C4 C3 O3 HO3 C2 C2A H2A1 H2A2 H2A3 N1 C6 H6 C5 C5A H5A1 H5A2 O4P P O1P O2P O3P').split()
    tpl = ResidueTemplate(smiles, {0: 'C-term', 4: 'N-term'}, names)
    actual = {names[a.GetIdx()]: a.GetSymbol() for a in tpl.mol.GetAtoms() if a.GetAtomicNum() != 1}
    graph, _ = pi.graph_from(tpl.mol, {i: i for i in range(len(names))})
    orders = {edge(names[i], names[j]): order for (i, j), (order, _) in graph.items()
              if names[i] in atoms and names[j] in atoms}
    if actual != atoms or orders != bonds:
        raise ValueError('LLP template disagrees with CCD heavy graph')
    return tpl, atoms, bonds


def assemble(data, root):
    """Meeko-only composite view. The original PDB remains authoritative."""
    lines = data.decode('ascii').splitlines(True)
    sites, records, links = defaultdict(dict), {}, set()
    for line in lines:
        if line.startswith(('LINK  ', 'MODRES', 'ANISOU', 'SSBOND')):
            raise ValueError('extra linkage metadata requires review')
        if line.startswith('CONECT'):
            i = int(line[6:11])
            links.update(edge(i, int(line[k:k+5])) for k in range(11, len(line.rstrip()), 5) if line[k:k+5].strip())
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        n, s, site = line[12:16].strip(), int(line[6:11]), line[17:27]
        if s in records or n in sites[site] or line[16] != ' ':
            raise ValueError('ambiguous PDB site or serial')
        sites[site][n] = s
        records[s] = line
    tpl, elements, orders = template(root)
    insert, replace, decisions = {}, {}, []
    for site, plp in sites.items():
        if site[:3] != 'PLP':
            continue
        ids = set(plp.values())
        if set(plp) != elements.keys() - LYS:
            raise ValueError(f'{site}: not a complete linked PLP; free or incomplete component')
        external = [e for e in links if len(ids.intersection(e)) == 1]
        if len(external) != 1 or plp['C4A'] not in external[0]:
            raise ValueError(f'{site}: expected exactly one explicit C4A link')
        nz, = set(external[0]) - ids
        if nz not in records:
            raise ValueError('unresolved NZ link')
        lys_site = records[nz][17:27]
        lys = sites[lys_site]
        if (lys_site[:3] != 'LYS' or lys_site[4] != site[4] or set(lys) != LYS
                or lys['NZ'] != nz or records[nz][78:80] != '1+' or lys_site in replace):
            raise ValueError('expected a single complete, explicitly charged Lys NZ partner')
        mapping = {**lys, **plp}
        for name, serial in mapping.items():
            line = records[serial]
            if (line[76:78].strip() != elements[name] or not line.startswith('ATOM  ' if name in LYS else 'HETATM')
                    or (name != 'NZ' and line[78:80].strip()) or not 0 < float(line[54:60]) <= 1):
                raise ValueError(f'element, record, occupancy or charge mismatch: {name}')
        expected = {edge(mapping[a], mapping[b]) for a, b in orders if a in plp or b in plp}
        if expected != {x for x in links if ids.intersection(x)}:
            raise ValueError('source PLP topology differs from linked CCD')
        distance = math.dist(pi.xyz(records[nz]), pi.xyz(records[plp['C4A']]))
        if not 1.20 <= distance <= 1.40:
            raise ValueError('unexpected iminium bond length')
        replace[lys_site] = 'LLP' + lys_site[3:]
        insert[list(lys.values())[-1]] = [records[i] for i in plp.values()]
        decisions.append(dict(lys=lys_site, plp=site, serials=mapping, distance_A=distance, policy=POLICY))
    if not decisions:
        raise ValueError('no linked PLP sites')
    result = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')):
            key = line[17:27]
            if key[:3] == 'PLP':
                continue
            if key in replace:
                for atom in [line, *insert.get(int(line[6:11]), [])]:
                    result.append('ATOM  ' + atom[6:17] + replace[key] + atom[27:])
                continue
        result.append(line)
    return ''.join(result).encode(), tpl, decisions, orders


def validate(sites, orders, serial_map, bonds, metadata, parents):
    for site in sites:
        ids = {name: serial_map[s] for name, s in site['serials'].items()}
        expected = {edge(ids[a], ids[b]): (order, False) for (a, b), order in orders.items()}
        heavy = set(ids.values())
        observed = {k: v for k, v in bonds.items() if set(k) <= heavy}
        if expected != observed:
            raise ValueError(f'LLP bond mismatch: {set(expected.items()) ^ set(observed.items())}')
        links = []
        for (a, b), value in bonds.items():
            if (a in heavy) != (b in heavy) and a not in parents and b not in parents:
                if value != ('single', False):
                    raise ValueError('unexpected non-single external bond')
                links.append(a if a in heavy else b)
        if sorted(links) != sorted((ids['N'], ids['C'])):
            raise ValueError('expected only the two peptide links')
        charges = {name: metadata[i][0] for name, i in ids.items() if metadata[i][0]}
        if charges != {'NZ': 1, 'O2P': -1, 'O3P': -1}:
            raise ValueError(f'LLP unexpected charges: {charges}')
        attached = sorted(p for p in parents.values() if p in heavy)
        if attached != sorted(ids[k] for k in ('N', 'NZ', 'O3')):
            raise ValueError('unexpected polar hydrogen state on LLP')
        site['output_serials'] = ids
