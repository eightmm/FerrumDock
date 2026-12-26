"""Strict CCD template for internal L-3-sulfinoalanine (CSD) with explicit HD2.

Scope (fail-closed; never substitutes CYS or drops/replaces observed atoms):
- Handles only internal peptide-linked CSD (no leaving OXT/H2/HXT) with all 8
  heavy atoms (N, CA, C, O, CB, SG, OD1, OD2) and explicit sulfinic proton HD2
  on OD2, zero formal charges, and valid flanking peptide bonds.
- Pins local CCD CSD.cif (SHA-256
  005c1109cf09db919c74358f1de4b7ad7905a5ad537f7abb45c942eff3337d70) and checks
  template heavy + hydrogen bond orders against the CCD using linked_components
  helpers.
- Stereochemistry contract:
  - CA is stereospecified as R in CCD (_chem_comp_atom.pdbx_stereo_config = R,
    InChI /t2-). Observed CA(N, C, CB) signed volume must agree in sign with
    CCD ideal and satisfy |vol| >= 0.5 A^3.
  - SG is NOT stereospecified in CCD (_chem_comp_atom.pdbx_stereo_config = N;
    InChI omits sulfur stereo due to sulfinic (H,7,8) tautomerism; CACTVS
    SMILES_CANONICAL has achiral [S](O)=O; only OpenEye 1.7.6 assigns [S@@]
    from the static Corina ideal Kekule conformer). Accordingly, a sign
    disagreement between observed SG(CB, OD1, OD2) signed volume and CCD ideal
    (e.g., 7CTM CSD A181: +4.1151 vs CCD ideal -3.4082) is NOT a contradiction
    provided CCD declares SG stereo = N, SG is genuinely pyramidal
    (|vol| >= 0.5 A^3), and HD2 / S-O bond lengths are self-consistent.
"""
from collections import defaultdict
import math

import linked_components as lc
import meeko_offline as pi

CCD_SHA256 = '005c1109cf09db919c74358f1de4b7ad7905a5ad537f7abb45c942eff3337d70'
CCD = {'CSD': CCD_SHA256}
TAG = 'XSD'

HEAVY_ATOMS = frozenset({'N', 'CA', 'C', 'O', 'CB', 'SG', 'OD1', 'OD2'})
LEAVING_ATOMS = frozenset({'OXT', 'H2', 'HXT'})
ALLOWED_HYDROGENS = {'H': 'N', 'HA': 'CA', 'HB2': 'CB', 'HB3': 'CB', 'HD2': 'OD2'}
REQUIRED_HYDROGENS = frozenset({'HD2'})
TEMPLATE_ATOM_NAMES = ('C', 'O', 'CA', 'HA', 'N', 'H', 'CB', 'HB3', 'HB2', 'SG', 'OD1', 'OD2', 'HD2')
TEMPLATE_SMILES = 'C(=O)C([H])(N[H])C([H])([H])S(=O)O[H]'

BOND_LIMITS = {
    lc.edge('C', 'O'): (1.10, 1.40),
    lc.edge('N', 'CA'): (1.25, 1.70),
    lc.edge('CA', 'C'): (1.25, 1.70),
    lc.edge('CA', 'CB'): (1.25, 1.70),
    lc.edge('CB', 'SG'): (1.60, 2.00),
    lc.edge('SG', 'OD1'): (1.30, 1.70),
    lc.edge('SG', 'OD2'): (1.35, 1.85),
}
H_BOND_RANGE = (0.70, 1.25)
PEPTIDE_LINK_RANGE = (1.20, 1.55)
OD1_OD2_RANGE = (2.00, 2.90)
MIN_HD2_OD1_DIST = 1.50
MAX_SO_DOUBLE_MINUS_SINGLE = 0.10
MIN_SIGNED_VOLUME = 0.50
COMPETING_CONTACT_CUTOFF = 2.00


def signed_volume(points, center, neighbors):
    """Signed determinant det([p0 - c, p1 - c, p2 - c]) in A^3."""
    cx, cy, cz = points[center]
    ux, uy, uz = (points[neighbors[0]][0] - cx, points[neighbors[0]][1] - cy, points[neighbors[0]][2] - cz)
    vx, vy, vz = (points[neighbors[1]][0] - cx, points[neighbors[1]][1] - cy, points[neighbors[1]][2] - cz)
    wx, wy, wz = (points[neighbors[2]][0] - cx, points[neighbors[2]][1] - cy, points[neighbors[2]][2] - cz)
    return (
        ux * (vy * wz - vz * wy)
        - uy * (vx * wz - vz * wx)
        + uz * (vx * wy - vy * wx)
    )


def _ccd(root):
    import gemmi
    if root is None:
        raise ValueError('local CCD directory required for CSD')
    raw = (root / 'ccd' / 'CSD.cif').read_bytes()
    if pi.sha256(raw) != CCD_SHA256:
        raise ValueError('unqualified CSD CCD')
    block = gemmi.cif.read_string(raw).sole_block()
    if (block.find_value('_chem_comp.id') != 'CSD'
            or block.find_value('_chem_comp.type').strip('"') != 'L-PEPTIDE LINKING'
            or block.find_value('_chem_comp.pdbx_formal_charge') != '0'):
        raise ValueError('unexpected CSD CCD header metadata')
    elements, ideal, stereo = {}, {}, {}
    for aid, sym, charge, leaving, cfg, ix, iy, iz in block.find(
        '_chem_comp_atom.',
        ['atom_id', 'type_symbol', 'charge', 'pdbx_leaving_atom_flag', 'pdbx_stereo_config',
         'pdbx_model_Cartn_x_ideal', 'pdbx_model_Cartn_y_ideal', 'pdbx_model_Cartn_z_ideal'],
    ):
        if aid in LEAVING_ATOMS:
            if leaving != 'Y':
                raise ValueError(f'CSD CCD leaving flag mismatch at {aid}')
            continue
        if leaving != 'N' or int(charge) != 0:
            raise ValueError(f'unexpected CSD CCD leaving/charge state at {aid}')
        elements[aid] = sym
        ideal[aid] = (float(ix), float(iy), float(iz))
        stereo[aid] = cfg
    if set(elements) != set(TEMPLATE_ATOM_NAMES):
        raise ValueError('CSD CCD atom set differs from expected internal CSD')
    if stereo.get('CA') != 'R' or stereo.get('SG') != 'N' or any(
        cfg != 'N' for atom, cfg in stereo.items() if atom != 'CA'
    ):
        raise ValueError('CSD CCD stereo declarations changed; manual review required')
    descriptors = list(block.find(
        '_pdbx_chem_comp_descriptor.', ['type', 'program', 'descriptor'],
    ))
    inchi_ok = any(
        t == 'InChI' and '/t2-' in d and '/t2-,9' not in d and '9?' not in d
        for t, _, d in descriptors
    )
    cactvs_ok = any(
        t == 'SMILES_CANONICAL' and prog == 'CACTVS' and '[S](O)=O' in d
        for t, prog, d in descriptors
    )
    if not (inchi_ok and cactvs_ok):
        raise ValueError('CSD CCD descriptors do not confirm achiral/tautomeric SG')
    heavy_graph, full_graph = {}, {}
    for a, b, order, aromatic in block.find(
        '_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order', 'pdbx_aromatic_flag'],
    ):
        if a not in elements or b not in elements:
            continue
        if aromatic != 'N' or order not in ('SING', 'DOUB'):
            raise ValueError(f'unexpected CSD CCD bond {a}-{b}: {order}/{aromatic}')
        mapped = {'SING': 'single', 'DOUB': 'double'}[order]
        full_graph[lc.edge(a, b)] = mapped
        if elements[a] != 'H' and elements[b] != 'H':
            heavy_graph[lc.edge(a, b)] = mapped
    return elements, ideal, stereo, heavy_graph, full_graph


def check_geometry(ideal, observed, stereo):
    """Verify internal CSD bond lengths, CA chirality, pyramidal SG, and HD2 placement."""
    if stereo.get('CA') != 'R':
        raise ValueError('CSD CA must be stereospecified R in CCD')
    if stereo.get('SG') != 'N':
        raise ValueError('CSD SG is stereospecified in CCD; unresolved stereo requires review')
    bond_lengths = {}
    for pair, (lo, hi) in BOND_LIMITS.items():
        a, b = pair
        dist = math.dist(observed[a], observed[b])
        if not lo <= dist <= hi:
            raise ValueError(f'CSD bond {a}-{b} length {dist:.3f} A out of range [{lo}, {hi}]')
        bond_lengths[f'{a}-{b}'] = round(dist, 4)
    d_sg_od1 = math.dist(observed['SG'], observed['OD1'])
    d_sg_od2 = math.dist(observed['SG'], observed['OD2'])
    if d_sg_od1 > d_sg_od2 + MAX_SO_DOUBLE_MINUS_SINGLE:
        raise ValueError(
            f'CSD S-O lengths contradict HD2 on OD2: SG-OD1={d_sg_od1:.3f} A, SG-OD2={d_sg_od2:.3f} A'
        )
    d_od1_od2 = math.dist(observed['OD1'], observed['OD2'])
    if not OD1_OD2_RANGE[0] <= d_od1_od2 <= OD1_OD2_RANGE[1]:
        raise ValueError(f'CSD OD1-OD2 distance {d_od1_od2:.3f} A out of range')
    for h_name, parent in ALLOWED_HYDROGENS.items():
        if h_name not in observed:
            continue
        dist = math.dist(observed[h_name], observed[parent])
        if not H_BOND_RANGE[0] <= dist <= H_BOND_RANGE[1]:
            raise ValueError(f'CSD hydrogen bond {parent}-{h_name} length {dist:.3f} A out of range')
        bond_lengths[f'{parent}-{h_name}'] = round(dist, 4)
    if 'HD2' not in observed:
        raise ValueError('CSD requires explicit observed HD2 proton on OD2')
    d_hd2_od2 = math.dist(observed['HD2'], observed['OD2'])
    d_hd2_od1 = math.dist(observed['HD2'], observed['OD1'])
    d_hd2_sg = math.dist(observed['HD2'], observed['SG'])
    if not (d_hd2_od2 < d_hd2_od1 and d_hd2_od2 < d_hd2_sg and d_hd2_od1 >= MIN_HD2_OD1_DIST):
        raise ValueError(
            f'ambiguous CSD HD2 placement: OD2={d_hd2_od2:.3f} A, OD1={d_hd2_od1:.3f} A, SG={d_hd2_sg:.3f} A'
        )
    v_ca_obs = signed_volume(observed, 'CA', ('N', 'C', 'CB'))
    v_ca_ideal = signed_volume(ideal, 'CA', ('N', 'C', 'CB'))
    if not (abs(v_ca_obs) >= MIN_SIGNED_VOLUME and v_ca_obs * v_ca_ideal > 0):
        raise ValueError(f'CSD CA chirality mismatch: obs={v_ca_obs:+.4f}, ideal={v_ca_ideal:+.4f}')
    v_sg_obs = signed_volume(observed, 'SG', ('CB', 'OD1', 'OD2'))
    v_sg_ideal = signed_volume(ideal, 'SG', ('CB', 'OD1', 'OD2'))
    if abs(v_sg_obs) < MIN_SIGNED_VOLUME:
        raise ValueError(f'CSD SG is planar or degenerate: vol={v_sg_obs:+.4f}')
    return dict(
        ca_signed_volume=round(v_ca_obs, 4),
        ca_ideal_signed_volume=round(v_ca_ideal, 4),
        sg_signed_volume=round(v_sg_obs, 4),
        sg_ideal_signed_volume=round(v_sg_ideal, 4),
        sg_sign_matches_ccd_ideal=bool(v_sg_obs * v_sg_ideal > 0),
        sg_stereospecified_in_ccd=False,
        od1_od2_distance=round(d_od1_od2, 4),
        bond_lengths=bond_lengths,
    )


def build(root, source, records):
    """Build and verify the strict internal CSD ResidueTemplate against pinned CCD and source."""
    from meeko.polymer import ResidueTemplate
    ccd_elements, ideal, stereo, ccd_heavy_graph, ccd_full_graph = _ccd(root)
    if set(source) & LEAVING_ATOMS:
        raise ValueError('terminal CSD with leaving atoms (OXT/H2/HXT) is unsupported')
    unknown = set(source) - set(TEMPLATE_ATOM_NAMES)
    if unknown:
        raise ValueError(f'unexpected CSD atoms: {sorted(unknown)}')
    missing_heavy = HEAVY_ATOMS - set(source)
    if missing_heavy:
        raise ValueError(f'incomplete CSD heavy atoms: {sorted(missing_heavy)}')
    if not REQUIRED_HYDROGENS <= set(source):
        raise ValueError('CSD requires explicit observed HD2 proton')
    for name, serial in source.items():
        line = records[serial]
        if (not line.startswith('ATOM  ')
                or line[16] != ' '
                or line[26] != ' '
                or line[76:78].strip() != ccd_elements[name]
                or line[78:80].strip()
                or not 0 < float(line[54:60]) <= 1.0):
            raise ValueError(f'untrusted CSD atom record at {name} (serial {serial})')
    tpl = ResidueTemplate(TEMPLATE_SMILES, {0: 'C-term', 4: 'N-term'}, list(TEMPLATE_ATOM_NAMES))
    tpl_elements, tpl_heavy_graph, tpl_polar = lc._graph(tpl)
    expected_heavy_elems = {n: e for n, e in ccd_elements.items() if e != 'H'}
    if tpl_elements != expected_heavy_elems or tpl_heavy_graph != ccd_heavy_graph or tpl_polar != ['N', 'OD2']:
        raise ValueError('CSD template heavy graph differs from CCD')
    full_graph, _ = pi.graph_from(tpl.mol, dict(enumerate(range(len(TEMPLATE_ATOM_NAMES)))))
    tpl_full_graph = {lc.edge(TEMPLATE_ATOM_NAMES[i], TEMPLATE_ATOM_NAMES[j]): v[0]
                      for (i, j), v in full_graph.items()}
    if tpl_full_graph != ccd_full_graph:
        raise ValueError('CSD template hydrogen graph differs from CCD')
    coords = {name: pi.xyz(records[serial]) for name, serial in source.items()}
    geometry = check_geometry(ideal, coords, stereo)
    mapping = {name: source[name] for name in sorted(HEAVY_ATOMS)}
    return tpl, mapping, geometry


def _check_flanks(site, source, sites, records):
    """Require valid same-chain peptide flanks and no competing covalent contacts."""
    chain = site[4]
    csd_ids = set(source.values())
    n_xyz = pi.xyz(records[source['N']])
    c_xyz = pi.xyz(records[source['C']])
    csd_heavy_xyz = {name: pi.xyz(records[source[name]]) for name in HEAVY_ATOMS}
    prev_matches, next_matches = [], []
    for other_site, other_atoms in sites.items():
        if other_site == site:
            continue
        other_chain = other_site[4]
        for oname, oserial in other_atoms.items():
            line = records[oserial]
            if line[76:78].strip() == 'H':
                continue
            oxyz = pi.xyz(line)
            if other_chain == chain and line.startswith('ATOM  ') and oname == 'C':
                d = math.dist(n_xyz, oxyz)
                if PEPTIDE_LINK_RANGE[0] <= d <= PEPTIDE_LINK_RANGE[1]:
                    prev_matches.append((other_site, oserial, round(d, 4)))
                    continue
            if other_chain == chain and line.startswith('ATOM  ') and oname == 'N':
                d = math.dist(c_xyz, oxyz)
                if PEPTIDE_LINK_RANGE[0] <= d <= PEPTIDE_LINK_RANGE[1]:
                    next_matches.append((other_site, oserial, round(d, 4)))
                    continue
            for cname, cxyz in csd_heavy_xyz.items():
                d = math.dist(cxyz, oxyz)
                if d < COMPETING_CONTACT_CUTOFF:
                    raise ValueError(
                        f'competing covalent contact at {site.strip()} {cname} to '
                        f'{other_site.strip()} {oname} ({d:.3f} A)'
                    )
    if len(prev_matches) != 1 or len(next_matches) != 1:
        raise ValueError(
            f'CSD at {site.strip()} must be internal with unique peptide flanks '
            f'(prev={len(prev_matches)}, next={len(next_matches)})'
        )
    if csd_ids & {prev_matches[0][1], next_matches[0][1]}:
        raise ValueError('self-linked CSD flank')
    return dict(
        prev_site=prev_matches[0][0],
        prev_c_serial=prev_matches[0][1],
        prev_c_n_distance=prev_matches[0][2],
        next_site=next_matches[0][0],
        next_n_serial=next_matches[0][1],
        next_c_n_distance=next_matches[0][2],
    )


def assemble(data, root):
    """Relabel verified internal CSD sites to XSD for Meeko without modifying atoms."""
    lines = data.decode('ascii').splitlines(True)
    sites, records, edges = defaultdict(dict), {}, set()
    positions, breaks = {}, set()
    for i_line, line in enumerate(lines):
        if line.startswith('TER'):
            breaks.add(i_line)
        if line.startswith('CONECT'):
            i = int(line[6:11])
            edges.update(
                lc.edge(i, int(line[k:k + 5]))
                for k in range(11, len(line.rstrip()), 5)
                if line[k:k + 5].strip()
            )
        if line.startswith(('ATOM  ', 'HETATM')):
            s, site, name = int(line[6:11]), line[17:27], line[12:16].strip()
            if s in records or name in sites[site] or line[16] != ' ':
                raise ValueError('ambiguous atom or site for CSD preparation')
            positions[s] = i_line
            sites[site][name] = s
            records[s] = line
    csd_sites = [site for site in sites if site[:3] == 'CSD']
    if not csd_sites:
        return data, {}, []
    if any(line.startswith(('LINK  ', 'SSBOND', 'MODRES', 'ANISOU')) for line in lines):
        raise ValueError('additional CSD connectivity metadata requires review')
    if any(site[:3] == TAG for site in sites):
        raise ValueError('CSD template tag collision')
    templates, decisions, tags = {}, [], {}
    for site in csd_sites:
        source = sites[site]
        ids = set(source.values())
        if any(ids.intersection(e) for e in edges):
            raise ValueError('explicit CSD connectivity requires review')
        if not HEAVY_ATOMS <= source.keys():
            raise ValueError('incomplete CSD heavy atoms')
        flanks = _check_flanks(site, source, sites, records)
        left, right = positions[flanks['prev_c_serial']], positions[flanks['next_n_serial']]
        if not all(left < positions[s] < right for s in ids) or any(left < j < right for j in breaks):
            raise ValueError('CSD flanks out of order or separated by TER')
        tpl, mapping, geometry = build(root, source, records)
        _, orders, polar = lc._graph(tpl)
        tags[site] = TAG
        templates[TAG] = tpl
        decisions.append(dict(
            site=site,
            parent=site,
            serials=mapping,
            tag=TAG,
            formal={},
            orders=[[a, b, order] for (a, b), order in sorted(orders.items())],
            polar=polar,
            ccd=dict(CCD),
            hd2_serial=source['HD2'],
            hd2_xyz=pi.xyz(records[source['HD2']]),
            flanks=flanks,
            geometry=geometry,
        ))
    result = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')) and line[17:27] in tags:
            site = line[17:27]
            result.append('ATOM  ' + line[6:17] + tags[site] + site[3:] + line[27:])
        else:
            result.append(line)
    return ''.join(result).encode('ascii'), templates, decisions


def validate(decisions, serial_map, bonds, metadata, parents, *, pdbqt_text=None):
    """Validate exported CSD bond orders, peptide links, charges, and polar H (including HD2)."""
    pdbqt_xyz = None
    if pdbqt_text is not None:
        pdbqt_xyz = {int(line[6:11]): pi.xyz(line) for line in pi.pdbqt_atoms(pdbqt_text)}
    for rec in decisions:
        ids = {name: serial_map[i] for name, i in rec['serials'].items()}
        heavy = set(ids.values())
        expected = {lc.edge(ids[a], ids[b]): (order, False) for a, b, order in rec['orders']}
        observed = {e: v for e, v in bonds.items() if set(e) <= heavy}
        if expected != observed:
            names = {i: n for n, i in ids.items()}
            diff = [
                (names[i], names[j], expected.get((i, j)), observed.get((i, j)))
                for i, j in sorted(expected.keys() | observed.keys())
                if expected.get((i, j)) != observed.get((i, j))
            ]
            raise ValueError(f'CSD output bond mismatch at {rec["site"]}: {diff}')
        external = []
        for (i, j), pair in bonds.items():
            if (i in heavy) != (j in heavy) and i not in parents and j not in parents:
                if pair != ('single', False):
                    raise ValueError('unexpected external CSD bond order')
                external.append(i if i in heavy else j)
        wanted = [ids['N'], ids['C']]
        if sorted(external) != sorted(wanted):
            raise ValueError('unexpected external CSD link')
        if {n: metadata[i][0] for n, i in ids.items() if metadata[i][0]} != rec['formal']:
            raise ValueError('CSD formal charge mismatch')
        if sorted(p for p in parents.values() if p in heavy) != sorted(ids[n] for n in rec['polar']):
            raise ValueError('CSD hydrogen assignment mismatch')
        od2_hs = [h for h, p in parents.items() if p == ids['OD2']]
        if len(od2_hs) != 1 or bonds.get(lc.edge(od2_hs[0], ids['OD2'])) != ('single', False):
            raise ValueError('CSD OD2-HD2 bond missing or ambiguous')
        if pdbqt_xyz is not None and 'hd2_xyz' in rec:
            if math.dist(pdbqt_xyz[od2_hs[0]], rec['hd2_xyz']) > 2e-3:
                raise ValueError('CSD observed HD2 coordinates were not preserved')
        rec['output_serials'] = ids
