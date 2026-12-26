"""Pinned internal MSE sites in 7W06. Selenium remains Se; Vina only."""
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = '8679ec9d085bcca4d1b353739c0ef1e9c4bd14cc80648cd79302e506e78d5dcf'
HEADER = '7f57813dc7119c7fea3814a230ed60b766fc330fdb38d7157aac3606597654d6'
SITES = (161, 167, 168, 171, 239, 248)


def _check(condition, label):
    if not condition:
        raise ValueError('7W06: ' + label)


def prepare(data, header, root):
    _check(pi.sha256(data) == SOURCE, 'unverified original PDB')
    hdr = Path(header).read_bytes()
    _check(pi.sha256(hdr) == HEADER, 'unverified header')
    import gemmi
    import fdprep_rzl as se
    from linked_components import _graph, edge
    cif = (Path(root) / 'ccd/MSE.cif').read_bytes()
    _check(pi.sha256(cif) == se.CCD['MSE'], 'unverified MSE CCD')
    block = gemmi.cif.read_string(cif.decode('ascii')).sole_block()
    elements = {n: e.title() for n, e in block.find('_chem_comp_atom.', ['atom_id', 'type_symbol'])
                if e != 'H' and n != 'OXT'}
    orders = {edge(a, b): {'SING': 'single', 'DOUB': 'double'}[order]
              for a, b, order in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order'])
              if a in elements and b in elements}
    template = se.internal_mse_template()
    actual, bonds, _ = _graph(template)
    _check(actual == elements and orders == bonds and elements['SE'] == 'Se', 'internal CCD mismatch')
    links = [(l[12:27], l[42:57]) for l in hdr.decode('ascii').splitlines()
             if l.startswith('LINK  ') and 'MSE' in (l[17:20], l[47:50])]
    _check(len(links) == 11, 'expected 11 unique peptide links')
    return template, (elements, orders, links)


def validate(working, output, mapping, bonds, metadata, parents, spec):
    from linked_components import edge
    elements, orders, links = spec
    raw = [l for l in working.decode('ascii').splitlines() if l.startswith(('ATOM  ', 'HETATM'))
           and l[76:78].strip() != 'H']
    atoms = {l[12:27]: l for l in raw}
    _check(len(atoms) == len(raw), 'ambiguous working names')
    out = {int(l[6:11]): l for l in pi.pdbqt_atoms(output)}
    mse = {k for k in atoms if k[5:8] == 'MSE'}
    _check(len(mse) == len(SITES) * len(elements), 'unexpected MSE atom count')
    def serial(k):
        return mapping[int(atoms[k][6:11])]
    expected = {}
    for a, b in links:
        _check(a in atoms and b in atoms and a[:4].strip() == 'C' and b[:4].strip() == 'N', 'LINK names')
        _check(1.20 < math.dist(pi.xyz(atoms[a]), pi.xyz(atoms[b])) < 1.45, 'peptide length')
        expected[edge(serial(a), serial(b))] = ('single', False)
    _check(len(expected) == 11, 'duplicate peptide links')
    for num in SITES:
        keys = {k[:4].strip(): k for k in mse if k[5:] == f'MSE A{num:4} '}
        _check(keys.keys() == elements.keys(), 'missing MSE atoms')
        ids = {n: serial(k) for n, k in keys.items()}
        for n, k in keys.items():
            line, i = atoms[k], ids[n]
            _check(line[76:78].strip().title() == elements[n] and float(line[54:60]) == 1
                   and not line[78:80].strip() and metadata[i] == (0, 0), 'element, occupancy or charge')
            _check(out[i][12:16].strip() == n and out[i][17:27] == k[5:], 'renamed MSE atom')
        _check(out[ids['SE']][77:].strip() == 'Se' and ids['SE'] not in parents.values(), 'Se type or H')
        for n in ('CG', 'CE'):
            _check(1.78 < math.dist(pi.xyz(out[ids[n]]), pi.xyz(out[ids['SE']])) < 2.10, 'Se–C length')
        expected.update({edge(ids[a], ids[b]): (order, False) for (a, b), order in orders.items()})
    sites = {serial(k) for k in mse}
    actual = {k: v for k, v in bonds.items() if sites.intersection(k) and not parents.keys() & set(k)}
    _check(actual == expected, 'exported MSE graph')
    return dict(header_sha256=HEADER, sites=list(SITES), peptide_links=links, policy='7W06-internal-MSE-v1')
