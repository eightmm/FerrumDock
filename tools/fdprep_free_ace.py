"""7RNI only: literal free C2H4O hypothesis, never an ACE peptide cap."""
from pathlib import Path
import math

import meeko_offline as pi

SOURCE = 'fefa3ed4e9906341dca7d4b9eed25cecbd664554c5e6ec00b04e7b4e806cd0c7'
HEADER = 'bb66a64680917b22db7b7fc9da31d40a0a9620c6694113b26ac794447daaa0c8'
CCD = '463cfab0e3ed37e0c6308546855d30c14408b2031fe9c0996acd67185c314074'


def _check(ok, reason):
    if not ok:
        raise ValueError(f'7RNI free ACE: {reason}')


def assemble(raw, polymer, header, root):
    _check(pi.sha256(raw) == SOURCE, 'unverified original PDB')
    hdr = Path(header).read_bytes()
    _check(pi.sha256(hdr) == HEADER and b'ACE    2(C2 H4 O)' in hdr, 'header mismatch')
    cif = (Path(root) / 'ccd/ACE.cif').read_bytes()
    _check(pi.sha256(cif) == CCD, 'CCD mismatch')
    import gemmi
    import numpy as np
    from meeko.polymer import ResidueTemplate
    from linked_components import edge

    block = gemmi.cif.read_string(cif.decode('ascii')).sole_block()
    _check(block.find_value('_chem_comp.id') == 'ACE', 'wrong component')
    names = ['O', 'C', 'H', 'CH3', 'H1', 'H2', 'H3']
    tpl = ResidueTemplate('O=C([H])C([H])([H])[H]', {}, names)
    expected = {edge(a, b): {'SING': 'single', 'DOUB': 'double'}[order]
                for a, b, order in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order'])}
    graph, _ = pi.graph_from(tpl.mol, dict(enumerate(range(len(names)))))
    _check({edge(names[i], names[j]): v[0] for (i, j), v in graph.items()} == expected, 'CCD graph')
    lines = polymer.decode('ascii').splitlines(True)
    atoms = {int(l[6:11]): l for l in lines if l.startswith(('ATOM  ', 'HETATM'))}
    keys = ('ACE A 401 ', 'ACE B 501 ')
    _check(not any(l[17:20] == 'XAC' for l in atoms.values()), 'reserved alias collision')
    pairs = {edge(int(l[6:11]), int(l[j:j+5])) for l in lines if l.startswith('CONECT')
             for j in range(11, len(l.rstrip()), 5)}
    sites = []
    for key in keys:
        rows = [(i, l) for i, l in atoms.items() if l[17:27] == key]
        ids = {l[12:16].strip(): i for i, l in rows}
        _check(len(rows) == len(ids) and set(ids) == set(names) - {'H'}, 'site inventory')
        _check(all(not atoms[i][78:80].strip() and atoms[i][76:78].strip() == name[0]
                   for name, i in ids.items()), 'element or charge')
        _check({p for p in pairs if set(p).intersection(ids.values())} ==
               {edge(ids[a], ids[b]) for a, b in expected if 'H' not in (a, b)}, 'not free or wrong CONECT')
        xyz = {n: np.array(pi.xyz(atoms[i])) for n, i in ids.items()}
        c = xyz['C']
        u, v = xyz['O'] - c, xyz['CH3'] - c
        a, b = np.linalg.norm(u), np.linalg.norm(v)
        _check(1.17 < a < 1.29 and 1.43 < b < 1.59, 'bond length')
        _check(115 < math.degrees(math.acos(float((u/a) @ (v/b)))) < 130, 'bond angle')
        bisector = u/a + v/b
        hydrogen = c - 1.1 * bisector / np.linalg.norm(bisector)
        other = np.array([pi.xyz(l) for i, l in atoms.items()
                          if i not in ids.values() and l[76:78].strip() != 'H'])
        clearance = min(float(np.linalg.norm(other - xyz[n], axis=1).min()) for n in ('O', 'C', 'CH3'))
        _check(clearance > 2.5 and np.linalg.norm(other - hydrogen, axis=1).min() > 1.8, 'clash')
        sites.append(dict(site=key, source=ids, min_external_heavy=clearance,
                          implicit_nonpolar_H_check=hydrogen.tolist(), formula='C2H4O'))
    view = ''.join(l[:17] + 'XAC' + l[20:] if l.startswith('HETATM') and l[17:27] in keys else l
                   for l in lines)
    return view.encode('ascii'), tpl, sites


def validate(sites, mapping, bonds, metadata, parents):
    for site in sites:
        ids = {n: mapping[site['source'][n]] for n in ('O', 'C', 'CH3')}
        _check(all(metadata[i] == (0, 0) and i not in parents.values() for i in ids.values()), 'charge or H')
        expected = {tuple(sorted((ids['C'], ids[n]))): (order, False)
                    for n, order in [('O', 'double'), ('CH3', 'single')]}
        _check({k: v for k, v in bonds.items() if set(k).intersection(ids.values())} == expected,
               'exported graph')
        site['output'] = ids
