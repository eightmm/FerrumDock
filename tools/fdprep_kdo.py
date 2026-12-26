"""Experimental Cys–KDO adducts. Require a reviewed, input-bound link list.

No distance search to discover links; no unlinked O2 or thiol H deletion.
CSO is a separate, protonated sulfenic acid, not a cysteine alias.
"""
import json
import math

import meeko_offline as pi
from linked_plp import edge


CCD = {'KDO': '83b23995898b2cca68a6c85522d1a1b87cd5817a51dfa96a433a0ebf1e9b7d47',
       'CSO': '03e8d7fc68c10d378f6306c3c843ef26a8f06104dcb6358fe8a1ab991cf5eb33'}


def assignment(path, original):
    with path.open('rb') as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError('oversized KDO assignment')
    doc = json.loads(raw)
    if (not isinstance(doc, dict) or doc.get('policy') != 'reviewed-cys-kdo-v1'
            or doc.get('source_sha256') != pi.sha256(original)
            or not isinstance(doc.get('basis'), str) or not doc['basis'].strip()
            or not isinstance(doc.get('sg_c2'), list) or not doc['sg_c2']):
        raise ValueError('missing or mismatched KDO link evidence')
    seen = set()
    for pair in doc['sg_c2']:
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(i) is not int or i <= 0 or i in seen for i in pair) or pair[0] == pair[1]):
            raise ValueError('invalid or duplicate SG–C2 serials')
        seen.update(pair)
    return dict(doc, sha256=pi.sha256(raw))


def _ccd(root, code):
    import gemmi
    raw = (root/'ccd'/(code+'.cif')).read_bytes()
    if pi.sha256(raw) != CCD[code]:
        raise ValueError(f'unqualified {code} CCD')
    block = gemmi.cif.read_string(raw).sole_block()
    coords = {n: (float(x),float(y),float(z)) for n, e, x, y, z in block.find(
        '_chem_comp_atom.', ['atom_id', 'type_symbol'] + ['pdbx_model_Cartn_'+k+'_ideal' for k in 'xyz'])
        if e != 'H' and n != ('O2' if code == 'KDO' else 'OXT')}
    graph = {edge(a,b): {'SING':'single', 'DOUB':'double'}[order]
             for a,b,order in block.find('_chem_comp_bond.', ['atom_id_1','atom_id_2','value_order'])
             if a in coords and b in coords}
    return coords, graph


def check_stereo(ideal, observed):
    import numpy as np
    for center, neighbors in [('C2', ('C1','C3','O6')), ('C4', ('C3','O4','C5')),
                              ('C5', ('C4','O5','C6')), ('C6', ('C5','O6','C7')), ('C7', ('C6','O7','C8'))]:
        def volume(points):
            return np.linalg.det([np.subtract(points[n], points[center]) for n in neighbors])
        v = volume(observed)
        if not (abs(v) >= 0.5 and volume(ideal)*v > 0):
            raise ValueError(f'KDO stereochemistry mismatch: {center}')
    # The assigned sulfur must lie on the opposite side of the face.
    if volume_c2(observed, 'SG') * volume_c2(observed, 'O6') >= 0:
        raise ValueError('KDO sulfur on wrong face')


def volume_c2(points, name):
    import numpy as np
    return np.linalg.det([np.subtract(points[n], points['C2']) for n in ('C1','C3',name)])


def build(root, code, target, source, records):
    from meeko.polymer import ResidueTemplate
    from linked_components import _graph
    ideal, graph = _ccd(root, code)
    if code == 'CSO':
        names = 'C O CA HA N H CB HB3 HB2 SG OD HD'
        suffix = 'SO[H]'
        if 'HD' not in source:
            raise ValueError('CSO requires observed OD proton')
    else:
        names = ('C O CA HA N H CB HB3 HB2 SG C2 C1 O1A O1B C3 H31 H32 C4 H4 O4 HO4 '
                 'C5 H5 O5 HO5 C6 H6 C7 H7 O7 HO7 C8 H81 H82 O8 HO8 O6')
        suffix = 'SC1(C(=O)[O-])C([H])([H])C([H])(O[H])C([H])(O[H])C([H])(C([H])(O[H])C([H])([H])O[H])O1'
        if set(source) != set(ideal) or set(source) & set(target) or 'HG' in target:
            raise ValueError('expected KDO lacking only leaving O2 and unprotonated SG')
        cys = pi.ResidueChemTemplates.create_from_defaults().residue_templates['CYS']
        graph.update(_graph(cys)[1]); graph[edge('SG','C2')] = 'single'
    tpl = ResidueTemplate('C(=O)C([H])(N[H])C([H])([H])'+suffix, {0:'C-term',4:'N-term'}, names.split())
    elements, actual, _ = _graph(tpl)
    if actual != graph:
        raise ValueError('component graph differs from CCD')
    all_atoms = {**target, **source}
    mapping = {n:i for n,i in all_atoms.items() if records[i][76:78].strip() != 'H'}
    if set(mapping) != set(elements):
        raise ValueError('incomplete KDO or CSO site')
    coords = {n:pi.xyz(records[i]) for n,i in all_atoms.items()}
    allowed = {'HB2':'CB','HB3':'CB','HA':'CA','H':'N'}
    if code == 'CSO':
        allowed['HD'] = 'OD'
    for h in all_atoms.keys()-mapping.keys():
        l = records[all_atoms[h]]
        if (h not in allowed or l[78:80].strip() or not 0 < float(l[54:60]) <= 1
                or not 0.7 <= math.dist(coords[h],coords[allowed[h]]) <= 1.25):
            raise ValueError('invalid component hydrogen')
    for a,b in graph:
        lo,hi = (1.6,2.0) if 'SG' in (a,b) else (1.10,1.70)
        if not lo <= math.dist(coords[a],coords[b]) <= hi:
            raise ValueError(f'invalid {code} bond {a}–{b}')
    if code == 'KDO':
        check_stereo(ideal, coords)
    return tpl, mapping
