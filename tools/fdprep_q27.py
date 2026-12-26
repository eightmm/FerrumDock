"""Pinned 7Q27 buffer-free hypothesis; no generic component exclusions."""
import hashlib
import math
from pathlib import Path

SOURCE = '8332ed57216ed3ce2d77f62eacbf5ad6984786248f7da98d875a3476d2f203c3'
HEADER = '2efbfac8730dab08f8f6b1b25c56d4fb0e6153b013419767635bb39ba3622e9c'
POLICY = 'pb2-7q27-no-boric-acid-h-alias-v1'


def _xyz(line):
    return tuple(float(line[i:i+8]) for i in (30, 38, 46))


def _records(lines):
    return {int(l[6:11]): l for l in lines if l.startswith(('ATOM  ', 'HETATM'))}


def _audit(atoms, edges):
    if not {(1116, 9389), (9389, 1116)} <= edges:
        raise ValueError('missing ASN–NAG reciprocal CONECT')
    if any(i in (1121, 1122) or j in (1121, 1122) for i, j in edges):
        raise ValueError('explicit bond on proposed H alias')
    for i, name in [(1116, 'ND2'), (1121, 'HD21'), (1122, 'HD22')]:
        line = atoms[i]
        if line[12:16].strip() != name or line[16:27] != ' ASN A 109 ' or line[78:80].strip():
            raise ValueError('unexpected ASN A109 record')
    sep = math.dist(_xyz(atoms[1121]), _xyz(atoms[1122]))
    if not (sep < .06 and all(.8 < math.dist(_xyz(atoms[1116]), _xyz(atoms[i])) < 1.1
                              for i in (1121, 1122))):
        raise ValueError('inconsistent glycosylated amide hydrogen positions')
    excluded, removed = {1122}, []
    heavy = {i: _xyz(l) for i, l in atoms.items() if l[76:78].strip() != 'H'}
    for site in range(710, 715):
        key = f'A{site:4d} '
        ids = {i for i, l in atoms.items() if l[17:27] == 'BO3 ' + key}
        names = {atoms[i][12:16].strip(): i for i in ids}
        if (len(names) != len(ids) or set(names) != {'B','O1','O2','O3'} | (
                set() if site == 712 else {'HO1','HO2','HO3'})):
            raise ValueError('unexpected BO3 composition')
        pairs = [(names['B'], names[f'O{k}']) for k in (1, 2, 3)]
        if not all(1.2 < math.dist(heavy[i], heavy[j]) < 1.5 for i,j in pairs):
            raise ValueError('unexpected B–O geometry')
        pairs += [(names[n], names[n[1:]]) for n in names if n.startswith('H')]
        if {(i,j) for i,j in edges if i in ids or j in ids} != set(pairs) | {(j,i) for i,j in pairs}:
            raise ValueError('BO3 external or inconsistent CONECT')
        nearest = min((math.dist(heavy[i], x), i, j) for i in ids & heavy.keys()
                      for j, x in heavy.items() if j not in ids)
        distance, a, b = nearest
        # A711 O3 and SER OG: two fractional sites, not a B–protein bond.
        # This short contact is explicitly disclosed, never generalized.
        if distance <= 2.2 and (a, b) != (9548, 2881):
            raise ValueError('unreviewed close BO3 contact')
        for j, x in heavy.items():
            if j not in ids and atoms[j][76:78].strip().upper() not in {'B','C','N','O','P','S'}:
                if any(math.dist(heavy[i], x) <= 3.5 for i in ids & heavy.keys()):
                    raise ValueError('possible BO3 metal contact')
        removed.append(dict(name='BO3', residue=key, serials=sorted(ids), reason=POLICY,
                            nearest_pair=[a,b], distance_A=distance,
                            occupancies=[float(atoms[k][54:60]) for k in (a,b)],
                            source_records=[atoms[i].rstrip('\r\n') for i in sorted(ids)]))
        excluded.update(ids)
    return excluded, removed, sep


def prepare(source, header_path):
    if hashlib.sha256(source).hexdigest() != SOURCE:
        raise ValueError('7Q27 source identity mismatch')
    with Path(header_path).open('rb') as stream:
        header = stream.read(2_000_001)
    if hashlib.sha256(header).hexdigest() != HEADER:
        raise ValueError('7Q27 header identity mismatch')
    links = [l for l in header.decode('ascii').splitlines() if l.startswith('LINK  ')]
    if (any('BO3' in l for l in links) or b'HETNAM     BO3 BORIC ACID' not in header
            or not any('ND2 ASN A 109' in l and 'C1  NAG B   1' in l for l in links)):
        raise ValueError('7Q27 header linkage mismatch')
    lines = source.decode('ascii').splitlines(True)
    atoms = _records(lines)
    edges = {(int(l[6:11]), int(l[k:k+5])) for l in lines if l.startswith('CONECT')
             for k in range(11, len(l), 5) if l[k:k+5].strip()}
    excluded, removed, sep = _audit(atoms, edges)
    view = ''.join(l for l in lines if not (l.startswith(('ATOM  ', 'HETATM', 'CONECT'))
                                             and int(l[6:11]) in excluded)).encode('ascii')
    model = dict(policy=POLICY, source_sha256=SOURCE, header_sha256=HEADER,
                 model_input_sha256=hashlib.sha256(view).hexdigest(),
                 hypothesis='HD21 and HD22 represent one ASN A109 amide H; no boric acid',
                 hydrogen_source_serials=[1121,1122], retained_source_H=1121, separation_A=sep,
                 excluded_boric_acid=removed)
    return view, model


def validate(source, model, observed, text, metadata, parents, bonds, glycans):
    atoms = _records(source.decode('ascii').splitlines())
    written = _records(text.splitlines())
    if len(observed) != 4852 or len(glycans) != 2 or sum(len(g['sugars']) for g in glycans) != 5:
        raise ValueError('7Q27 selected atom or glycan accounting mismatch')
    n, c = observed[1116], observed[9389]
    children = [h for h, p in parents.items() if p == n]
    if (len(children) != 1 or metadata[n] != (0,0) or bonds.get(tuple(sorted((n,c)))) != ('single',False)
            or written[children[0]][77:].strip() != 'HD'
            or _xyz(written[children[0]]) != _xyz(atoms[1121])):
        raise ValueError('7Q27 amide H or glycan link mismatch')
    model['amide_H_serial'] = children[0]
    z = observed[9535]
    if metadata[z] != (2,0) or written[z][77:].strip() != 'Zn':
        raise ValueError('7Q27 zinc identity mismatch')
    model['zinc_donors'] = []
    for i, atom_type in [(5530,'NA'), (5586,'NA'), (5973,'OA')]:
        s = observed[i]
        distance = math.dist(_xyz(written[z]), _xyz(written[s]))
        if s in parents.values() or written[s][77:].strip() != atom_type or not 1.85 < distance < 2.2:
            raise ValueError('7Q27 zinc donor mismatch')
        model['zinc_donors'].append(dict(source_serial=i, output_serial=s, distance_A=distance))
    model['charge_differences'] = []
    for i, s in observed.items():
        q = atoms[i][78:80].strip()
        if q and int(q[1]+q[0]) != metadata[s][0]:
            model['charge_differences'].append(dict(source_serial=i, output_serial=s,
                                                    source=q, modeled=metadata[s][0]))
