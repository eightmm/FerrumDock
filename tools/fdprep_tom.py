"""Experimental 7TOM Vina receptor. Coordination is not a covalent peptide bond."""
from collections import Counter, defaultdict
import math
from pathlib import Path

import meeko_offline as pi

SOURCE = 'e5a833516218893e6ab9658ee0ba3cc35f5f57c7bb5aa8a847fcc9853faa22be'
HEADER = '4d098adeae4d1245edbde94e723b1b746b5e03566d9eca95a516c6a7a6ec61b8'
CCD = {'SF4': 'c15afc27c7405e2ccd1fefe50e92e38360ea63ba43a443b5ceccb1d1f7a3db48',
       'MET': 'a89adea8738d069b0a7bb0c3efc26b362dcc624ef9abd3b3f4bfaedd785f3afd',
       'SCN': '981ed8b1e9d7befde9058310da0fd6eb65483df2222f385f3c780c92629421c0',
       'LPP': '4c1f1bef175776f1dddf8cfb8e57fbfaea14974e274096e688a26553ea393b36'}
CYS = (9, 12, 33, 73, 77, 80, 98, 102, 105, 338, 455, 470)
BRANCHES = {'060-300': (60, -60), '300-180': (-60, 180)}
DOMAIN = 'sf4-unassigned-v1'


def _check(condition, message):
    if not condition:
        raise ValueError('7TOM: ' + message)


def _pinned(path, digest):
    with Path(path).open('rb') as stream:
        data = stream.read(2_000_001)
    _check(pi.sha256(data) == digest, f'identity mismatch: {path}')
    return data.decode('ascii').splitlines()


def _atoms(text):
    return {int(l[6:11]): l for l in pi.pdbqt_atoms(text)}


def _ccdbonds(rows, name):
    orders = {'SING': 'single', 'DOUB': 'double', 'TRIP': 'triple'}
    return {tuple(sorted(r[1:3])): orders[r[3]] for r in rows if len(r) > 3 and r[0] == name
            and r[3] in orders and not any(a.startswith('H') for a in r[1:3])}


def _tail(atoms, ideal, angles):
    import numpy as np
    from fdprep_gly_end import _unit
    chain = {l[12:16].strip(): np.array(pi.xyz(l)) for l in atoms.values() if l[17:26] == 'LPP A 609'}
    _check(len(ideal) == 44 and set(ideal) - set(chain) == {'C43', 'C44'} and len(chain) == 42,
           'unexpected lipid composition')
    additions = []
    for k, torsion in zip((43, 44), angles, strict=True):
        a, b, c = [chain[f'C{j}'] for j in range(k-3, k)]
        p, q, r = [ideal[f'C{j}'] for j in range(k-2, k+1)]
        length = np.linalg.norm(r-q)
        theta = np.arccos(_unit(p-q) @ _unit(r-q))
        _check(1.48 < length < 1.56 and 105 < np.degrees(theta) < 118, 'lipid CCD geometry')
        u = _unit(c-b)
        v = _unit(a-b-u*((a-b)@u))
        t = np.radians(torsion)
        x = np.round(c+length*(-np.cos(theta)*u+np.sin(theta)*(np.cos(t)*v+np.sin(t)*np.cross(u,v))), 3)
        nearest = min(math.dist(x, pi.xyz(l)) for l in atoms.values()
                      if not (l[17:26] == 'LPP A 609' and l[12:16].strip() in (f'C{k-2}', f'C{k-1}')))
        _check(nearest > 2.5, 'lipid tail overlap')
        chain[f'C{k}'] = x
        additions.append(dict(name=f'C{k}', serial=4040+k, xyz=x.tolist(), nearest_A=nearest))
    return additions


def _amine(atoms):
    import numpy as np
    from fdprep_gly_end import _unit
    n, ca, fe = [np.array(pi.xyz(atoms[i])) for i in (3985, 3986, 3964)]
    a, b = _unit(ca-n), _unit(fe-n)
    _check(105 < np.degrees(np.arccos(a@b)) < 115, 'invalid amine anchors')
    return [np.round(n + 1.02*(_unit(-a-b)/math.sqrt(3) + sign*_unit(np.cross(a,b))*math.sqrt(2/3)),
                     3).tolist() for sign in (-1, 1)]


def _coords(x):
    return ''.join(f'{v:8.3f}' for v in x)


def prepare(data, header, branch, root):
    """Build the complete model and a separate Meeko view; no source line is edited."""
    _check(pi.sha256(data) == SOURCE and branch in BRANCHES, 'unverified source or branch')
    hdr = _pinned(header, HEADER)
    import numpy as np
    from meeko.polymer import ResidueTemplate
    rows = {name: [l.split() for l in _pinned(root/'ccd'/(name+'.cif'), h)] for name,h in CCD.items()}
    orders = {k:_ccdbonds(v,k) for k,v in rows.items()}
    _check([len(orders[k]) for k in CCD] == [12,8,2,43], 'CCD heavy graph cardinality')
    ideal = {r[1]:np.array(r[-6:-3],float) for r in rows['LPP'] if len(r)>15 and r[0]=='LPP' and r[3]!='H'}
    atoms = _atoms(data.decode('ascii'))
    names = {l[12:27]:i for i,l in atoms.items()}
    links = []
    for l in hdr:
        if l.startswith('LINK  '):
            i,j = names[l[12:27]],names[l[42:57]]
            d = math.dist(pi.xyz(atoms[i]),pi.xyz(atoms[j]))
            _check(abs(d-float(l[73:78])) < .011, 'coordination distance mismatch')
            links.append(dict(source_serials=[i,j], distance_A=d))
    _check(len(links)==18, 'coordination link count')
    _check_donor_sites(atoms, links)
    _check(all(orders['LPP'].get((f'C{i}', f'C{i+1}')) == 'single' for i in range(40,44)),
           'lipid tail CCD adjacency')
    additions = _tail(atoms, ideal, BRANCHES[branch])
    hydrogens = _amine(atoms)
    lines = data.decode('ascii').splitlines(True)
    inserts = {3985:[], 4082:[]}
    for i,x in enumerate(hydrogens):
        inserts[3985].append(f'{atoms[3985][:6]}{4085+i:5}  {("H","H2")[i]:<3} MET A 606    {_coords(x)}  0.00  0.00           H  \n')
    for a in additions:
        inserts[4082].append(f'HETATM{a["serial"]:5d}  {a["name"]}'+atoms[4082][16:30]+_coords(a['xyz'])+'  0.00  0.00'+atoms[4082][66:]+'\n')
    modeled = []
    for l in lines:
        modeled.append(l)
        if l.startswith(('ATOM  ','HETATM')):
            modeled.extend(inserts.get(int(l[6:11]), ()))
    full = ''.join(modeled).encode('ascii')
    _check(len(_atoms(full.decode())) == 4086, 'model count')
    # Only the parser view changes order: resolve symmetric phosphate O2/O3.
    for i,j in ((3998,3999),(4042,4043)):
        a,b = modeled.index(atoms[i]+'\n'),modeled.index(atoms[j]+'\n')
        modeled[a],modeled[b] = modeled[b],modeled[a]
    clusters = {i:l for i,l in atoms.items() if l[17:20]=='SF4'}
    edges = {(int(l[6:11]),int(l[k:k+5])) for l in lines if l.startswith('CONECT')
             for k in range(11,len(l),5) if l[k:k+5].strip()}
    pairs = []
    for n in (602,603,604):
        g = {l[12:16].strip():i for i,l in clusters.items() if int(l[22:26])==n}
        pairs += [(g[a],g[b]) for a,b in sorted(orders['SF4'])]
    _check(len(clusters)==24 and set(pairs)|{(j,i) for i,j in pairs} ==
           {(i,j) for i,j in edges if i in clusters or j in clusters}, 'SF4 CONECT mismatch')
    view = ''.join(l for l in modeled if not (l.startswith(('HETATM','CONECT')) and int(l[6:11]) in clusters))
    templates = {
        'XMT': ResidueTemplate('N([H])([H])C([H])(C(=O)[O-])C([H])([H])C([H])([H])SC([H])([H])[H]', {},
                               'N H H2 CA HA C O OXT CB HB2 HB3 CG HG2 HG3 SD CE HE1 HE2 HE3'.split()),
        'XCY': ResidueTemplate('C(=O)C([H])(N[H])C([H])([H])[S-]', {0:'C-term',4:'N-term'},
                               'C O CA HA N H CB HB2 HB3 SG'.split())}
    variants = {f'A:{i}':'XCY' for i in CYS}
    variants.update({'A:606':'XMT','A:36':'HIE','A:83':'HIE'})
    record = dict(policy='pb2-7tom-vina-v1', branch=branch, source_sha256=SOURCE, header_sha256=HEADER,
                  ccd=CCD, coordination=links, modeled_sha256=pi.sha256(full), tail=additions, amine=hydrogens,
                  charge_domain=DOMAIN, SF4='S -2; Fe formal unknown; all SF4 PDBQT partial charges are zero placeholders',
                  limitations='Vina only; no oxidation, electrostatic or coordination energy model; not a pH prediction')
    return full, view.encode('ascii'), templates, variants, clusters, pairs, orders, record


def restore(text, bonds, metadata, clusters, pairs):
    """Rebuild the native SF4 graphs directly, not from automorphic Meeko matches."""
    ids = {}
    lines = ['REMARK FerrumDock charge-domain '+DOMAIN, text.rstrip('\n')]
    for i,l in clusters.items():
        s = len(metadata)+1
        ids[i] = s
        symbol = l[76:78].strip().title()
        _check(s not in metadata and symbol in ('Fe','S'), 'cluster atom mapping')
        metadata[s] = (None if symbol == 'Fe' else -2, 0)
        lines.append(f'HETATM{s:5}'+l[11:66]+f'    +0.000 {symbol:<2}')
    for i,j in pairs:
        bonds[tuple(sorted((ids[i],ids[j])))] = ('single', False)
    return '\n'.join(lines)+'\n'


def resolve_hydroxyls(text, bonds, parents, record):
    """Only rotate generated OH hydrogens in short H–H pairs, never a source site."""
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    out = _atoms(text)
    ids = list(out)
    xyz = np.array([pi.xyz(out[s]) for s in ids])
    tree = cKDTree(xyz.copy())
    moves = []
    for i,j in sorted(tree.query_pairs(1.60)):
        if ids[i] not in parents or ids[j] not in parents or math.dist(xyz[i],xyz[j]) >= 1.60:
            continue
        candidates = [k for k in (i,j) if out[parents[ids[k]]][12:16].strip() in ('OG','OG1','OH')]
        _check(len(candidates)==1, 'unresolved short polar H pair')
        k = candidates[0]
        h = ids[k]
        o = parents[h]
        carbon = [s for pair in bonds if o in pair for s in pair if s not in (h,o)]
        _check(len(carbon)==1 and out[carbon[0]][77:].strip() in ('C','A'), 'hydroxyl axis')
        center = np.array(pi.xyz(out[o]))
        axis = center - pi.xyz(out[carbon[0]])
        axis /= np.linalg.norm(axis)
        # Use current positions, including any preceding accepted rotations.
        near = [m for m in np.flatnonzero(np.linalg.norm(xyz-center,axis=1)<4.5)
                if ids[m] not in (h,o,carbon[0])]
        def limit(m):
            if ids[m] in parents:
                return 1.60
            return 1.50 if out[ids[m]][77:].strip() in ('OA','NA') else 2.0
        for degree in (60,-60,120,-120,180):
            point = np.round(center + Rotation.from_rotvec(axis*math.radians(degree)).apply(xyz[k]-center), 3)
            if all(math.dist(point,xyz[m]) >= limit(m) for m in near):
                moves.append(dict(serial=h, parent=o, degrees=degree, before=xyz[k].tolist(), after=point.tolist()))
                xyz[k] = point
                out[h] = out[h][:30]+_coords(point)+out[h][54:]
                break
        else:
            raise ValueError('7TOM: no clear modeled hydroxyl orientation')
    _check(not any(ids[i] in parents and ids[j] in parents for i,j in cKDTree(xyz).query_pairs(1.599999)),
           'residual polar H clash')
    record['modeled_oh_moves'] = moves
    return ''.join((out[int(l[6:11])] if l.startswith(('ATOM  ','HETATM')) else l)+'\n' for l in text.splitlines())


def _check_donor_sites(src, links):
    sites = Counter((src[i][17:20], src[i][21], int(src[i][22:26]), src[i][12:16].strip())
                    for link in links for i in link['source_serials'] if src[i][17:20] in ('CYS','HIS'))
    expected = [('CYS','A',k,'SG') for k in CYS] + [('HIS','A',k,'ND1') for k in (36,83)]
    _check(sites == Counter(expected), 'CYS/HIS coordination sites do not match header')


def _check_state(residue, atoms, meta, counts):
    # These are pinned model hypotheses, not general protonation assignments.
    expected = {'ARG': {'NH1': (1,2), 'NH2': (0,2), 'NE': (0,1)},
                'HIS': {'ND1': (0,0), 'NE2': (0,1)}}[residue]
    for name, (charge, nh) in expected.items():
        _check(name in atoms and meta[atoms[name]] == (charge,0) and counts[atoms[name]] == nh,
               f'{residue} {name} charge or polar H mismatch')
    _check(all(meta[s] == (0,0) for name,s in atoms.items() if name not in expected),
           f'unexpected {residue} charge')


def validate(full, text, sm, bonds, meta, parents, orders, rec):
    src = _atoms(full.decode('ascii'))
    out = _atoms(text)
    _check(len(sm)==4084 and len(set(sm.values()))==4084, 'heavy map')
    rec['charge_differences'] = []
    _check_donor_sites(src, rec['coordination'])
    groups = defaultdict(dict)
    counts = Counter(parents.values())
    _check(all(meta[h] == (0,0) for h in parents), 'non-neutral polar H')
    for i,s in sm.items():
        a = src[i]
        if a[17:20] in ('ARG','HIS'):
            groups[a[17:27]][a[12:16].strip()] = s
        if a[17:20] == 'CYS' and a[12:16].strip() == 'SG':
            bound = a[21] == 'A' and int(a[22:26]) in CYS
            _check(meta[s] == (-int(bound),0) and counts[s] == int(not bound), 'thiolate state')
        q = a[78:80].strip()
        if q and int(q[::-1]) != meta[s][0]:
            _check(a[17:20] in ('ARG','HIS'), 'unexpected charge conflict')
            rec['charge_differences'].append(dict(source=i, exported=s, site=a[12:27], annotation=q, model=meta[s][0]))
        if i>=3960:
            _check(a[12:16].strip() == out[s][12:16].strip() and a[17:20].strip() == out[s][17:20].strip()
                   and a[21:27] == out[s][21:27] and a[30:54] == out[s][30:54], f'cofactor identity {i}')
    _check(Counter(k[:3] for k in groups) == {'ARG':19,'HIS':12}, 'ARG/HIS site count')
    for label, atoms in groups.items():
        _check_state(label[:3], atoms, meta, counts)
    for k in (602,603,604,606,607,608,609):
        site = {src[i][12:16].strip():s for i,s in sm.items() if src[i][21:27]==f'A{k:4d} '}
        name = out[next(iter(site.values()))][17:20]
        expected = {tuple(sorted((site[a],site[b]))):(order,False) for (a,b),order in orders[name].items()}
        members = set(site.values())
        actual = {pair:v for pair,v in bonds.items() if members.intersection(pair) and not set(pair).intersection(parents)}
        _check(expected==actual, f'CCD bonds at A{k}')
        for atom,s in site.items():
            q = 0
            if name=='SF4':
                q = None if atom.startswith('FE') else -2
            elif (name,atom) in {('SCN','S'),('MET','OXT'),('LPP','O2'),('LPP','O4')}:
                q = -1
            _check(meta[s]==(q,0), f'formal charge at A{k} {atom}')
        hs = [h for h,p in parents.items() if p in members]
        if name=='MET':
            _check(len(hs)==2 and all(parents[h]==site['N'] for h in hs)
                   and sorted(pi.xyz(out[h]) for h in hs)==sorted(map(tuple,rec['amine'])), 'amine H mapping')
            for h in hs:
                _check(math.dist(pi.xyz(out[h]),pi.xyz(out[sm[3964]])) >= 2.4, 'MET H too close to Fe')
        else:
            _check(not hs, f'unexpected polar H at A{k}')
    for link in rec['coordination']:
        i,j = link['source_serials']
        a,b = sm[i],sm[j]
        link['exported_serials'] = [a,b]
        _check(tuple(sorted((a,b))) not in bonds, 'spurious covalent coordination')
    for item in rec['tail']:
        i = item['serial']
        s = sm[i]
        _check(tuple(item['xyz']) == pi.xyz(out[s]) and
               1.48 < math.dist(pi.xyz(out[sm[i-1]]), pi.xyz(out[s])) < 1.56, 'lipid tail geometry')
        _check(all(math.dist(item['xyz'],pi.xyz(out[h]))>2.0 for h in parents), 'added tail to H clash')
