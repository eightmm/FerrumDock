"""Add-only PB2 hypotheses: ser11 00-00, nad10 cis 130, olc12 forward.

The branches are fixed before docking. No observed coordinates are replaced.
They do not establish a unique conformation or a complete polymer sequence.
"""
from collections import defaultdict
import math
from pathlib import Path

import numpy as np
import meeko_offline as pi

PINS = {
    'ser00': ('8441d8e5f683d60eac9fbb15842891492e9b7cceafee631e60a29951fd0a01fb',
              '348328d33a33587f0ec6ecc21701bc2569a487d9ec9572bffc52395a3f960013', 10),
    'nad130': ('39ffa0aaba6e5ef423cd029d9191c497bb4e96c6ee0202f06ecba796e8f7894a',
               '964a6c59bf447165d776a0e5af729edf9f7b267538d5857e3b9abc894412161a', 8),
    'olc-forward': ('3dcaf3bb27d8e57d7172bc5f75f3c9d045671151192d87e59295033a5de2a7c4',
                    '59f7f80da7e0a63e7f21948932e03b203c7df2b0aac17be05694ea599b824541', 187),
}
CCD = {'NAD': 'f202c206d06c8aafa01516df17e91d21a6c60ed1a02f815e60bca00d12a62439',
       'OLC': 'a617a149c3e00a0ee064acc64db04a7d772f67d23250d5a70e93cf1e7e1a6c5a',
       '2PE': 'c925b31512a6ae667eb757fd1e644e8b4098f4f99615ac5e5be073b2b45d0c93'}
norm = np.linalg.norm


def check(ok, msg):
    if not ok:
        raise ValueError('PB2 completion: ' + msg)


def unit(x):
    check(norm(x) > 1e-8, 'degenerate frame')
    return x / norm(x)


def frame(a, b, c):
    u = unit(c-b)
    v = unit(a-b-u*((a-b) @ u))
    return u, v, np.cross(u, v)


def place(a, b, c, length, theta, phi):
    u, v, w = frame(a, b, c)
    p = math.radians(phi)
    return c + length * (-math.cos(theta)*u + math.sin(theta)*(math.cos(p)*v + math.sin(p)*w))


def component(root, code):
    import gemmi
    data = (Path(root)/'ccd'/f'{code}.cif').read_bytes()
    check(pi.sha256(data) == CCD[code], 'unverified ' + code)
    block = gemmi.cif.read_string(data.decode('ascii')).sole_block()
    cols = ['atom_id', 'type_symbol'] + [f'pdbx_model_Cartn_{a}_ideal' for a in 'xyz']
    ideal = {n: np.array([x,y,z], float) for n,e,x,y,z in block.find('_chem_comp_atom.', cols) if e != 'H'}
    edges = {tuple(sorted((i,j))): order for i,j,order in block.find(
        '_chem_comp_bond.', ['atom_id_1','atom_id_2','value_order']) if i in ideal and j in ideal}
    adj = {i: {j for pair in edges if i in pair for j in pair} for i in ideal}
    skip = {i: set().union(*(adj[j] for j in adj[i])) for i in ideal}
    return ideal, edges, skip


def serine(sites, site):
    prev = sites[f'ARG {site[4]} 262 ']
    n = sites[site]['N']
    a, c = prev['CA'], prev['C']
    check(1.2 < norm(c-n) < 1.45, 'ARG–SER peptide')
    ca = place(a,c,n,1.458,math.radians(121.7),180)
    cc = place(c,n,ca,1.525,math.radians(111.2),-60)
    o = place(n,ca,cc,1.231,math.radians(120.8),135)
    u,v = unit(n-ca),unit(cc-ca)
    bis = math.cos(math.radians(110.5))*(u+v)/(1+u@v)
    cb = ca + 1.53*(bis + unit(np.cross(u,v))*math.sqrt(1-bis@bis))
    og = place(n,ca,cb,1.417,math.radians(110.8),-60)
    check(np.linalg.det([n-ca,cc-ca,cb-ca]) > 2 and 3.65 < norm(a-ca) < 3.95, 'SER chirality or spacing')
    check(min(norm(i-j) for i,j in [(cc,og),(o,cb),(o,og),(n,o),(n,og)]) > 2.5, 'SER internal contact')
    return dict(zip(('CA','C','O','CB','OG'), np.round([ca,cc,o,cb,og],3)))


def nicotinamide(a, q):
    missing = set(q)-set(a)
    check(missing == set('C2N C3N C4N C5N C6N C7N O7N N7N'.split()), 'NAD site inventory')
    # Transfer rigid ring from the CCD frame into the observed O4D-C1D-N1N
    # frame. Rotation about C1D-N1N is underdetermined, not an observed angle.
    z, x, y = frame(q['C2N'], q['C1D'], q['N1N'])
    u,v,w = frame(a['O4D'], a['C1D'], a['N1N'])
    phi = math.radians(130)
    axis = math.cos(phi)*v + math.sin(phi)*w
    rot = np.column_stack([axis, np.cross(u,axis), u]) @ np.vstack([x,y,z])
    check(abs(np.linalg.det(rot)-1) < 1e-8, 'NAD reflection')
    return {n: np.round(a['N1N'] + rot @ (q[n]-q['N1N']),3) for n in sorted(missing)}


def lipid_head(a, q):
    if 'O19' not in a:
        c = a['C1']
        a['O19'] = np.round(c-norm(q['O19']-q['C1'])*unit(unit(a['C2']-c)+unit(a['O20']-c)),3)
    if 'O23' not in a:
        c = a['C22']
        u,v = unit(a['C21']-c),unit(a['C24']-c)
        w = -(u+v)/(3*(1+u@v))
        a['O23'] = np.round(c+norm(q['O23']-q['C22'])*(w-math.sqrt(1-w@w)*unit(np.cross(u,v))),3)
    check(np.linalg.det([a[k]-a['C22'] for k in ('C21','O23','C24')]) > 2, 'OLC glycerol chirality')


def grow(site, atoms, ccd, external):
    from scipy.spatial import cKDTree
    q, _, skip = ccd
    tree = cKDTree(external)
    oleoyl = site.startswith('OLC')
    chain = (['O20'] + [f'C{i}' for i in range(1,19)] if oleoyl else
             [('O' if i%3 == 1 else 'C')+str(i) for i in range(1,29)])
    beam = [(0., atoms, ())]
    for j,k in enumerate(chain):
        if k in atoms:
            continue
        check(j >= 3, 'missing tail anchors')
        start, prev, end = chain[j-3:j]
        theta = math.acos(unit(q[prev]-q[end]) @ unit(q[k]-q[end]))
        bond = norm(q[k]-q[end])
        angles = [180,-60,60] if oleoyl else [-60,60,180]
        if oleoyl and k in ('C10','C11','C12'):
            angles = [0] if k == 'C11' else [120,-120,0]
        trials = []
        for score, a, history in beam:
            internal = np.array([v for n,v in a.items() if n not in skip[k]])
            for pos, angle in enumerate(angles):
                z = np.round(place(a[start],a[prev],a[end],bond,theta,angle),3)
                outside, inside = tree.query(z)[0], norm(internal-z,axis=1).min()
                if min(outside, inside) <= 2.5:
                    continue
                cost = score + (.28 if pos else 0) + 4*max(0,3.55-outside)**2 + 2*max(0,3.05-inside)**2
                trials.append((cost, {**a,k:z}, history+(angle,)))
        beam = sorted(trials, key=lambda t: (t[0],t[2]))[:24]
        check(beam, f'no clash-free extension {site} {k}')
    a = beam[0][1]
    if oleoyl:
        axis = a['C10']-a['C9']
        normals = [unit(np.cross(axis,a[n]-a['C9'])) for n in ('C8','C11')]
        check(normals[0]@normals[1] > .95 and 2.65 < norm(a['C8']-a['C11']) < 3.15, 'OLC 9Z')
    return a, beam[0][2]


def prepare(raw, selected, model, header, root):
    check(model in PINS, 'unknown model')
    source_hash, hdr_hash, count = PINS[model]
    check(pi.sha256(raw) == source_hash and pi.sha256(Path(header).read_bytes()) == hdr_hash,
          'source/header mismatch')
    sites, anchors, hydrogens = defaultdict(dict), {}, []
    lines = selected.decode('ascii').splitlines(True)
    last = 0
    for line in lines:
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        last = max(last, int(line[6:11]))
        key = line[17:27]
        point = np.array(pi.xyz(line))
        if line[76:78].strip() == 'H':
            hydrogens.append(point)
        else:
            name = line[12:16].strip()
            check(name not in sites[key], 'duplicate heavy name')
            sites[key][name] = point
            anchors[key] = line
    specs, torsions = {}, {}
    def other(site):
        return np.array([p for k,a in sites.items() if k != site for p in a.values()])
    if model == 'ser00':
        keys = ['SER A 263 ', 'SER B 263 ']
    elif model == 'nad130':
        keys = ['NAD B 401 ']
    else:
        keys = [f'OLC A {i} ' for i in range(402,415)] + ['2PE A 415 ', '2PE A 416 ']
    original = {k: set(sites[k]) for k in keys}
    for k in keys:
        check(k in anchors, 'missing site ' + k)
        if k[:3] not in specs and k[:3] != 'SER':
            specs[k[:3]] = component(root,k[:3])
        if k.startswith('OLC'):
            lipid_head(sites[k], specs['OLC'][0])
    for k in keys:
        if model == 'ser00':
            check(original[k] == {'N'}, 'expected only SER N')
            sites[k].update(serine(sites,k))
            torsions[k] = (-60,-45,-60)
        elif model == 'nad130':
            sites[k].update(nicotinamide(sites[k],specs['NAD'][0]))
            torsions[k] = (130,)
        else:
            sites[k], torsions[k] = grow(k,sites[k],specs[k[:3]],other(k))
    added, insert = [], defaultdict(list)
    for k in keys:
        a = sites[k]
        names = [n for n in a if n not in original[k]]
        if model != 'ser00':
            ideal, edges, skip = specs[k[:3]]
            check(a.keys() == ideal.keys(), 'incomplete CCD site')
            for i,j in edges:
                if model != 'nad130' or i in names or j in names:
                    check(abs(norm(a[i]-a[j])-norm(ideal[i]-ideal[j])) <= .1, 'bond error')
            names.sort()
        env, anchor = other(k), anchors[k]
        for n in names:
            xyz = a[n]
            distances = norm(env-xyz,axis=1)
            if model == 'ser00' and n == 'CA':
                distances[norm(env-sites[f'ARG {k[4]} 262 ']['C'],axis=1)<.001] = np.inf
            clearance = float(distances.min())
            if model != 'ser00':
                clearance = min(clearance, min(norm(xyz-v) for i,v in a.items() if i not in skip[n]))
            check(clearance > 2.5 and (not hydrogens or norm(np.array(hydrogens)-xyz,axis=1).min() >= 1.65),
                  f'contact {k} {n}')
            serial = last+len(added)+1
            line = (f'{anchor[:6]}{serial:5d}  {n:<3}' + anchor[16:30] + ''.join(f'{v:8.3f}' for v in xyz)
                    + '  0.00  0.00' + anchor[66:76] + f'{n[0]:>2}  \n')
            check(line[17:27] == k and np.array_equal(pi.xyz(line),xyz), 'PDB placement overflow')
            insert[anchor].append(line)
            added.append(dict(site=k,name=n,serial=serial,xyz=xyz.tolist(),clearance_A=float(clearance)))
    check(len(added) == count, 'unexpected completion size')
    data = ''.join(l+''.join(insert[l]) for l in lines).encode('ascii')
    check(b''.join(l for l in data.splitlines(True) if not (l.startswith((b'ATOM  ',b'HETATM'))
          and int(l[6:11]) > last)) == selected, 'observed records changed')
    return data, dict(model=model,header_sha256=hdr_hash,added=added,torsions=torsions,
                      ccd={k:CCD[k] for k in specs},identifiable=False)


def validate(record, working, mapping, bonds, metadata, parents, root):
    """Require exact added coordinates, exported heavy graph, charge and polar H."""
    from collections import Counter
    sites = defaultdict(dict)
    for line in working.decode('ascii').splitlines():
        if line.startswith(('ATOM  ','HETATM')) and line[76:78].strip() != 'H':
            sites[line[17:27]][line[12:16].strip()] = line
    for item in record['added']:
        line = sites[item['site']][item['name']]
        check(list(pi.xyz(line)) == item['xyz'], 'added atom moved')
        item['exported'] = mapping[int(line[6:11])]
    specs = {code:component(root,code) for code in record['ccd']}
    keys = list(record['torsions'])
    if record['model'] == 'nad130':
        keys.insert(0, 'NAD A 401 ')
    control = None
    for key in keys:
        ids = {mapping[int(l[6:11])]: n for n,l in sites[key].items()}
        formal = {n:metadata[i][0] for i,n in ids.items() if metadata[i][0] != 0}
        polar = Counter(ids[i] for i in parents.values() if i in ids)
        graph, external = {}, []
        for (i,j),(order,_) in bonds.items():
            if i in ids and j in ids:
                graph[tuple(sorted((ids[i],ids[j])))] = order
            elif (i in ids or j in ids) and i not in parents and j not in parents:
                external.append((i,j))
        code = key[:3]
        if code == 'SER':
            prev = mapping[int(sites[f'ARG {key[4]} 262 ']['C'][6:11])]
            nitrogen, = [i for i,n in ids.items() if n=='N']
            check(external == [tuple(sorted((prev,nitrogen)))] and not formal and polar == {'N':1,'OG':1},
                  'SER peptide, charge or hydrogen')
            expected = {('CA','N'):'single', ('C','CA'):'single', ('C','O'):'double',
                        ('CA','CB'):'single', ('CB','OG'):'single'}
            check(graph == expected, 'SER heavy graph')
            continue
        ideal, edges, _ = specs[code]
        check(not external and set(ids.values()) == set(ideal) and graph.keys() == edges.keys(), 'CCD edges')
        if code == 'NAD':
            check(polar['N7N'] == 2 and not polar['N1N'] and formal.get('N1N') == 1
                  and formal.get('O2N') == -1, 'NAD state')
            if control is not None:
                check(control == (graph,polar,formal), 'NAD chains disagree')
            control = graph,polar,formal
        else:
            check(not formal and sorted(polar.elements()) == (['O23','O25'] if code=='OLC' else ['O1','O28']),
                  'OLC/2PE charge or hydrogen')
            check(graph == {e:{'SING':'single','DOUB':'double'}[v] for e,v in edges.items()}, 'OLC/2PE orders')
