"""Pinned CASF inputs: require the companion protein MOL2 heavy graph.

Do not edit the PDB or an explicit bond. Reject all other source pairs. Meeko's
proximity-only inter-residue guess is excluded before template matching, then
all output heavy edges are checked. Geometry (including the clash) is unchanged.
"""
import hashlib
import math

TERMINAL = '012ca58206f0a23bd3918906110771d9025979862acf778d80cff081e79d69ad'
PAIRS = {
    TERMINAL: ('8da04c76080ad510d674a20fc73082f91518df0cec14659f02e1586ef2c122f6', (), ()),
    'b78da58dedb3716eba9ca034f231af7e8a232bd16b6f68aab998fbcbcff657d6':
        ('76ce642d458947fb2b26da7b59360ae723cd2924bd78db6d605d241ace73e66e', (), ()),
    'a60b0e4bc7ad162fbc0cef1fa656153cd648071432770908c4d77c4608d0d96e':
        ('17eee136f091178ed720c9a310cb6453d6c606c5477009035f4d3f903855521f', (), ()),
    '045612dfe89fcfbf6c6812706609572330b7de1d97992e846d9540abf5ccc5be':
        ('f30dafa79ec71f7f47b58e33975acf2bb4d711172123c98776022741f0afd978', (), ()),
    'e2ad5682663923c1c4326c15901349efcb9c261ebc1fea45cb15fc1ebca98cbf':
        ('678d7099b436c30c9229d859dd58ea3e844fcd64071ca9399c155d266416d26c', (), ()),
    'e4fcd750e240e084f629810f1575a084137a356423fe0d7ec8a78446bdfd6ab2':
        ('4d3f6685fb58e76ba423d0cbcb7495ceefd27eadf7a060021e672aa0c520fd2a',
         ('A:70','A:73'), ('OE1','NH1')),
    '6b9b0007a8fff4d4443059dd60552e7a054d68104d686dd2fa8e8bc642011dfb':
        ('67460a9f3cf52775798dda27bf6093e00cd0e3cd30e01a2789e028a8a458f852',
         ('A:15','A:33'), ('CD2','NZ')),
}


def terminal_oxygen(data):
    """Pinned A535 model only. The observed OXT fixes the carboxyl plane."""
    from fdprep_carbonyl import _Atom, _angle, _sub, _unit, CO_LENGTH
    if hashlib.sha256(data).hexdigest()!=TERMINAL:
        raise ValueError('unrecognized terminal model input')
    lines = data.decode('ascii').splitlines(keepends=True)
    atoms = [_Atom(i,l) for i,l in enumerate(lines) if l.startswith('ATOM  ')]
    tail = {a.name:a for a in atoms if a.key==('A',535,' ','THR')}
    ca,c,ox = (tail[k] for k in ('CA','C','OXT'))
    if ('O' in tail or atoms[-1]!=ox or not all(a.observed_heavy for a in (ca,c,ox)) or
            not 1.45<=math.dist(ca.xyz,c.xyz)<=1.60 or not 1.15<=math.dist(c.xyz,ox.xyz)<=1.35 or
            not 110<=_angle(ca.xyz,c.xyz,ox.xyz)<=130):
        raise ValueError('invalid terminal anchors')
    u,v = (_unit(_sub(c.xyz,a.xyz)) for a in (ca,ox))
    direction = _unit(tuple(x+y for x,y in zip(u,v)))
    point = tuple(round(x+CO_LENGTH*w,3) for x,w in zip(c.xyz,direction))
    clearance = min(math.dist(point,a.xyz) for a in atoms if a not in (c,ca,ox))
    if clearance<2.5 or not 2.05<=math.dist(point,ox.xyz)<=2.35:
        raise ValueError('blocked terminal model')
    serial = 8186  # above all source atom and TER serials, including removed H
    line = f'ATOM  {serial:5}  O   THR A 535    '+''.join(f'{x:8.3f}' for x in point)+'  0.00  0.00           O  \n'
    lines.insert(c.index+1,line)
    return ''.join(lines).encode('ascii'),dict(policy='oxt-anchored-v1',serial=serial,atom='O',
        residue=['A',535,'','THR'],xyz=point,anchors=[ca.serial,c.serial,ox.serial],
        edge=[c.serial,serial],clearance_A=clearance)


def prepare(data, mol2):
    spec = PAIRS.get(hashlib.sha256(data).hexdigest())
    if not spec or hashlib.sha256(mol2).hexdigest()!=spec[0]:
        raise ValueError('unrecognized CASF heavy PDB / protein MOL2 pair')
    sha, residues, names = spec
    lines = data.decode('ascii').splitlines()
    forbidden = ('LINK','HETATM','MODRES') + (('CONECT','SSBOND') if residues else ())
    if any(l.startswith(forbidden) for l in lines):
        raise ValueError('unexpected explicit connectivity or modification')
    pdb = [l for l in lines if l.startswith('ATOM  ')]
    _, body = mol2.decode('ascii').split('@<TRIPOS>ATOM')
    atoms, tail = body.split('@<TRIPOS>BOND')
    heavy = [l.split() for l in atoms.splitlines() if l.strip() and l.split()[5]!='H']
    serials, sites, contact = {}, {}, {}
    for line, fields in zip(pdb,heavy,strict=True):
        i = int(fields[0])
        point = tuple(float(line[j:j+8]) for j in (30,38,46))
        if (i in serials or fields[1]!=line[12:16].strip() or
                fields[5].split('.')[0].upper()!=line[76:78].strip() or
                math.dist(point,tuple(map(float,fields[2:5])))>0.001):
            raise ValueError('CASF heavy atom identity drift')
        serials[i] = int(line[6:11])
        sites[i] = f'{line[21]}:{int(line[22:26])}'
        if sites[i] in residues and fields[1]==names[residues.index(sites[i])]:
            contact[sites[i]] = point
    edges = set()
    for line in tail.split('@<TRIPOS>')[0].splitlines():
        if not line.strip():
            continue
        _,left,right,order,*_ = line.split()
        i,j = int(left),int(right)
        if i not in serials or j not in serials:
            continue
        edge = tuple(sorted((serials[i],serials[j])))
        if (order not in ('1','2','ar','am') or edge in edges or i==j or
                {sites[i],sites[j]}==set(residues)):
            raise ValueError('ambiguous or explicit CASF bond')
        edges.add(edge)
    if not residues:
        explicit = explicit_edges(lines)
        if not explicit<=edges:
            raise ValueError('CASF MOL2 contradicts explicit protein connectivity')
        return edges, dict(mol2_sha256=sha,heavy_atoms=len(serials),heavy_edges=len(edges),
                           explicit_edges=len(explicit),policy='casf-topology-v1')
    distance = math.dist(*(contact[r] for r in residues))
    if not 1.5<distance<1.8:
        raise ValueError('unexpected CASF clash distance')
    return edges, dict(mol2_sha256=sha,residues=residues,atoms=names,distance_A=distance,
                       heavy_atoms=len(serials),heavy_edges=len(edges),policy='casf-clash-v1')


def explicit_edges(lines):
    sulfur = {(l[21],int(l[22:26])):int(l[6:11]) for l in lines if l.startswith('ATOM  ') and l[12:20]==' SG  CYS'}
    edges = set()
    for l in lines:
        if l.startswith('CONECT'):
            edges.update(tuple(sorted((int(l[6:11]),int(l[j:j+5]))))
                         for j in range(11,len(l.rstrip()),5) if l[j:j+5].strip())
        elif l.startswith('SSBOND'):
            ends = [(l[j],int(l[j+2:j+6])) for j in (15,29)]
            if any(k not in sulfur for k in ends):
                raise ValueError('missing CASF disulfide endpoint')
            edges.add(tuple(sorted(sulfur[k] for k in ends)))
    return edges


def extend_model(data, working, edges, receipt):
    """Allow only recorded insertions and same-residue edges incident to them."""
    added = {a['serial'] for a in receipt['added']}
    lines = working.splitlines(keepends=True)
    def serial(l):
        return int(l[6:11]) if l.startswith(b'ATOM  ') else None
    sites = {serial(l):l[17:27] for l in lines if serial(l) is not None}
    if (not added or len(added)!=len(receipt['added']) or
            b''.join(l for l in lines if serial(l) not in added)!=data):
        raise ValueError('CASF repair altered observed records')
    extra = set()
    for i,j in receipt['added_edges']:
        if (i>=j or i not in sites or j not in sites or sites[i]!=sites[j] or
                not {i,j}&added or (i,j) in extra):
            raise ValueError('invalid modeled side-chain edge')
        extra.add((i,j))
    if not added<={x for e in extra for x in e}:
        raise ValueError('unconnected modeled atom')
    return edges | extra


def polymer_from_graph(heavy, edges, templates, prep):
    """Supply adjacency only for matching. Meeko templates own bond orders and charges."""
    import meeko_offline as pi
    blocks, mapping = {}, {}
    for line in heavy:
        key = f'{line[21]}:{int(line[22:26])}'
        serial = int(line[6:11])
        block = blocks.setdefault(key,[])
        if (line[16]!=' ' or line[26]!=' ' or serial in mapping or
                (block and block[0][17:20]!=line[17:20])):
            raise ValueError('ambiguous CASF residue')
        mapping[serial] = (key,len(block))
        block.append(line)
    raw, links = {}, {}
    for k,block in blocks.items():
        mol = pi.Chem.MolFromPDBBlock('\n'.join(block)+'\n',sanitize=False,removeHs=False,proximityBonding=False)
        if mol is None or mol.GetNumAtoms()!=len(block) or mol.GetNumBonds():
            raise ValueError('unexpected CASF parser topology')
        for atom,line in zip(mol.GetAtoms(),block,strict=True):
            if atom.GetPDBResidueInfo().GetSerialNumber()!=int(line[6:11]):
                raise ValueError('CASF residue atom order drift')
        raw[k] = (pi.Chem.RWMol(mol),block[0][17:20])
    for left,right in sorted(edges):
        a,i = mapping[left]
        b,j = mapping[right]
        if a==b:
            raw[a][0].AddBond(i,j,pi.Chem.BondType.SINGLE)
        else:
            ends = {blocks[a][i][12:16].strip(),blocks[b][j][12:16].strip()}
            if ends not in ({'C','N'},{'SG'}):
                raise ValueError('unsupported CASF inter-residue link')
            links.setdefault((a,b),[]).append((i,j))
    for mol,_ in raw.values():
        mol.UpdatePropertyCache(strict=False)
    polymer = pi.Polymer(raw,links,templates,prep)
    if set(polymer.get_valid_monomers())!=set(blocks):
        raise ValueError('incomplete CASF template match')
    return polymer


def validate(edges, serial_map, bonds):
    heavy = set(serial_map.values())
    if len(heavy)!=len(serial_map) or set(serial_map)!={i for edge in edges for i in edge}:
        raise ValueError('CASF serial mapping mismatch')
    expected = {tuple(sorted((serial_map[i],serial_map[j]))) for i,j in edges}
    actual = {(i,j) for i,j in bonds if i in heavy and j in heavy}
    if expected!=actual:
        raise ValueError('prepared heavy graph differs from CASF protein MOL2')
