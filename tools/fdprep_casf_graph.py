"""Two pinned noncovalent clashes: require the companion protein MOL2 heavy graph.

Do not edit the PDB or an explicit bond. Reject all other source pairs. Meeko's
proximity-only inter-residue guess is excluded before template matching, then
all output heavy edges are checked. Geometry (including the clash) is unchanged.
"""
import hashlib
import math

PAIRS = {
    'e4fcd750e240e084f629810f1575a084137a356423fe0d7ec8a78446bdfd6ab2':
        ('4d3f6685fb58e76ba423d0cbcb7495ceefd27eadf7a060021e672aa0c520fd2a',
         ('A:70','A:73'), ('OE1','NH1')),
    '6b9b0007a8fff4d4443059dd60552e7a054d68104d686dd2fa8e8bc642011dfb':
        ('67460a9f3cf52775798dda27bf6093e00cd0e3cd30e01a2789e028a8a458f852',
         ('A:15','A:33'), ('CD2','NZ')),
}


def prepare(data, mol2):
    spec = PAIRS.get(hashlib.sha256(data).hexdigest())
    if not spec or hashlib.sha256(mol2).hexdigest()!=spec[0]:
        raise ValueError('unrecognized CASF heavy PDB / protein MOL2 pair')
    sha, residues, names = spec
    lines = data.decode('ascii').splitlines()
    if any(l.startswith(('CONECT','LINK','HETATM','SSBOND','MODRES')) for l in lines):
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
    distance = math.dist(*(contact[r] for r in residues))
    if not 1.5<distance<1.8:
        raise ValueError('unexpected CASF clash distance')
    return edges, dict(mol2_sha256=sha,residues=residues,atoms=names,distance_A=distance,
                       heavy_atoms=len(serials),heavy_edges=len(edges),policy='casf-clash-v1')


def validate(edges, serial_map, bonds):
    heavy = set(serial_map.values())
    if len(heavy)!=len(serial_map) or set(serial_map)!={i for edge in edges for i in edge}:
        raise ValueError('CASF serial mapping mismatch')
    expected = {tuple(sorted((serial_map[i],serial_map[j]))) for i,j in edges}
    actual = {(i,j) for i,j in bonds if i in heavy and j in heavy}
    if expected!=actual:
        raise ValueError('prepared heavy graph differs from CASF protein MOL2')
