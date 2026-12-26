"""Experimental added-only alpha carbon placement for an intact internal peptide."""
import math

from fdprep_carbonyl import SIDE, _Atom, _angle, _dihedral


def _position(prev, site, nxt):
    import numpy as np
    from scipy.optimize import least_squares
    cp, cap, op = [np.array(prev[k].xyz) for k in ('C', 'CA', 'O')]
    n, c, o = [np.array(site[k].xyz) for k in ('N', 'C', 'O')]
    nn, can = [np.array(nxt[k].xyz) for k in ('N', 'CA')]
    norm = np.linalg.norm

    def unit(x):
        if norm(x) < 1e-6:
            raise ValueError('degenerate backbone')
        return x / norm(x)

    if not (1.25 <= norm(cp-n) <= 1.42 and 1.25 <= norm(c-nn) <= 1.42
            and 1.15 <= norm(c-o) <= 1.32 and 1.15 <= norm(cp-op) <= 1.32
            and 2.30 <= norm(c-n) <= 2.63 and 1.40 <= norm(cp-cap) <= 1.65
            and 1.35 <= norm(nn-can) <= 1.60):
        raise ValueError('incompatible observed peptide distances')
    seed = c - 1.525 * unit(unit(o-c) + unit(nn-c))
    planes = [unit(np.cross(cap-cp, n-cp)), unit(np.cross(nn-c, o-c))]

    def residual(x):
        return [(norm(x-n)-1.458)/0.02, (norm(x-c)-1.525)/0.02,
                (_angle(n, x, c)-111.2)/3, (_angle(cp, n, x)-121.7)/3,
                (_angle(x, c, o)-120.8)/3, (_angle(x, c, nn)-116.2)/3,
                np.dot(x-n, planes[0])/0.10, np.dot(x-c, planes[1])/0.10]

    fit = least_squares(residual, seed, max_nfev=100)
    x = np.round(fit.x, 3)
    errors = residual(x)
    if (not fit.success or not np.isfinite(x).all() or norm(x-seed) > 0.30
            or max(abs(v) for v in errors) > 2.5
            or min(abs(_dihedral(cap, cp, n, x)), abs(_dihedral(x, c, nn, can))) < 155):
        raise ValueError('invalid alpha-carbon peptide geometry')
    return tuple(float(v) for v in x)


def repair(data):
    """Only an isolated N/C/O-only residue; never bridge chain gaps."""
    lines = data.decode('ascii').splitlines(True)
    atoms = [_Atom(i, l) for i, l in enumerate(lines) if l.startswith(('ATOM  ', 'HETATM'))]
    groups = {}
    for a in atoms:
        groups.setdefault(a.key, []).append(a)
    sites = [k for k, g in groups.items() if k[3] in SIDE and k[3] not in ('GLY', 'PRO', 'CYS')
             and {a.name for a in g} == {'N', 'C', 'O'} and g[0].record == 'ATOM  ']
    if not sites:
        return data, []
    if len(sites) != 1 or any(l.startswith(('MODEL ', 'ENDMDL', 'ANISOU', 'SIGATM', 'SIGUIJ', 'LINK  ', 'MODRES')) for l in lines):
        raise ValueError('ambiguous alpha-carbon repair context')
    key, = sites
    keys = list(groups)
    i = keys.index(key)
    if i == 0 or i+1 == len(keys) or key[2] != ' ':
        raise ValueError('terminal or inserted alpha-carbon site')
    fragment = []
    previous = None
    for j, required in zip((-1, 0, 1), ({'CA','C','O'}, {'N','C','O'}, {'N','CA'})):
        k = keys[i+j]
        group = groups[k]
        if (k[:3] != (key[0], key[1]+j, ' ') or k[3] not in SIDE or group[0].record != 'ATOM  '
                or group[-1].index-group[0].index+1 != len(group)
                or (previous is not None and group[0].index != previous+1)):
            raise ValueError('alpha-carbon chain break')
        previous = group[-1].index
        by_name = {a.name: a for a in group}
        if (len(by_name) != len(group) or not required <= by_name.keys()
                or any(not by_name[n].observed_heavy or by_name[n].element != n[0] for n in required)):
            raise ValueError('untrusted alpha-carbon anchors')
        fragment.append(by_name)
    point = _position(*fragment)
    for a in atoms:
        if a.key == key or (a.key == keys[i-1] and a.name == 'C') or (a.key == keys[i+1] and a.name == 'N'):
            continue
        if math.dist(a.xyz, point) < (1.65 if a.element == 'H' else 2.50):
            raise ValueError(f'alpha carbon clashes with atom {a.serial}')
    serial = max([a.serial for a in atoms] + [int(l[6:11]) for l in lines if l.startswith('TER') and l[6:11].strip()]) + 1
    coords = ''.join(f'{v:8.3f}' for v in point)
    if serial > 99999 or len(coords) != 24 or len({a.serial for a in atoms}) != len(atoms):
        raise ValueError('invalid alpha-carbon serial or coordinate')
    anchor = fragment[1]['N'].index
    record = f'ATOM  {serial:5}  CA  {lines[anchor][17:27]}   {coords}  0.00  0.00           C  \n'
    lines.insert(anchor+1, record)
    return ''.join(lines).encode('ascii'), [dict(serial=serial, residue=key, atom='CA', xyz=point,
        rule='internal-trans-alpha-v1', anchors=[[a.serial for name, a in group.items() if name in ('N','C','CA','O')]
                                              for group in fragment])]
