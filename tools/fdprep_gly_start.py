"""Explicit same-structure azimuth transfer for one missing chain-start GLY N."""
import math
import re

from fdprep_carbonyl import _Atom, SIDE, _angle


def repair(data, request):
    import numpy as np
    label, donor = request
    if not re.fullmatch(r'[A-Za-z0-9]:-?[0-9]{1,4}', label) or not re.fullmatch('[A-Za-z0-9]', donor):
        raise ValueError('expected CHAIN:NUMBER and donor chain')
    chain, number = label.split(':')
    n = int(number)
    if chain == donor:
        raise ValueError('donor must be a different chain')
    lines = data.decode('ascii').splitlines(True)
    if any(l.startswith(('MODEL', 'ENDMDL', 'LINK', 'MODRES', 'ANISOU', 'SIGATM', 'SIGUIJ')) for l in lines):
        raise ValueError('unreviewed glycine backbone context')
    atoms = [_Atom(i, l) for i, l in enumerate(lines) if l.startswith(('ATOM  ', 'HETATM'))]
    serials = {a.serial for a in atoms}
    if len(serials) != len(atoms) or not atoms or any(a.alt != ' ' for a in atoms):
        raise ValueError('ambiguous glycine input')
    groups = {}
    for a in atoms:
        if a.chain in (chain, donor) and a.record == 'ATOM  ':
            groups.setdefault(a.chain, {}).setdefault(a.key, []).append(a)
    table = {}
    seq = []
    for c in (chain, donor):
        keys = list(groups.get(c, {}))[:5]
        if (len(keys) != 5 or keys[0][3] != 'GLY' or
                any(k[:3] != (c, n+i, ' ') or k[3] not in SIDE for i, k in enumerate(keys))):
            raise ValueError('expected five contiguous standard residues from chain-start GLY')
        seq.append([k[3] for k in keys])
        fragment = [a for k in keys for a in groups[c][k]]
        if fragment[-1].index-fragment[0].index+1 != len(fragment):
            raise ValueError('discontinuous glycine transfer fragment')
        for k in keys:
            group = groups[c][k]
            names = {a.name: a for a in group}
            required = {'N', 'CA', 'C', 'O'}
            if c == chain and k[1] == n:
                required.remove('N')
                if names.keys() != required:
                    raise ValueError('recipient must contain exactly GLY CA, C, O')
            if (len(group) != len(names) or not required <= names.keys() or
                    any(not names[x].observed_heavy or names[x].element != x[0] for x in required)):
                raise ValueError('untrusted glycine transfer anchors')
            table[c, k[1]] = names
        for j in range(n, n+4):
            if not 1.20 < math.dist(table[c,j]['C'].xyz, table[c,j+1]['N'].xyz) < 1.45:
                raise ValueError('broken transfer fragment peptide')
    if seq[0] != seq[1]:
        raise ValueError('glycine transfer sequence mismatch')
    local = {a.serial for c in (chain, donor) for a in table[c,n].values()}
    for l in lines:
        if l.startswith('CONECT') and any(int(l[i:i+5]) in local for i in range(6, len(l.rstrip()), 5)):
            raise ValueError('explicit connectivity at transfer site')
    anchors = [(j, name) for j in range(n, n+3) for name in ('N', 'CA', 'C', 'O') if j != n or name != 'N']
    x, y = [np.array([table[c,j][name].xyz for j, name in anchors]) for c in (chain, donor)]
    x -= x.mean(0)
    y -= y.mean(0)
    u, _, vt = np.linalg.svd(y.T @ x)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    errors = np.linalg.norm(y @ rotation - x, axis=1)
    rms = float(np.sqrt(np.mean(errors**2)))
    if rms >= .15 or errors.max() >= .30:
        raise ValueError('glycine local backbone fit outside transfer bounds')

    def unit(v):
        length = np.linalg.norm(v)
        if length < 1e-8:
            raise ValueError('degenerate glycine frame')
        return v / length

    def frame(c):
        ca, carbon, oxygen = [np.array(table[c,n][name].xyz) for name in ('CA', 'C', 'O')]
        if not 1.43 < np.linalg.norm(carbon-ca) < 1.62 or not 1.15 < np.linalg.norm(oxygen-carbon) < 1.32:
            raise ValueError('invalid glycine anchor lengths')
        axis = unit(carbon-ca)
        normal = unit(np.cross(axis, oxygen-ca))
        return np.array([axis, np.cross(normal, axis), normal])

    ref = table[donor,n]
    shift = np.array(ref['N'].xyz)-ref['CA'].xyz
    if abs(np.linalg.norm(shift)-1.458) >= .06 or abs(_angle(*(ref[x].xyz for x in ('N','CA','C')))-111.2) >= 6:
        raise ValueError('invalid donor N geometry')
    direction = frame(donor) @ unit(shift)
    theta = math.radians(111.2)
    vector = np.r_[math.cos(theta), math.sin(theta)*unit(direction[1:])] @ frame(chain)
    site = table[chain,n]
    point = tuple(map(float, np.round(site['CA'].xyz + 1.458*vector, 3)))
    for a in atoms:
        if a.key == site['CA'].key and a.name == 'CA':
            continue
        cutoff = 2.2 if a.key == site['CA'].key else (1.65 if a.element in ('H', 'D') else 2.5)
        if math.dist(point, a.xyz) <= cutoff:
            raise ValueError(f'modeled glycine N clashes with serial {a.serial}')
    serial = max(serials | {int(l[6:11]) for l in lines if l.startswith('TER') and l[6:11].strip()}) + 1
    coords = ''.join(f'{v:8.3f}' for v in point)
    if serial > 99999 or len(coords) != 24:
        raise ValueError('glycine insertion outside PDB limits')
    anchor = site['CA'].index
    lines.insert(anchor, f'ATOM  {serial:5}  N   {lines[anchor][17:27]}   {coords}  0.00  0.00           N  \n')
    return ''.join(lines).encode('ascii'), dict(rule='chain-start-gly-N-azimuth-v1', site=label,
        donor=donor, sequence=seq[0], fit_rms_A=rms, max_error_A=float(errors.max()),
        donor_N_serial=ref['N'].serial, serial=serial, ca_serial=site['CA'].serial, xyz=point)
