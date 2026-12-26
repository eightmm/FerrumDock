"""Repair exactly one missing backbone carbonyl oxygen in fixed-column PDB text.

The oxygen is derived from observed CA, C and the next residue's peptide N and is
inserted directly after the C record. Original lines are preserved byte-for-byte
and in order. Anything suspect raises ValueError (fail closed). No dependencies.
"""
from __future__ import annotations

import math

SIDE = {
    'ALA': 'CB', 'ARG': 'CB CG CD NE CZ NH1 NH2', 'ASN': 'CB CG OD1 ND2',
    'ASP': 'CB CG OD1 OD2', 'CYS': 'CB SG', 'GLN': 'CB CG CD OE1 NE2',
    'GLU': 'CB CG CD OE1 OE2', 'GLY': '', 'HIS': 'CB CG ND1 CD2 CE1 NE2',
    'ILE': 'CB CG1 CG2 CD1', 'LEU': 'CB CG CD1 CD2', 'LYS': 'CB CG CD CE NZ',
    'MET': 'CB CG SD CE', 'PHE': 'CB CG CD1 CD2 CE1 CE2 CZ', 'PRO': 'CB CG CD',
    'SER': 'CB OG', 'THR': 'CB OG1 CG2',
    'TRP': 'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2',
    'TYR': 'CB CG CD1 CD2 CE1 CE2 CZ OH', 'VAL': 'CB CG1 CG2',
}
TERMINAL_O = {'OXT', 'OT1', 'OT2', 'OCT1', 'OCT2', 'OC1', 'OC2'}
CO_LENGTH = 1.231
COLLISION = 2.0


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    if n < 1e-9:
        raise ValueError('degenerate geometry')
    return tuple(x / n for x in a)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _angle(a, b, c):
    u, v = _unit(_sub(a, b)), _unit(_sub(c, b))
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(u, v)))))


def _dihedral(a, b, c, d):
    b0, b1, b2 = _sub(a, b), _sub(c, b), _sub(d, c)
    b1u = _unit(b1)
    v = tuple(x - _dot(b0, b1u) * y for x, y in zip(b0, b1u))
    w = tuple(x - _dot(b2, b1u) * y for x, y in zip(b2, b1u))
    return math.degrees(math.atan2(_dot(_cross(b1u, v), w), _dot(v, w)))


class _Atom:
    def __init__(self, i, line):
        self.index = i
        try:
            self.serial = int(line[6:11])
            self.name = line[12:16].strip()
            self.alt = line[16]
            self.resname = line[17:20].strip()
            self.chain = line[21]
            self.resseq = int(line[22:26])
            self.icode = line[26]
            self.xyz = tuple(float(line[k:k + 8]) for k in (30, 38, 46))
            self.occ = float(line[54:60])
        except (ValueError, IndexError) as exc:
            raise ValueError(f'unparseable atom record at line {i + 1}') from exc
        if not all(map(math.isfinite, self.xyz)) or not math.isfinite(self.occ):
            raise ValueError(f'nonfinite value at line {i + 1}')
        element = line[76:78].strip().upper()
        if not element.isalpha():
            raise ValueError(f'missing explicit element at line {i + 1}')
        self.element = element
        self.record = line[:6]

    @property
    def key(self):
        return (self.chain, self.resseq, self.icode, self.resname)

    @property
    def observed_heavy(self):
        """Explicit observed heavy ATOM: not HETATM, hydrogen, altloc or zero occupancy."""
        return (self.record == 'ATOM  ' and self.occ > 0 and self.alt == ' '
                and self.element not in ('H', 'D'))


def _heavy(block):
    return [a for a in block if a.element not in ('H', 'D')]


def repair_missing_oxygen(data: bytes, *, repair_sidechains=False):
    """Return (new_bytes, additions); additions is [] when nothing is missing."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError('data must be bytes')
    try:
        text = bytes(data).decode('ascii')
    except UnicodeDecodeError as exc:
        raise ValueError('non-ASCII input') from exc
    lines = text.splitlines(keepends=True)
    if any('\r' in l.rstrip('\r\n') for l in lines):
        raise ValueError('stray carriage return')
    if sum(l.startswith('MODEL ') for l in lines) > 1:
        raise ValueError('multi-model input')

    atoms, serials, blocks = [], [], []
    last_kind = None
    for i, line in enumerate(lines):
        if line.startswith(('ATOM  ', 'HETATM')):
            a = _Atom(i, line)
            atoms.append(a)
            serials.append(a.serial)
            if (blocks and last_kind == 'atom' and blocks[-1][0].key == a.key
                    and blocks[-1][0].record == a.record):
                blocks[-1].append(a)
            else:
                blocks.append([a])
            last_kind = 'atom'
        else:
            if line.startswith('TER'):
                try:
                    serials.append(int(line[6:11]))
                except ValueError:
                    pass
            last_kind = 'other'
    if len({a.serial for a in atoms}) != len(atoms):
        raise ValueError('duplicate atom serials')

    candidates = [
        bi for bi, block in enumerate(blocks)
        if block[0].record == 'ATOM  ' and block[0].resname in SIDE
        and 'O' not in {a.name for a in block}
    ]
    if not candidates:
        return bytes(data), []
    if len(candidates) > 1:
        raise ValueError('more than one residue is missing its carbonyl oxygen')
    if any(l.startswith(('ANISOU', 'SIGATM', 'SIGUIJ')) for l in lines):
        raise ValueError('ANISOU/SIG records make insertion ambiguous')

    bi = candidates[0]
    block = blocks[bi]
    key = block[0].key
    if sum(b[0].key == key for b in blocks) != 1:
        raise ValueError('residue is split across the file')
    names = [a.name for a in block]
    if len(set(names)) != len(names):
        raise ValueError('duplicate atom names in residue')
    if TERMINAL_O.intersection(names):
        raise ValueError('terminal oxygen present; not a mid-chain repair')
    if any(a.alt != ' ' for a in block):
        raise ValueError('alternate locations in residue')
    if any(a.element in ('H', 'D') and a.name in ('N', 'CA', 'C') for a in block):
        raise ValueError('hydrogen carries a backbone name')
    heavy = {a.name: a for a in _heavy(block)}
    need = {'N', 'CA', 'C', *SIDE[key[3]].split()}
    if repair_sidechains and key[3] not in ('CYS', 'GLY'):
        need = {'N', 'CA', 'C'}
    if not need.issubset(heavy):
        raise ValueError('residue is missing other heavy atoms')
    for n in ('N', 'CA', 'C'):
        if not heavy[n].observed_heavy or heavy[n].element != n[0]:
            raise ValueError(f'{n} is not a trustworthy observed atom')
    n_a, ca, c = heavy['N'], heavy['CA'], heavy['C']

    if bi + 1 >= len(blocks):
        raise ValueError('no following residue (terminal)')
    if block[-1].index - block[0].index + 1 != len(block):
        raise ValueError('residue records are not contiguous')
    nxt = blocks[bi + 1]
    if nxt[0].index != block[-1].index + 1:
        raise ValueError('chain break (TER or other records) after residue')
    nk = nxt[0].key
    if (nk[0] != key[0] or nk[1] != key[1] + 1 or nk[2] != ' ' or key[2] != ' '
            or nk[3] not in SIDE or nxt[0].record != 'ATOM  '):
        raise ValueError('next residue is not a consecutive standard residue')
    if any(a.alt != ' ' for a in nxt):
        raise ValueError('next residue has alternate locations')
    nh_list = _heavy(nxt)
    nh = {a.name: a for a in nh_list}
    if len(nh) != len(nh_list):
        raise ValueError('next residue has duplicate atom names')
    for n in ('N', 'CA'):
        if n not in nh or not nh[n].observed_heavy or nh[n].element != n[0]:
            raise ValueError(f'next residue {n} is not trustworthy')
    n2, ca2 = nh['N'], nh['CA']

    def dist(a, b):
        return _norm(_sub(a.xyz, b.xyz))

    if not (1.35 <= dist(n_a, ca) <= 1.60 and 1.40 <= dist(ca, c) <= 1.65
            and 1.20 <= dist(c, n2) <= 1.48 and 1.35 <= dist(n2, ca2) <= 1.60):
        raise ValueError('backbone bond lengths implausible')
    if not (95 <= _angle(n_a.xyz, ca.xyz, c.xyz) <= 125
            and 108 <= _angle(ca.xyz, c.xyz, n2.xyz) <= 128
            and 105 <= _angle(c.xyz, n2.xyz, ca2.xyz) <= 135):
        raise ValueError('backbone angles implausible')
    if abs(_dihedral(ca.xyz, c.xyz, n2.xyz, ca2.xyz)) < 150:
        raise ValueError('peptide is not planar trans')

    u1 = _unit(_sub(ca.xyz, c.xyz))
    u2 = _unit(_sub(n2.xyz, c.xyz))
    away = _unit(tuple(-(x + y) for x, y in zip(u1, u2)))
    o = tuple(round(p + CO_LENGTH * q, 3) for p, q in zip(c.xyz, away))
    if not all(math.isfinite(v) and len(f'{v:8.3f}') == 8 for v in o):
        raise ValueError('oxygen coordinate out of range')
    if not (115 <= _angle(ca.xyz, c.xyz, o) <= 130
            and 115 <= _angle(n2.xyz, c.xyz, o) <= 130):
        raise ValueError('constructed oxygen geometry implausible')
    skip = {ca.serial, c.serial, n2.serial}
    for a in atoms:
        limit = COLLISION if a.element in ('H', 'D') or a.key in (key, nk) else 2.5
        if a.serial not in skip and _norm(_sub(a.xyz, o)) < limit:
            raise ValueError(f'collision with atom serial {a.serial}')

    serial = max(serials) + 1
    if serial > 99999:
        raise ValueError('no free serial in fixed-column range')
    src = lines[c.index]
    eol = '\r\n' if src.endswith('\r\n') else '\n'
    body = src.rstrip('\r\n').ljust(80)
    new = (body[:6] + f'{serial:5d}' + ' ' + ' O  ' + ' ' + body[17:30]
           + ''.join(f'{v:8.3f}' for v in o) + '  0.00  0.00' + body[66:76] + ' O' + '  ')
    new = new.rstrip() + eol
    out = lines[:c.index + 1] + [new] + lines[c.index + 1:]
    addition = {
        'serial': serial, 'name': 'O', 'element': 'O', 'chain': key[0].strip(),
        'resseq': key[1], 'icode': key[2].strip(), 'resname': key[3],
        'xyz': list(o), 'inserted_after_serial': c.serial,
        'derived_from': {'CA': ca.serial, 'C': c.serial, 'N_next': n2.serial},
        'rule': 'planar_peptide_carbonyl',
    }
    return ''.join(out).encode('ascii'), [addition]
