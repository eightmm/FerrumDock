"""Optional PDBFixer/OpenMM worker: insert only missing standard side-chain heavy atoms.

Run under the pinned external PDBFixer environment. Never rewrite the source
using the modeller's PDB writer: aliases, serials and cofactors must survive.
"""
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import sys

STANDARD = set('ALA ARG ASN ASP GLN GLU HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
BACKBONE = {'N', 'CA', 'C', 'O'}


def key(r):
    return (r.chain.id.strip(), int(r.id), r.insertionCode.strip(), r.name)


def source_key(line):
    return (line[21].strip(), int(line[22:26]), line[26].strip(), line[17:20].strip())


def xyz(line):
    return tuple(float(line[k:k+8]) for k in (30, 38, 46))


def model(source, *, allow_complete=False, free_thiol=False):
    from openmm import Platform, unit
    from pdbfixer import PDBFixer
    versions = {k: version(k) for k in ('pdbfixer', 'openmm')}
    if versions != {'pdbfixer': '1.12.0', 'openmm': '8.6.0'}:
        raise ValueError(versions)
    lines = source.decode('ascii').splitlines(keepends=True)
    records = {}
    serials = set()
    for i, line in enumerate(lines):
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        serial = int(line[6:11])
        if serial in serials or line[16] != ' ' or not all(map(math.isfinite, xyz(line))):
            raise ValueError('duplicate serial, alternate location or nonfinite input')
        serials.add(serial)
        records.setdefault(source_key(line), []).append(i)
    fixer = PDBFixer(pdbfile=io.StringIO(source.decode('ascii')), platform=Platform.getPlatformByName('CPU'))
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.missingTerminals = {}
    wanted = set()
    allowed = STANDARD | ({'CYS'} if free_thiol else set())
    for r, atoms in list(fixer.missingAtoms.items()):
        k = key(r)
        if r.name not in allowed or k not in records:
            del fixer.missingAtoms[r]
            continue
        indices = records[k]
        names = [lines[i][12:16].strip() for i in indices]
        missing = {a.name for a in atoms}
        if r.name == 'CYS':
            if (missing != {'SG'} or 'CB' not in names or 'HG' in names
                    or any(l.startswith(('SSBOND', 'LINK  ', 'MODRES')) for l in lines)):
                raise ValueError(f'unresolved cysteine chemistry {k}')
            cb = xyz(lines[indices[names.index('CB')]])
            for site, group in records.items():
                if site == k:
                    continue
                for j in group:
                    elem = lines[j][76:78].strip().upper()
                    if (elem not in ('C', 'O', 'N', 'H', 'P', 'F', 'CL', 'BR', 'I')
                            or (site[-1] == 'CYS' and lines[j][12:16].strip() == 'CB')):
                        if math.dist(cb, xyz(lines[j])) <= 6.0:
                            raise ValueError(f'possible disulfide or metal site {k}')
        if (not BACKBONE.issubset(names) or missing & (BACKBONE | {'OXT'})
                or any(not lines[i].startswith('ATOM  ') for i in indices)
                or len(set(names)) != len(names) or len(missing) != len(atoms)
                or missing.intersection(names) or indices != list(range(indices[0], indices[-1]+1))):
            raise ValueError(f'unsupported incomplete residue {k}')
        wanted.update((k, a.name) for a in atoms)
    if not wanted:
        if allow_complete:
            return source, dict(tools=versions, added=[], source_sha256=hashlib.sha256(source).hexdigest())
        raise ValueError('no eligible missing side-chain atoms')
    fixer.addMissingAtoms(seed=42)
    pos = fixer.positions.value_in_unit(unit.angstrom)
    inserts, additions = {}, []
    serial = max(serials)
    for atom in fixer.topology.atoms():
        if atom.residue.name not in allowed:
            continue
        k = key(atom.residue)
        if (k, atom.name) not in wanted:
            continue
        wanted.remove((k, atom.name))
        serial += 1
        point = tuple(pos[atom.index])
        symbol = atom.element.symbol
        if (symbol not in {'C', 'N', 'O', 'S'} or len(atom.name)>3 or serial>99999
                or not all(math.isfinite(v) and len(f'{v:8.3f}') == 8 for v in point)):
            raise ValueError('invalid modelled atom')
        end = records[k][-1]
        line = (f'ATOM  {serial:5}  {atom.name:<3} {lines[end][17:27]}   '
                + ''.join(f'{v:8.3f}' for v in point) + f'  0.00  0.00          {symbol:>2}  \n')
        if source_key(line) != k or not lines[end].endswith('\n'):
            raise ValueError('invalid insertion location')
        inserts.setdefault(end, []).append(line)
        additions.append(dict(residue=k, atom=atom.name, serial=serial, xyz=xyz(line)))
    if wanted:
        raise ValueError('missing modelled atoms')
    for i in sorted(inserts, reverse=True):
        lines[i+1:i+1] = inserts[i]
    result = ''.join(lines).encode('ascii')
    return result, dict(tools=versions, seed=42, platform='CPU', added=additions,
                        source_sha256=hashlib.sha256(source).hexdigest(),
                        modeled_sha256=hashlib.sha256(result).hexdigest())


if __name__ == '__main__':
    src, dest = map(Path, sys.argv[1:3])
    if sys.argv[3:] not in ([], ['--free-thiol']):
        raise ValueError('unexpected repair worker arguments')
    import socket

    def offline(*args, **kwargs):
        raise RuntimeError('network access disabled for receptor repair')

    socket.socket.connect = offline
    result, receipt = model(src.read_bytes(), allow_complete=True, free_thiol='--free-thiol' in sys.argv)
    receipt['free_thiol'] = '--free-thiol' in sys.argv
    if receipt['added']:
        from fdprep_geometry import refine
        result = refine(src.read_bytes(), result, receipt)
        receipt['modeled_sha256'] = hashlib.sha256(result).hexdigest()
    with dest.open('xb') as out:
        out.write(result)
    print(json.dumps(receipt, allow_nan=False))
