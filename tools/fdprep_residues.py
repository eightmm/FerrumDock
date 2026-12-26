"""Audit observed standard protein residues, without inferring a missing sequence."""
import hashlib
import math
from collections import Counter

from fdprep_carbonyl import SIDE, _Atom
from fdprep_names import normalize

BACKBONE = {'N', 'CA', 'C', 'O'}


def inventory(data):
    """Use fixed-column identities. A gap in numbering is not a missing sequence."""
    normalized, aliases, _ = normalize(data)
    groups, other, serials = {}, Counter(), set()
    last = None
    breaks = []
    for i, line in enumerate(normalized.decode('ascii').splitlines()):
        if line.startswith(('MODEL ', 'ENDMDL')):
            raise ValueError('multiple models require separate residue inventories')
        if line.startswith('TER'):
            last = None
        if not line.startswith('ATOM  '):
            continue
        atom = _Atom(i, line)
        if atom.alt != ' ' or atom.serial in serials or not 0 <= atom.occ <= 1:
            raise ValueError(f'ambiguous ATOM serial/occupancy at {atom.serial}')
        serials.add(atom.serial)
        key = atom.key
        if atom.resname not in SIDE:
            other[atom.resname] += 1
            last = None
            continue
        if key != last:
            if key in groups:
                raise ValueError(f'discontinuous residue records: {key}')
            if last and last[0] == key[0]:
                breaks.append((last, key))
            last = key
        group = groups.setdefault(key, {})
        if atom.name in group:
            raise ValueError(f'duplicate atom name at {key} {atom.name}')
        group[atom.name] = atom
    missing, zero, gaps, unexpected = [], [], [], []
    for key, atoms in groups.items():
        side = set(SIDE[key[3]].split())
        extra = sorted(n for n, atom in atoms.items() if n not in BACKBONE | side
                       and atom.element not in ('H', 'D') and (n, atom.element) != ('OXT', 'O'))
        if extra:
            unexpected.append(dict(residue=key, atoms=extra))
        present = set()
        for name in (BACKBONE | side) & atoms.keys():
            atom = atoms[name]
            if atom.element != name[0]:
                raise ValueError(f'wrong element at {key} {name}')
            present.add(name)
        absent = (BACKBONE | side) - present
        if absent:
            missing.append(dict(residue=key, backbone=sorted(absent & BACKBONE), sidechain=sorted(absent & side)))
        unobserved = sorted(n for n in present if atoms[n].occ == 0)
        if unobserved:
            zero.append(dict(residue=key, atoms=unobserved))
    for left, right in breaks:
        c, n = groups[left].get('C'), groups[right].get('N')
        distance = math.dist(c.xyz, n.xyz) if c and n else None
        jump = left[2] == right[2] == ' ' and right[1] != left[1]+1
        if jump or distance is None or not 1.20 <= distance <= 1.45:
            gaps.append(dict(left=left, right=right, numbering_jump=jump,
                             peptide_CN_A=None if distance is None else round(distance, 4)))
    if not groups:
        raise ValueError('no standard ATOM residues to inventory')
    return dict(schema='fdprep-residues-v1', source_sha256=hashlib.sha256(data).hexdigest(),
                residue_keys_sha256=hashlib.sha256(repr(list(groups)).encode('ascii')).hexdigest(),
                standard_residues=len(groups), other_atom_records=dict(other), aliases=aliases,
                incomplete=missing, unexpected_heavy=unexpected, zero_occupancy=zero, peptide_warnings=gaps,
                scope='Standard ATOM residues only. Excludes terminal OXT. No inference of whole missing residues, termini or connectivity.')


def reconcile(selected, working, *, validated_snn=()):
    before, after = inventory(selected), inventory(working)
    if before['residue_keys_sha256'] != after['residue_keys_sha256']:
        raise ValueError('standard residue identity or order changed during repair')
    extras = before['unexpected_heavy'] or after['unexpected_heavy']
    if extras:
        raise ValueError(f'unexpected standard residue heavy atom: {extras[0]}')
    # Only after fdprep_snn.validate confirms the actual exported composite
    # graph: GLY's apparent missing N is the preceding succinimide's N1.
    shared = {}
    for site in validated_snn:
        label = site['gly']
        key = (label[4], int(label[5:9]), label[9], 'GLY')
        if (key in shared or label[:3] != 'GLY' or site['imide_link']['from_atom'] != 'N1'
                or site['imide_link']['to_atom'] != 'CA'):
            raise ValueError('ambiguous shared glycine nitrogen')
        shared[key] = site['serials']['N1']
    resolved = []
    for item in after['incomplete']:
        key = item['residue']
        if key not in shared or item['backbone'] != ['N'] or item['sidechain']:
            raise ValueError(f'unresolved standard residue after repair: {item}')
        resolved.append(dict(residue=key, shared_N1_serial=shared.pop(key)))
    if shared:
        raise ValueError('unmatched shared glycine nitrogen')
    return dict(source=before, repaired=after, validated_shared_atoms=resolved)
