"""PDB display aliases are not substitutions of residue chemistry."""
from collections import defaultdict
import math

import meeko_offline as pi
from fdprep_policy import AMINO

HIS_STATE = {'HID': 'HID', 'HIE': 'HIE', 'HIP': 'HIP',
             'HSD': 'HID', 'HSE': 'HIE', 'HSP': 'HIP'}
TERMINAL = {'OT1': 'O', 'OT2': 'OXT', 'OCT1': 'O', 'OCT2': 'OXT', 'OC1': 'O', 'OC2': 'OXT'}


def normalize(data):
    lines = data.decode('ascii').splitlines(keepends=True)
    groups, changes, variants = defaultdict(list), [], {}
    for i, line in enumerate(lines):
        if line.startswith('ATOM  '):
            groups[line[17:27]].append(i)
    for label, indices in groups.items():
        name = label[:3].strip()
        if name not in AMINO and name not in HIS_STATE:
            continue
        key = f'{label[4].strip()}:{int(label[5:9])}{label[9].strip()}'
        seen, renamed = {}, set()
        for i in indices:
            line = lines[i]
            old, element = line[12:16].strip(), line[76:78].strip().upper()
            new = TERMINAL.get(old, old)
            if name == 'ILE' and old == 'CD':
                new = 'CD1'
            if old == 'HN' and name not in ('HIS', *HIS_STATE):
                new = 'H'
            if new in seen:
                raise ValueError(f'atom alias collision at {key} {new}')
            seen[new] = pi.xyz(line)
            if new != old or name in HIS_STATE:
                if (new != old and element != new[0]) or any(
                        row.startswith(('LINK  ', 'ANISOU', 'SIGATM', 'SIGUIJ')) for row in lines):
                    raise ValueError(f'cannot safely alias {key} {old}')
                if old != new:
                    renamed.add(new)
                residue = 'HIS' if name in HIS_STATE else name
                atom_field = f' {new:<3}' if old != new else line[12:16]
                lines[i] = line[:12] + atom_field + line[16] + residue + line[20:]
                changes.append(dict(serial=int(line[6:11]), residue=key, before=[name, old], after=[residue, new]))
        for atom in renamed:
            parent = {'O': 'C', 'OXT': 'C', 'H': 'N', 'CD1': 'CG1'}[atom]
            if parent not in seen or not 0.75 <= math.dist(seen[atom], seen[parent]) <= 1.75:
                raise ValueError(f'alias lacks expected parent at {key} {atom}')
        if name in HIS_STATE:
            variant = HIS_STATE[name]
            if ('HD1' in seen and variant == 'HIE') or ('HE2' in seen and variant == 'HID'):
                raise ValueError(f'conflicting histidine hydrogens at {key}')
            if key in variants:
                raise ValueError(f'ambiguous histidine {key}')
            variants[key] = variant
    return ''.join(lines).encode('ascii'), changes, variants
