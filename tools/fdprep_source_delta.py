"""Compare the input PDB (not a selected/modelled intermediate) with the export.

This is an audit, not a bond-perception rule. A missing CONECT edge may be a
coordination contact rather than a covalent link. Never infer a replacement.
"""
from collections import Counter, defaultdict
import math

import meeko_offline as pi


def _heavy(lines, pdbqt):
    atoms = {}
    for line in lines:
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        if pdbqt:
            ad = line[77:].strip()
            element = {'A': 'C', 'NA': 'N', 'OA': 'O', 'SA': 'S', 'HD': 'H'}.get(ad, ad)
        else:
            element = line[76:78].strip().title()
        if element == 'H':
            continue
        serial = int(line[6:11])
        xyz = pi.xyz(line)
        if not element or serial in atoms or not all(map(math.isfinite, xyz)):
            raise ValueError(f'invalid heavy atom for original PDB audit: {serial}')
        atoms[serial] = (element, line[12:16].strip(), line[17:27], xyz)
    return atoms


def compare(data, text, bonds):
    lines = data.decode('ascii').splitlines()
    src = _heavy(lines, False)
    dst = _heavy(text.splitlines(), True)
    # Resolve unique site/name matches before coordinate matches so a swapped
    # pair at the same site cannot be reported as two unchanged named atoms.
    mapped = {}
    renamed = []
    for use_xyz in (False, True):
        def index(atoms, used):
            result = defaultdict(list)
            for serial, atom in atoms.items():
                if serial not in used:
                    key = (atom[0], atom[3]) if use_xyz else atom[:3]
                    result[key].append(serial)
            return result
        left = index(src, mapped)
        right = index(dst, set(mapped.values()))
        for key, ids in left.items():
            if len(ids) == len(right.get(key, ())) == 1:
                i, j = ids[0], right[key][0]
                mapped[i] = j
                if src[i][:3] != dst[j][:3]:
                    renamed.append([i, j])
    moved = [dict(source=i, exported=j, name=src[i][1], site=src[i][2],
                  shift_A=round(math.dist(src[i][3], dst[j][3]), 6))
             for i, j in sorted(mapped.items()) if src[i][3] != dst[j][3]]
    pairs = set()
    for line in lines:
        if line[:6] != 'CONECT':
            continue
        i = int(line[6:11])
        for col in range(11, 31, 5):
            field = line[col:col + 5].strip()
            if field and i in src and int(field) in src:
                pairs.add(tuple(sorted((i, int(field)))))
    excluded, absent = [], []
    for i, j in sorted(pairs):
        if i not in mapped or j not in mapped:
            excluded.append([i, j])
        elif tuple(sorted((mapped[i], mapped[j]))) not in bonds:
            absent.append([i, j])
    # Equivalent atom labels can be exchanged by a template. Report both
    # inventories: a named displacement alone is not proof of a refit.
    def positions(atoms):
        return Counter((a[0], a[3]) for a in atoms.values())
    common = sum((positions(src) & positions(dst)).values())
    return dict(schema='raw-pdb-heavy-delta-v1', source_sha256=pi.sha256(data),
                source_heavy=len(src), exported_heavy=len(dst),
                common_element_xyz=common, named_xyz_changes=moved,
                coordinate_aliases=renamed, unmatched_source=sorted(src.keys() - mapped.keys()),
                unmatched_export=sorted(dst.keys() - set(mapped.values())),
                source_conect_pairs=len(pairs), conect_unmapped=excluded,
                conect_absent_from_bonds=absent)
