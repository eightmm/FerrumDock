"""Conservative fixed-column PDB filtering. Selection is by residue, never atom name."""
from collections import defaultdict
from itertools import product
import hashlib
import json
import math

import meeko_offline as pi

AMINO = set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
SOLVENT = set('HOH WAT GOL EDO DMS PEG PGE 1PE PG4'.split())
PROTECTED = set('HEM HEC HEA HEB HEO FAD FMN NAD NAP NAI NDP PLP PMP TPP B12 SAM SAH '
                'COA ATP ADP GTP GDP MSE ACE NME NAG BMA FUC SF4 FES'.split())
# Only consider ordinary organic atoms and halogens for exclusion. Retain
# other elements even if the downstream type registry must reject them.
NONMETAL = set('H C N O F P S CL BR I'.split())
IONS = {'Na': 1, 'K': 1, 'Cu': 2, 'Co': 2, 'Cd': 2}
LEGACY = ('preserve', 'standard', 'protein-metal')
PRESETS = LEGACY + ('protein-only', 'protein-ions', 'biological', 'crystal-dry', 'crystal', 'custom')
WATER = {'HOH', 'WAT'}
STRICT = {'protein-only', 'protein-ions'}
# Deliberately closed lists. A name alone never overrides element, linkage or contact checks.
MONO = {e: e for e in 'NA K MG CA ZN MN FE CU CO CD CL BR I'.split()}
MONO.update(FE2='FE', FE3='FE')
FREE = set('FAD FMN NAD NAP NAI NDP PLP PMP TPP SAM SAH COA ATP ADP GTP GDP ACT FMT TRS MES MPD CIT EPE IMD'.split())
POLY_IONS = {'SO4': 'S', 'PO4': 'P'}
PROTEIN = AMINO | set('HID HIE HIP HSD HSE HSP'.split())


def link_sites(line):
    # A right-trimmed LINK may end at column 56 (blank insertion code).
    record = line.rstrip('\r\n')
    if not record.startswith('LINK  ') or len(record.rstrip()) < 56:
        raise ValueError('malformed LINK record')
    return record[21:27], record[51:57].ljust(6)


def _cell(xyz):
    return tuple(math.floor(v / 3.5) for v in xyz)


def selection_policy(preset='standard', *, keep=(), remove=(), water=None, center=None, radius=None):
    rules = dict(version='fdprep-filter-v2', solvents=sorted(SOLVENT), protected=sorted(PROTECTED),
                 amino=sorted(AMINO), nonmetal=sorted(NONMETAL), contact_A=2.2, metal_contact_A=3.5,
                 scope='supplied coordinates only; no symmetry expansion')
    if preset not in LEGACY:
        rules.update(version='fdprep-filter-v3', preset=preset, keep=sorted(keep), remove=sorted(remove),
                     mono=MONO, poly_ions=POLY_IONS, free=sorted(FREE), protein=sorted(PROTEIN),
                     water=water or ('all' if preset in ('crystal', 'custom') else 'none'),
                     water_center_A=center, water_radius_A=radius)
    return dict(**rules, sha256=hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest())


def filter_pdb(data, preset, keep=(), *, drop_orphan_h=False, ligand_name=None,
               remove=(), water=None, center=None, radius=None, protected_contacts=None, obstacles=()):
    if preset not in PRESETS:
        raise ValueError('unknown receptor preset')
    if obstacles and (preset != 'custom' or keep or remove or drop_orphan_h or water is not None):
        raise ValueError('geometry partition requires already selected coordinates')
    if preset in ('preserve', 'crystal') and drop_orphan_h:
        raise ValueError(f'{preset} cannot remove orphan hydrogens')
    if remove and preset not in ('custom', 'biological'):
        raise ValueError('--remove requires custom or biological')
    if set(keep) & set(remove) or (keep and preset in STRICT | {'crystal-dry'}):
        raise ValueError('conflicting --keep; use custom for exceptions')
    if water is not None and (preset not in ('custom', 'biological') or water not in ('all', 'none', 'pocket')
                              or WATER.intersection((*keep, *remove))):
        raise ValueError('use --water only with custom or biological and no explicit water residue overrides')
    if water == 'pocket':
        if (center is None or len(center) != 3 or not all(map(math.isfinite, center))
                or radius is None or not math.isfinite(radius) or radius <= 0):
            raise ValueError('pocket requires finite --water-center X Y Z and positive --water-radius in angstroms')
    elif center is not None or radius is not None:
        raise ValueError('water geometry requires --water pocket')
    lines = data.decode('ascii').splitlines(keepends=True)
    groups, atoms, links, records = defaultdict(list), {}, [], {}
    for number, line in enumerate(lines, 1):
        if not line.rstrip('\r\n').isprintable():
            raise ValueError(f'control character on PDB line {number}')
        if line.startswith(('MODEL ', 'ENDMDL')):
            raise ValueError('select a single PDB model before preparation')
        if line.startswith('CONECT'):
            ids = [int(line[i:i+5]) for i in range(6, len(line.rstrip()), 5) if line[i:i+5].strip()]
            if len(ids) < 2:
                raise ValueError('malformed CONECT')
            links.append(ids)
        if not line.startswith(('ATOM  ', 'HETATM')):
            continue
        if len(line.rstrip('\r\n')) < 78 or line[11] != ' ':
            raise ValueError(f'invalid PDB columns on line {number}')
        serial, key = int(line[6:11]), line[21:27]
        int(line[22:26])
        name, elem = line[17:20].strip(), line[76:78].strip().upper()
        xyz = pi.xyz(line)
        if (not name or not elem.isalpha() or elem in ('D', 'T') or serial in atoms or serial <= 0
                or line[16] != ' ' or not all(map(math.isfinite, xyz))):
            raise ValueError(f'ambiguous atom, isotope, alternate location or duplicate serial: {serial}')
        atoms[serial] = (key, name, elem, xyz, line[:6])
        groups[key].append(serial)
        records[serial] = dict(line=number, atom=line[12:16].strip(), element=elem, serial=serial,
                               formal_charge=line[78:80].strip())
    if not any(a[4] == 'ATOM  ' and a[1] in AMINO for a in atoms.values()):
        raise ValueError('expected protein ATOM records')
    missing = (set(keep) | set(remove) | set(obstacles)) - {a[1] for a in atoms.values()}
    if missing:
        raise ValueError(f'unknown selection residue names: {sorted(missing)}')
    candidates = {}
    for key, ids in groups.items():
        name = atoms[ids[0]][1]
        if len({(atoms[i][1], atoms[i][4]) for i in ids}) != 1:
            raise ValueError(f'ambiguous residue identifier {key!r}')
        hetero = atoms[ids[0]][4] == 'HETATM'
        if name in obstacles:
            if (not hetero or name in PROTEIN | WATER or all(atoms[i][2] == 'H' for i in ids)):
                raise ValueError(f'geometry requires a separate heavy heterogen: {name} {key}')
            candidates[key] = dict(residue=key, name=name, serials=ids, reason='fixed geometry obstacle')
            continue
        if obstacles:
            # Partition only. The remaining receptor must still pass the full
            # user-selected policy (including orphan-H handling) and typing.
            continue
        if name in remove and (not hetero or name not in SOLVENT | FREE | MONO.keys() | POLY_IONS.keys()):
            raise ValueError(f'cannot explicitly remove unqualified component {name} {key}')
        if preset == 'preserve' or name in AMINO or (name in keep and (preset in LEGACY or name not in WATER)):
            continue
        if not hetero and (name in WATER or (preset in STRICT and name not in PROTEIN)) and preset not in LEGACY:
            if not (drop_orphan_h and name == ligand_name and all(atoms[i][2] == 'H' for i in ids)):
                raise ValueError(f'unresolved nonstandard ATOM site {name} {key}')
        if atoms[ids[0]][4] != 'HETATM' and not (
                drop_orphan_h and name == ligand_name and all(atoms[i][2] == 'H' for i in ids)):
            continue
        if all(atoms[i][2] == 'H' for i in ids):
            if not drop_orphan_h or name in PROTECTED or (preset not in LEGACY and name in WATER) or any(
                    records[i]['formal_charge'] or not records[i]['atom'].lstrip('0123456789').startswith('H')
                    for i in ids):
                raise ValueError(f'hydrogen-only heterogen {name} {key} requires review')
            if any(math.dist(atoms[i][3], pos) <= (2.5 if symbol not in NONMETAL else 1.5)
                   for i in ids for _, _, symbol, pos, _ in atoms.values() if symbol != 'H'):
                raise ValueError('possible bond or metal contact at hydrogen-only heterogen')
            if any(set(ids).intersection(bond) for bond in links):
                raise ValueError('CONECT involving hydrogen-only heterogen')
            candidates[key] = dict(residue=key, name=name, serials=ids, reason='orphan hydrogen-only heterogen')
            continue
        if preset == 'standard' and name not in SOLVENT:
            continue
        if preset not in LEGACY:
            elements = [atoms[i][2] for i in ids]
            exclude = name in remove
            if name in WATER:
                if (elements.count('O') != 1 or elements.count('H') > 2 or set(elements) - {'H', 'O'}
                        or any(records[i]['formal_charge'] for i in ids)):
                    raise ValueError(f'invalid water composition at {key}')
                mode = water or ('all' if preset in ('crystal', 'custom') or name in keep else 'none')
                oxygen = atoms[ids[elements.index('O')]][3]
                exclude |= mode == 'none' or (mode == 'pocket' and math.dist(oxygen, center) > radius)
            elif preset in STRICT or exclude:
                if name in MONO:
                    if elements != [MONO[name]]:
                        raise ValueError(f'ambiguous ion {name} {key}')
                    exclude |= preset == 'protein-only'
                elif name in POLY_IONS:
                    if sorted(e for e in elements if e != 'H') != sorted(['O'] * 4 + [POLY_IONS[name]]):
                        raise ValueError(f'incomplete polyatomic ion {name} {key}')
                    exclude |= preset == 'protein-only'
                elif name in FREE | SOLVENT and set(elements) <= NONMETAL:
                    exclude = True
                else:
                    raise ValueError(f'unqualified heterogen {name} {key}; use biological or crystal')
            elif preset == 'biological' and name in SOLVENT:
                exclude = True
            if not exclude:
                continue
        if name in SOLVENT:
            expected = {'H', 'O'} if name in ('HOH', 'WAT') else {'H', 'O', 'C'}
            if name == 'DMS':
                expected.add('S')
            if any(atoms[i][2] not in expected or records[i]['formal_charge'] for i in ids):
                raise ValueError(f'unexpected additive composition or charge at {key}')
        if preset not in LEGACY:
            reason = 'explicit removal' if name in remove else ('water selection' if name in WATER else preset)
            candidates[key] = dict(residue=key, name=name, serials=ids, reason=reason)
            continue
        if any(atoms[i][2] not in NONMETAL for i in ids):
            if len(ids) != 1 or atoms[ids[0]][2] != name:
                raise ValueError(f'cannot strip metal-containing or modified residue {name} {key}; use preserve')
            continue
        if preset == 'protein-metal' and name not in SOLVENT:
            import gemmi
            residue = gemmi.find_tabulated_residue(name)
            if (not residue.found() or residue.is_amino_acid() or residue.is_nucleic_acid()
                    or residue.kind in (gemmi.ResidueKind.PYR, gemmi.ResidueKind.KET)):
                raise ValueError(f'unresolved or polymeric heterogen {name} {key}; use standard or keep')
        if name in PROTECTED:
            raise ValueError(f'protected cofactor or modification {name} {key}; keep explicitly or use standard')
        candidates[key] = dict(residue=key, name=name, serials=ids,
                               reason='solvent/additive' if name in SOLVENT else 'protein-metal selection')
    if not candidates:
        return data, []
    for line in lines:
        if line.startswith('LINK') and any(site in candidates for site in link_sites(line)):
            raise ValueError('LINK involving excluded residue needs manual review')
        if line.startswith('SSBOND') and any(line[j:j+1] + line[j+2:j+7] in candidates for j in (15, 29)):
            raise ValueError('SSBOND involving excluded residue')
        if line.startswith('MODRES') and line[12:15].strip() in {x['name'] for x in candidates.values()}:
            raise ValueError('modified residue cannot be stripped')
    for ids in links:
        if any(i not in atoms for i in ids):
            raise ValueError('unresolved CONECT atom')
        keys = {atoms[i][0] for i in ids}
        if len(keys) > 1 and keys.intersection(candidates):
            raise ValueError('CONECT crosses excluded residue boundary')
    # PDBs frequently omit connectivity. Keep likely links/metal ligands
    # in standard mode; never claim an exact protein-metal selection then.
    cells = defaultdict(list)
    for key, _, elem, pos, _ in atoms.values():
        if elem != 'H':
            cells[_cell(pos)].append((key, elem, pos))
    protected = {}
    for key in candidates:
        for i in groups[key]:
            _, _, elem, pos, _ = atoms[i]
            if elem == 'H':
                continue
            for delta in product((-1, 0, 1), repeat=3):
                cell = tuple(a+b for a, b in zip(_cell(pos), delta))
                for other, symbol, point in cells.get(cell, ()):
                    if key == other:
                        continue
                    cutoff = 3.5 if symbol not in NONMETAL or elem not in NONMETAL else 2.2
                    distance = math.dist(pos, point)
                    if distance <= cutoff and (key not in protected or distance < protected[key]['distance_A']):
                        protected[key] = dict(residue=key, name=candidates[key]['name'], serial=i,
                                              other_residue=other, other_element=symbol,
                                              distance_A=distance, cutoff_A=cutoff)
    if protected and (preset in STRICT | {'protein-metal', 'crystal-dry', 'custom'} or any(
            candidates[k]['name'] in remove or (water is not None and candidates[k]['name'] in WATER)
            for k in protected)):
        raise ValueError(f'possible covalent or metal contact at {sorted(protected)}; use standard or preserve')
    if protected_contacts is not None:
        protected_contacts.extend(protected.values())
    for key in protected:
        candidates.pop(key)
    for rec in candidates.values():
        rec['atoms'] = [records[i] for i in rec['serials']]
    removed = {i for key in candidates for i in groups[key]}
    result = []
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM', 'ANISOU', 'SIGATM', 'SIGUIJ', 'CONECT')) and int(line[6:11]) in removed:
            continue
        if line.startswith('TER   ') and line[21:27] in candidates:
            continue
        result.append(line)
    return ''.join(result).encode('ascii'), list(candidates.values())
