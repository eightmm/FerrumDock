"""Template restraints on added side-chain atoms only (external repair worker)."""
from collections import defaultdict
from itertools import combinations
import io

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from openmm import unit
from pdbfixer import PDBFixer

from fdprep_model import source_key, xyz

PLANES = {'ARG': 'NE CZ NH1 NH2', 'ASN': 'CB CG OD1 ND2', 'ASP': 'CB CG OD1 OD2',
          'GLN': 'CG CD OE1 NE2', 'GLU': 'CG CD OE1 OE2', 'PHE': 'CG CD1 CD2 CE1 CE2 CZ',
          'TYR': 'CG CD1 CD2 CE1 CE2 CZ OH', 'TRP': 'CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2',
          'HIS': 'CG ND1 CD2 CE1 NE2'}


def _fit(template, atoms, positions, added, environment, hydrogens):
    names = [a.name for a in template.topology.atoms()]
    if set(atoms) - {'OXT'} != set(names):
        raise ValueError('unexpected heavy atom set for side-chain fit')
    target = np.array(template.positions.value_in_unit(unit.angstrom))
    x = positions[[atoms[n] for n in names]].copy()
    moving = [names.index(n) for n in sorted(added)]
    start = x[moving].copy()
    edges = {tuple(sorted((a.index, b.index))) for a, b in template.topology.bonds()}
    pairs = [(i, j) for i, j in combinations(range(len(names)), 2) if i in moving or j in moving]
    weights = []
    for i, j in pairs:
        if (i, j) in edges:
            weights.append(0.025)
        elif any(tuple(sorted((i, k))) in edges and tuple(sorted((j, k))) in edges for k in range(len(names))):
            weights.append(0.065)
        else:
            weights.append(0.0)
    weights = np.array(weights)
    a, b = np.array(pairs).T
    expected = np.linalg.norm(target[a] - target[b], axis=1)
    residue = next(template.topology.residues()).name
    centers = [['CA', 'N', 'C', 'CB']]
    if residue in ('ILE', 'THR'):
        centers.append(['CB', 'CA', 'CG1' if residue == 'ILE' else 'OG1', 'CG2'])
    centers = [list(map(names.index, center)) for center in centers]
    plane = list(map(names.index, PLANES.get(residue, '').split()))

    def volumes(z):
        return np.array([np.linalg.det(z[neighbors] - z[c]) for c, *neighbors in centers])

    def offsets():
        if not plane:
            return np.zeros(1)
        z = x[plane] - x[plane].mean(axis=0)
        return z @ np.linalg.svd(z, full_matrices=False)[2][-1]

    def residual(u, contact, scale, reference):
        x[moving] = u.reshape(-1, 3)
        d = np.linalg.norm(x[a] - x[b], axis=1)
        mask = weights > 0
        return np.concatenate([(d[mask] - expected[mask]) / weights[mask],
                               np.minimum(0, d[~mask] - 2.65) / 0.10,
                               ((x[moving] - reference) / 0.65).ravel(),
                               (volumes(x) - volumes(target)) / 0.22,
                               offsets() / 0.035,
                               np.minimum(0, cdist(x[moving], hydrogens) - 1.85).ravel() / 0.04,
                               np.minimum(0, cdist(x[moving], environment) - contact).ravel() / scale])

    def starts():
        for contact, scale in ((2.80, 0.025), (2.75, 0.08), (2.70, 0.05)):
            yield start, contact, scale, 0, False
        if 'CB' not in added and residue != 'PRO':
            # Explore alternate basins only after a failed placement. Rotate
            # the candidate, not observed atoms, about the CA-CB direction.
            from scipy.spatial.transform import Rotation
            origin = x[names.index('CB')]
            axis = origin - x[names.index('CA')]
            axis = axis / np.linalg.norm(axis)
            for angle in (120, -120, 60, -60, 180):
                rotation = Rotation.from_rotvec(axis * np.deg2rad(angle))
                yield origin + rotation.apply(start - origin), 2.8, 0.025, angle, False

        # If a saturated carbon has three observed neighbors (including H),
        # use its remaining valence direction as a last alternative seed.
        # Never move observed atoms or use H positions as hard constraints.
        for base, anchor in enumerate(names):
            if not anchor.startswith('C') or base in moving:
                continue
            adjacent = [j if i == base else i for i, j in edges if base in (i, j)]
            missing = [j for j in adjacent if j in moving]
            if len(missing) != 1:
                continue
            vectors = hydrogens - x[base]
            distances = np.linalg.norm(vectors, axis=1)
            nearby = vectors[(distances >= 0.70) & (distances <= 1.20)]
            fixed = [j for j in adjacent if j not in moving]
            if not len(nearby) or len(fixed) + len(nearby) != 3:
                continue
            directions = np.vstack((nearby, x[fixed]-x[base]))
            lengths = np.linalg.norm(directions, axis=1)
            if lengths.min() < 0.70:
                continue
            axis = -(directions / lengths[:, None]).sum(axis=0)
            if not 0.5 <= np.linalg.norm(axis) <= 1.5:
                continue
            axis /= np.linalg.norm(axis)
            child, = missing
            origin = x[base] + axis * np.linalg.norm(target[child]-target[base])
            delta = start - start[moving.index(child)]
            from scipy.spatial.transform import Rotation
            for angle in ((0, 120, -120, 180) if len(moving) > 1 else (0,)):
                shifted = origin + Rotation.from_rotvec(axis * np.deg2rad(angle)).apply(delta)
                yield shifted, 2.80, 0.025, angle, True

    failures = []
    for initial, contact, scale, angle, guided in starts():
        reference = initial if guided else start
        fit = least_squares(residual, initial.ravel(), args=(contact, scale, reference), max_nfev=400)
        x[moving] = np.round(fit.x.reshape(-1, 3), 3)
        deviation = abs(np.linalg.norm(x[a] - x[b], axis=1) - expected)[weights == 0.025].max()
        if not fit.success or not np.isfinite(x).all():
            failures.append('solver did not converge')
        elif (cdist(x[moving], environment) <= 2.5).any() or (cdist(x[moving], hydrogens) < 1.6).any():
            # Distinguish an observed hydrogen conflict from an external
            # heavy-atom clash; report the rounded coordinates actually tested.
            contacts = []
            for label, points, cutoff in (('external', environment, 2.5), ('same-residue H', hydrogens, 1.6)):
                if not len(points):
                    continue
                distances = cdist(x[moving], points)
                i, j = np.unravel_index(distances.argmin(), distances.shape)
                if distances[i, j] <= cutoff:
                    coords = ','.join(f'{v:.3f}' for v in points[j])
                    contacts.append(f'{names[moving[i]]} to {label} ({coords}) {distances[i,j]:.4f} A')
            failures.append('short contact: ' + ', '.join(contacts))
        elif deviation > 0.10 or abs(offsets()).max() > 0.20:
            failures.append(f'bond delta={deviation:.4f}, plane={abs(offsets()).max():.4f}')
        elif (volumes(x) * volumes(target) <= 0).any() or (abs(volumes(x)) < 0.5).any():
            failures.append('inverted or degenerate stereocenter')
        else:
            break
    else:
        raise ValueError('; '.join(failures))
    for i in moving:
        positions[atoms[names[i]]] = x[i]
    return float(deviation), contact, scale, angle, guided


def refine(source, candidate, receipt):
    templates = PDBFixer(pdbfile=io.StringIO(source.decode('ascii'))).templates
    lines = candidate.decode('ascii').splitlines(True)
    idx = [i for i, line in enumerate(lines) if line.startswith(('ATOM  ', 'HETATM'))
           and line[76:78].strip() not in ('H', 'D')]
    keys = [source_key(lines[i]) for i in idx]
    pos = np.array([xyz(lines[i]) for i in idx])
    tree = cKDTree(pos.copy())
    groups, additions = defaultdict(dict), defaultdict(set)
    new = {a['serial']: a for a in receipt['added']}
    for j, i in enumerate(idx):
        name = lines[i][12:16].strip()
        groups[keys[j]][name] = j
        if int(lines[i][6:11]) in new:
            additions[keys[j]].add(name)
    explicit_h = defaultdict(list)
    for line in lines:
        if line.startswith('ATOM  ') and line[76:78].strip() == 'H':
            explicit_h[source_key(line)].append(xyz(line))
    validation = []
    pending = {groups[key][n] for key, names in additions.items() for n in names}
    for key, names in sorted(additions.items()):
        local = groups[key]
        pending.difference_update(local[n] for n in names)
        deferred = []
        neighbors = {k for n in names for k in tree.query_ball_point(pos[local[n]], 5.0) if keys[k] != key}
        hydrogens = np.array(explicit_h[key]).reshape(-1, 3)
        try:
            try:
                result = _fit(templates[key[-1]], local, pos, names, pos[sorted(neighbors)], hydrogens)
            except ValueError:
                # A rotation can move added atoms outside the initial neighborhood.
                # Refresh it for all candidate orientations on retry.
                neighbors = [k for k in cKDTree(pos).query_ball_point(pos[local['CA']], 12) if keys[k] != key]
                try:
                    result = _fit(templates[key[-1]], local, pos, names, pos[sorted(neighbors)], hydrogens)
                except ValueError:
                    # Initial coordinates of unfit additions are provisional. Later
                    # fits see this residue and the final all-pairs gate still applies.
                    deferred = sorted(pending.intersection(neighbors))
                    if not deferred:
                        raise
                    fixed = sorted(set(neighbors) - pending)
                    result = _fit(templates[key[-1]], local, pos, names, pos[fixed], hydrogens)
            delta, contact, scale, angle, guided = result
        except ValueError as exc:
            raise ValueError(f'failed fit at {key}: {exc}') from exc
        validation.append(dict(residue=key, max_bond_delta_A=delta, contact_A=contact, scale=scale, start_angle_deg=angle,
                               hydrogen_guided_seed=guided,
                               deferred_added_serials=[int(lines[idx[k]][6:11]) for k in deferred]))
    tree = cKDTree(pos)
    for j, i in enumerate(idx):
        line = lines[i]
        serial = int(line[6:11])
        if serial not in new:
            continue
        for k in tree.query_ball_point(pos[j], 2.5):
            if k != j and (keys[k] != keys[j] or np.linalg.norm(pos[j] - pos[k]) < 1.1):
                raise ValueError(f'short contact at modeled atom {serial}')
        point = ''.join(f'{v:8.3f}' for v in pos[j])
        if len(point) != 24:
            raise ValueError('coordinate overflow')
        lines[i] = line[:30] + point + line[54:]
        new[serial]['xyz'] = xyz(lines[i])
    if ''.join(line for line in lines if not (line.startswith('ATOM  ') and int(line[6:11]) in new)).encode() != source:
        raise ValueError('observed records changed')
    receipt['fit'] = validation
    return ''.join(lines).encode('ascii')
