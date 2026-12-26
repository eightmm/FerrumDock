"""Research-only parallel ring feature. No atom typing or chemistry repair.

Six symmetric tensor components per grid node; pose orientation is contracted
*after* trilinear interpolation. This is a hypothesis, not a Vina term.
"""
from pathlib import Path


def rings(path: Path, serials):
    """RDKit cycle basis on the explicitly aromatic edge subgraph only."""
    from rdkit import Chem
    indices = {s: i for i, s in enumerate(serials)}
    if len(indices) != len(serials):
        raise ValueError('duplicate serial')
    graph = Chem.RWMol()
    nodes = {}
    for line in path.read_text().splitlines():
        if not line.startswith('bond '):
            continue
        _, a, b, order, *flags = line.split()
        if order != 'aromatic':
            continue
        if 'aromatic=true' not in flags:
            raise ValueError('inconsistent aromatic edge')
        for key in (a, b):
            if key not in nodes:
                nodes[key] = graph.AddAtom(Chem.Atom(0))
        graph.AddBond(nodes[a], nodes[b], Chem.BondType.SINGLE)
    order = [indices[int(s)] for s in nodes]
    return [[order[i] for i in ring] for ring in Chem.GetSymmSSSR(graph) if len(ring) in (5, 6)]


def frames(xyz, cycles):
    import numpy as np
    centers, normals = [], []
    for cycle in cycles:
        p = xyz[..., cycle, :]
        center = p.mean(axis=-2)
        q = p - center[..., None, :]
        normal = np.cross(q, np.roll(q, -1, axis=-2)).sum(axis=-2)
        norm = np.linalg.norm(normal, axis=-1, keepdims=True)
        if not np.isfinite(norm).all() or (norm < 1e-8).any():
            raise ValueError('degenerate ring')
        centers.append(center)
        normals.append(normal / norm)
    return np.stack(centers, axis=-2), np.stack(normals, axis=-2)


def symmetric(n):
    import numpy as np
    x, y, z = np.moveaxis(n, -1, 0)
    return np.stack((x*x, y*y, z*z, x*y, x*z, y*z), axis=-1)


def weights(points, centers, normals):
    """Parallel/offset face contacts; intentionally excludes T-shaped contacts."""
    import numpy as np
    delta = points[:, None, :] - centers
    axial = np.abs(np.einsum('irc,rc->ir', delta, normals))
    lateral2 = np.maximum(0., np.einsum('irc,irc->ir', delta, delta) - axial**2)
    return np.exp(-.5 * (((axial - 3.6) / .6)**2 + lateral2 / 1.6**2))


def field(points, directions, centers, normals, origin, spacing=.375):
    """Materialize only queried corners for offline accuracy checks, not GPU timing."""
    import itertools
    import numpy as np
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('bad grid spacing')
    u = (points - origin) / spacing
    low = np.floor(u).astype(np.int64)
    frac = u - low
    corners = np.array(list(itertools.product((0, 1), repeat=3)))
    nodes, lookup = np.unique((low[:, None, :] + corners).reshape(-1, 3), axis=0, return_inverse=True)
    tensor = symmetric(normals)
    values = np.empty((len(nodes), 6))
    for start in range(0, len(nodes), 1024):
        section = slice(start, start + 1024)
        values[section] = weights(origin + nodes[section]*spacing, centers, normals) @ tensor
    coeff = np.where(corners, frac[:, None, :], 1 - frac[:, None, :]).prod(axis=-1)
    sampled = np.einsum('ij,ijk->ik', coeff, values[lookup.reshape(-1, 8)])
    return (sampled * symmetric(directions) * [1, 1, 1, 2, 2, 2]).sum(axis=1)


def make_feature(folder, fixture, diagnostics):
    import numpy as np
    import compare_engines as ce
    receptor = ce.parse_poses(folder / 'receptor.pdbqt')[0][0]
    rec = rings(folder / 'receptor.fdmol', list(receptor))
    lig = rings(folder / 'ligand.fdmol', fixture['atom_serials'])
    diagnostics.update(receptor_rings=len(rec), ligand_rings=len(lig))
    if not rec or not lig:
        return lambda xyz, f, scores: {'grid_plus_pi': scores['grid_objective']}
    centers, normals = frames(np.array([a[1] for a in receptor.values()]), rec)
    origin = np.array(fixture['box_center_angstrom']) - .5*np.array(fixture['box_size_angstrom'])

    def feature(xyz, f, scores):
        p, n = (a.reshape(-1, 3) for a in frames(xyz, lig))
        sampled = field(p, n, centers, normals, origin)
        direct = (weights(p, centers, normals) * (n @ normals.T)**2).sum(axis=1)
        err = np.abs(sampled - direct)
        diagnostics.update(ring_samples=len(p), absolute_error_sum=float(err.sum()), max_error=float(err.max()))
        bonus = sampled.reshape(len(xyz), len(lig)).sum(axis=1)
        return {'grid_plus_pi': np.asarray(scores['grid_objective']) - .5*bonus}
    return feature
