"""Offline hard-pool selection experiment. No pose optimization or reference-based ranking.

Use the chemistry venv (NumPy, optionally Vina 1.2.7). The input is a single
search_policy_bench --capture-hard-pool JSONL. Pose coordinates are private.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import search_policy_comparison as audit


CUTOFFS = (1., 1.5, 2., 3., 4.)


def posed_ligand(text, serials, xyz):
    """Change only PDBQT XYZ; preserve the original ligand tree, charges and atom types."""
    coords = dict(zip(serials, xyz, strict=True))
    if len(coords) != len(serials):
        raise ValueError('duplicate prepared serial')
    lines = []
    for line in text.splitlines():
        if line.startswith(('ATOM  ', 'HETATM')):
            serial = int(line[6:11])
            point = coords.pop(serial)
            fields = ''.join(f'{x:8.3f}' for x in point)
            if len(point) != 3 or not all(map(math.isfinite, point)) or len(fields) != 24:
                raise ValueError('unrepresentable PDBQT coordinate')
            line = line[:30] + fields + line[54:]
        lines.append(line)
    if coords:
        raise ValueError('unwritten ligand atoms')
    return '\n'.join(lines) + '\n'


def vina_scorer(folder, fixture):
    import vina
    if vina.__version__ != '1.2.7':
        raise ValueError('expected AutoDock Vina 1.2.7')
    for name in ('receptor.pdbqt', 'ligand.pdbqt'):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != fixture['input_sha256'][name]:
            raise ValueError('Vina input digest mismatch')
    template = (folder / 'ligand.pdbqt').read_text(encoding='ascii')
    engine = vina.Vina(sf_name='vina', cpu=1, seed=42, verbosity=0, no_refine=False)
    engine.set_receptor(str(folder / 'receptor.pdbqt'))
    engine.set_ligand_from_string(template)
    engine.compute_vina_maps(center=fixture['box_center_angstrom'], box_size=fixture['box_size_angstrom'])

    def score(candidate):
        pdbqt = posed_ligand(template, fixture['atom_serials'], candidate['atom_coords_angstrom'])
        engine.set_ligand_from_string(pdbqt)
        # One reference for the whole ligand. Default score() cancels each pose's own intra.
        value = float(engine.score(unbound_energy=0.0)[0])
        if not math.isfinite(value):
            raise ValueError('nonfinite upstream Vina rescore')
        return value
    return score


def greedy(order, squared_distances, cutoff):
    """Strict < cutoff suppresses a candidate. The reference is not an input."""
    import numpy as np
    available = np.ones(len(order), dtype=bool)
    selected = []
    for i in order:
        if available[i]:
            selected.append(i)
            if len(selected) == 9:
                break
            available &= squared_distances(i) >= cutoff * cutoff
    return selected


def replay(run, fixture, common, score=None, extra=None):
    import numpy as np
    pool = run['hard_pool']
    n = len(pool)
    if n != run['post_search_direct_calls'] or n != run['common_pool_count'] or not n:
        raise ValueError('empty or incomplete hard pool')
    if run['status'] != 'ok' or not run['controller_matches_measured']:
        raise ValueError('failed run or unverified accounting')
    ids = [c['candidate_id'] for c in pool]
    if len(set(ids)) != n:
        raise ValueError('duplicate candidate ID')
    xyz = np.asarray([c['atom_coords_angstrom'] for c in pool], dtype=np.float64)
    if xyz.shape != (n, fixture['atom_count'], 3) or not np.isfinite(xyz).all():
        raise ValueError('invalid coordinates')
    points = xyz[:, fixture['heavy_atom_indices']]
    permutations = np.asarray(fixture['graph_automorphisms'])
    if not fixture['retained_graph_automorphisms_exact']:
        raise ValueError('incomplete symmetry enumeration')
    def distances(ref):
        best = np.full(n, np.inf)
        for perm in permutations:
            delta = points - ref[perm]
            np.minimum(best, np.einsum('ijk,ijk->i', delta, delta) / len(ref), out=best)
        return best
    cache = {}
    def pairwise(i):
        if i not in cache:
            cache[i] = distances(points[i])
        return cache[i]
    def key(i):
        c = pool[i]
        return c['chain_id'], c['proposal_index'], c['candidate_id']
    scores = {name: [c[name] for c in pool] for name in ('grid_objective', 'direct_objective', 'direct_inter')}
    if extra:
        scores.update(extra(xyz, fixture, scores))
    chosen = {}
    for method, values in scores.items():
        if len(values) != n or not all(map(math.isfinite, values)):
            raise ValueError('invalid scores')
        order = sorted(range(n), key=lambda i: (values[i], key(i)))
        for cutoff in CUTOFFS:
            chosen[f'{method}:{cutoff:g}'] = greedy(order, pairwise, cutoff)
    baseline = chosen['grid_objective:2']
    if [ids[i] for i in baseline] != [c['candidate_id'] for c in common]:
        raise ValueError('baseline replay did not recover the native common selection')
    for i, c in zip(baseline, common, strict=True):
        if c['atom_coords_angstrom'] != pool[i]['atom_coords_angstrom'] or c['search_objective_kcal_mol'] != pool[i]['grid_objective']:
            raise ValueError('selected pose differs from receipt')
    rescored = []
    if score:
        rescored = [score(pool[i]) for i in baseline]
        chosen['vina127_fixed9'] = [i for _, i in sorted(zip(rescored, baseline), key=lambda pair: pair[0])]
    chosen['direct_fixed9'] = sorted(baseline, key=lambda i: scores['direct_objective'][i])
    # Reference coordinates are used only after all ranking decisions are fixed.
    reference = np.asarray(fixture['reference_heavy_coords_angstrom'])
    sym = np.sqrt(distances(reference))
    direct = np.sqrt(np.square(points - reference).sum(axis=2).mean(axis=1))
    def result(indices):
        return {'ids': [ids[i] for i in indices], 'top1': bool(sym[indices[0]] <= 2),
                'top9': bool(min(sym[indices]) <= 2), 'direct_top1': bool(direct[indices[0]] <= 2)}
    return dict(run_id=run['run_id'], target=run['complex'], arm=run['strategy'], seed=run['seed'],
                n=n, any_hit=bool(min(sym) <= 2), max_shift=max(c['direct_replay_max_shift_angstrom'] for c in pool),
                vina_scores=rescored, methods={k: result(v) for k, v in chosen.items()})


def analyze(path, fixtures=None, aromatic=False):
    rows, digest = audit.load_records(path)
    data = audit.validate_records(rows)
    if data['protocol'].get('pool_schema') != 'fd-hard-pool-v1':
        raise ValueError('input does not declare fd-hard-pool-v1')
    if aromatic and not fixtures:
        raise ValueError('aromatic replay requires prepared fixtures')
    scorers = {}
    for rid, run in data['runs'].items():
        if run['strategy'] not in (*audit.BANK_ARMS, 'mc-chains-v1'):
            continue
        t = run['complex']
        f = data['fixtures'][t]
        if fixtures and t not in scorers:
            folder = (fixtures / t).resolve()
            if folder.parent != fixtures.resolve():
                raise ValueError('invalid fixture directory')
            for name in ('receptor.fdmol', 'ligand.fdmol'):
                if hashlib.sha256((folder / name).read_bytes()).hexdigest() != f['input_sha256'][name]:
                    raise ValueError('prepared graph digest mismatch')
            scorers[t] = vina_scorer(folder, f)
        diagnostic = {}
        extra = None
        if aromatic:
            from aromatic_field import make_feature
            extra = make_feature(fixtures / t, f, diagnostic)
        yield dict(input_sha256=digest, aromatic=diagnostic,
                   **replay(run, f, data['candidates'][rid]['common'], scorers.get(t), extra))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--vina-fixtures', type=Path, help='also rerank the original common Top-9 with Vina 1.2.7')
    parser.add_argument('--aromatic-field', action='store_true', help='also evaluate experimental parallel ring grid')
    args = parser.parse_args()
    for row in analyze(args.input, args.vina_fixtures, args.aromatic_field):
        print(json.dumps(row, allow_nan=False))
