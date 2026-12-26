"""Replay the exported MC and RE8 top-nine banks under a common native objective."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import run_external_panel as panel
from hard_pool_replay import greedy


def select(coords, energies, eligible):
    order = sorted(range(len(coords)), key=lambda i: (energies[i], i))
    # greedy uses full-buffer indices; exclude the other bank before calling.
    indices = [i for i in order if i in eligible]
    xyz = coords[indices]
    chosen = greedy(range(len(indices)), lambda i: ((xyz - xyz[i]) ** 2).sum(axis=2).mean(axis=1), 2.)
    return [indices[i] for i in chosen]


def replay(case, args):
    paths, box, template, heavy, ref = panel.ce.load_case(case)
    folders = [args.mc / 'tasks' / case.name, args.re / f'{case.name}-{args.seed}-re8']
    lines, banks, work = [], [], []
    for bank, folder in enumerate(folders):
        m = json.loads((folder / 'manifest.json').read_text())
        cfg = m['configuration']
        expected = ['resident-mc', 'experimental-steric-cooperative-re8-v1'][bank]
        if cfg['search_execution'] != expected or cfg['seed'] != args.seed or m['objective']['scoring_profile'] != 'vina':
            raise ValueError('wrong policy or seed')
        if m['box']['center_angstrom'] != box['center'] or m['box']['size_angstrom'] != box['size']:
            raise ValueError('wrong box')
        for role in ('ligand', 'receptor'):
            for suffix, key in [('', 'pdbqt_sha256'), ('_manifest', 'fdmol_sha256')]:
                if hashlib.sha256(paths[role + suffix].read_bytes()).hexdigest() != m['inputs'][role][key]:
                    raise ValueError('input drift')
        poses = panel.ce.parse_poses(folder / 'poses.pdbqt')
        if not 1 <= len(poses) <= 9 or len(poses) != m['effort']['num_modes_written']:
            raise ValueError('missing output')
        work.append(m['effort']['total_evaluations'])
        for atoms, _ in poses:
            if atoms.keys() != template.keys() or any(atoms[i][0] != template[i][0] for i in template):
                raise ValueError('atom identities differ')
            lines.append(' '.join(f'{i} ' + ' '.join(map(str, atoms[i][1])) for i in template))
            banks.append(bank)
    begin = time.perf_counter()
    p = subprocess.run([args.binary, '--replay-pool', case], input='\n'.join(lines)+'\n',
                       capture_output=True, text=True, timeout=120)
    seconds = time.perf_counter()-begin
    if p.returncode:
        raise ValueError(f'{case}: {p.stderr[-500:]}')
    calls = [int(a)+int(b) for a, b in re.findall(r'cpu_opt_evals=(\d+) final_rescores=(\d+)', p.stderr)]
    if len(calls) != len(lines):
        raise ValueError('missing refinement work')
    data = {'direct': {}, 'refined': {}}
    for line in p.stdout.splitlines():
        slot, phase, energy, *atoms = line.split()
        i = int(slot)
        xyz = {int(atoms[j]): list(map(float, atoms[j+1:j+4])) for j in range(0, len(atoms), 4)}
        points = np.array([xyz[k] for k in heavy])
        if not 0 <= i < len(lines) or i in data[phase] or sorted(xyz) != heavy or not np.isfinite(points).all() or not np.isfinite(float(energy)):
            raise ValueError('invalid replay')
        data[phase][i] = float(energy), points
    if len(data['direct']) != len(lines):
        raise ValueError('incomplete replay')
    sym, method = panel.rdkit_symmetry_permutations(case, heavy, ref)
    if method != 'rdkit_chiral_substruct':
        raise ValueError(method)
    reference = np.array([ref[k] for k in heavy])
    # Rank-only control: alternate original bank ranks, MC first. No cross-grid score comparison.
    ordinal = [0, 0]
    data['alternate'] = {}
    for i, bank in enumerate(banks):
        data['alternate'][i] = 2 * ordinal[bank] + bank, data['direct'][i][1]
        ordinal[bank] += 1
    for phase, candidates in data.items():
        slots = sorted(candidates)
        coords = np.array([candidates[i][1] for i in slots])
        energies = [candidates[i][0] for i in slots]
        for name, pool in [('mc', {0}), ('re8', {1}), ('union', {0, 1})]:
            if phase == 'alternate' and name != 'union':
                continue
            eligible = {j for j, i in enumerate(slots) if banks[i] in pool}
            chosen = select(coords, energies, eligible) if eligible else []
            # Crystal coordinates only enter evaluation, never selection or minimization.
            def rmsd(i, perms):
                return round(min(float(np.sqrt(((coords[i][list(perm)]-reference)**2).sum(axis=1).mean()))
                                 for perm in perms), 5)
            row = dict(target=case.name, seed=args.seed, phase=phase, pool=name, modes=len(chosen),
                       status='completed' if chosen else 'empty', re8_modes=sum(banks[slots[i]] for i in chosen),
                       search_calls=sum(work[b] for b in pool),
                       direct_calls=0 if phase == 'alternate' else sum(
                           1 + (calls[i] if phase == 'refined' else 0) for i,b in enumerate(banks) if b in pool),
                       replay_process_seconds=seconds, selected=' '.join(str(slots[i]) for i in chosen))
            for metric, perms in [('sym',sym), ('direct',[range(len(heavy))])]:
                distances = {i:rmsd(i, perms) for i in eligible}
                row[f'top1_{metric}_rmsd'] = distances[chosen[0]] if chosen else ''
                row[f'top9_{metric}_rmsd'] = min((distances[i] for i in chosen), default='')
                row[f'oracle_{metric}_rmsd'] = min(distances.values(), default='')
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('panel', 'mc', 're', 'binary', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    cases = sorted(p.parent for p in args.panel.glob('*/ligand.fdmol'))
    if not cases:
        parser.error('empty panel')
    with args.out.open('x', newline='') as f:
        writer = None
        for case in cases:
            for row in replay(case, args):
                if writer is None:
                    writer = csv.DictWriter(f, row.keys())
                    writer.writeheader()
                writer.writerow(row)


if __name__ == '__main__':
    main()
