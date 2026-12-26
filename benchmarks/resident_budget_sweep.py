"""Ordered native MC budget diagnostics. Panel redocking != library throughput.

Run one process per (seed, schedule); externally serialize with flock. A fresh
output directory is required. No crystal data is passed to the search engine.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import run_external_panel as panel


def complexity_cap(path):
    """Pre-specified by input structure only; never use RMSD or output score."""
    lines = path.read_text().splitlines()
    files = [line.split(maxsplit=1)[1] for line in lines if line.startswith('pdbqt ')]
    if len(files) != 1 or Path(files[0]).name != files[0]:
        raise ValueError('expected one adjacent prepared PDBQT')
    torsions = sum(line.startswith('BRANCH ') for line in path.with_name(files[0]).read_text().splitlines())
    return 32 if torsions <= 3 else 48 if torsions <= 7 else 64 if torsions <= 12 else 96

CONTROL = (1024, 15, 128)
SWEEPS = {
    'caps': [(1024, 15, n) for n in (128, 32, 96, 16, 64, 48)],
    'width': [(n, 15, 128) for n in (1024, 128, 512, 2048, 256)],
    'depth': [(1024, n, 128) for n in (15, 5, 20, 10, 30)],
    'matched': [CONTROL, (512, 30, 128), (768, 20, 128)],
    'confirm': [CONTROL, (1024, 15, 64), (1024, 15, 96), (512, 15, 128)],
    'cross': [CONTROL, (1024, 15, 64), (512, 15, 64), (768, 15, 64),
              (1024, 10, 64), (1024, 20, 64), (768, 20, 64)],
}


def load_source(args):
    if args.library:
        tasks = json.loads(args.library.read_text())['tasks']
        if len({(t['receptor'], t['box_json']) for t in tasks}) != 1:
            raise ValueError('library requires a common receptor and box')
    else:
        tasks = [dict(task_id=p.parent.name, ligand=str(p),
                      receptor=str(p.with_name('receptor.fdmol')),
                      box_json=str(p.with_name('box.json')))
                 for p in sorted(args.panel.resolve().glob('*/ligand.fdmol'))]
    if not tasks or len({t['task_id'] for t in tasks}) != len(tasks):
        raise ValueError('empty or duplicate task cohort')
    for t in tasks:
        if not t['task_id'] or Path(t['task_id']).name != t['task_id'] or t['task_id'] in ('.', '..'):
            raise ValueError('unsafe task id')
        if set(t) - {'task_id', 'seed', 'receptor', 'ligand', 'box_json'}:
            raise ValueError('per-task overrides would invalidate the sweep')
    return tasks


def measure(args, tasks, seed, schedule, run, repeat, references, policy):
    chains, steps, local = schedule
    adaptive = policy.startswith('complexity')
    refine = policy.endswith('direct')
    src = args.out / f'seed-{seed}-{adaptive}.json'
    if not src.exists():
        batch_tasks = [dict(t, seed=seed) for t in tasks]
        if adaptive:
            for task in batch_tasks:
                task['local_evals'] = complexity_cap(Path(task['ligand']))
        src.write_text(json.dumps(dict(schema_version='fd-screen-manifest-v1', tasks=batch_tasks)))
    requested = json.loads(src.read_text())['tasks']
    out = args.out / f'{run:03}-{policy}-{chains}x{steps}x{local}-{seed}'
    cmd = [str(args.binary.resolve()), 'screen', '--manifest', str(src), '--out-dir', str(out),
           '--backend', 'cuda', '--scoring', 'vina', '--resident-mc', '--optimizer', 'opt00',
           '--search-strategy', 'mc', '--num-modes', '9', '--device-ordinal', '0',
           '--profile-stages', '--max-inflight', '16', '--output-worker', '--ordered-pair-gradients',
           '--seed', str(seed), '--exhaustiveness', str(chains), '--mc-steps', str(steps),
           '--local-evals', str(local)]
    if refine:
        cmd += ['--refine-direct', 'minimize', '--refine-top-k', '9']
    start = time.monotonic()
    with out.with_suffix('.log').open('xb') as log:
        try:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout).returncode
        except subprocess.TimeoutExpired:
            code = 124
    wall = time.monotonic() - start
    meta = out / 'batch_manifest.json'
    if code in (0, 1) and meta.is_file():
        batch = json.loads(meta.read_text())
        if not all(batch['accounting'][k] for k in ('pipeline_drained', 'credits_released')):
            raise ValueError('incomplete terminal ledger')
        config = batch['configuration']
        if (config['refine_direct'], config['refine_top_k']) != (('minimize', 9) if refine else ('none', None)):
            raise ValueError('direct refinement drift')
        actual = batch['tasks']
    else:
        actual = [dict(task_id=t['task_id'], status=f'process_error_{code}') for t in tasks]
    rows = []
    for task, record in zip(requested, actual, strict=True):
        tid = task['task_id']
        if record['task_id'] != tid:
            raise ValueError('task identity mismatch')
        cap = task.get('local_evals', local)
        row = dict(run=run, repeat=repeat, seed=seed, target=tid, chains=chains, steps=steps,
                   local=cap, policy=policy, direct_calls=record.get('direct_refine_evaluations'),
                   status=record['status'], batch_wall=wall, exit_code=code,
                   torsions=record.get('torsions'), total_evaluations=record.get('total_evaluations'))
        rows.append(row)
        if record['status'] != 'completed':
            continue
        folder = out / 'tasks' / tid
        manifest = json.loads((folder / 'manifest.json').read_text())
        cfg = manifest['configuration']
        if (cfg['exhaustiveness'], cfg['mc_steps_per_chain'], cfg['local_max_evaluations']) != (chains, steps, cap) or (
                cfg['seed'], cfg['cuda_mapping'], cfg['optimizer']) != (seed, 'ordered-pair-warp4-per-chain', 'opt00'):
            raise ValueError('solver or budget drift')
        if not record['evaluations_complete'] or manifest['effort']['total_evaluations'] != row['total_evaluations']:
            raise ValueError('work receipt mismatch')
        pose = folder / 'poses.pdbqt'
        row.update(manifest['effort'], ptx=manifest['cuda_execution']['ptx_sha256'],
                   pose_hash=hashlib.sha256(pose.read_bytes()).hexdigest())
        if args.panel:
            if tid not in references:
                case = Path(task['ligand']).parent
                _, _, template, heavy, ref = panel.ce.load_case(case)
                sym, method = panel.rdkit_symmetry_permutations(case, heavy, ref)
                if method != 'rdkit_chiral_substruct':
                    raise ValueError('RDKit symmetry required; direct-only fallback is not a symmetry metric')
                references[tid] = template, heavy, ref, sym, method
            template, heavy, ref, sym, method = references[tid]
            row.update(panel.evaluate_pdbqt_poses(pose, template, heavy, ref, sym), method=method)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--panel', type=Path)
    source.add_argument('--library', type=Path)
    p.add_argument('--sweeps', nargs='+', choices=SWEEPS, default=['caps'])
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--policy-trial', action='store_true', help='fixed 48 vs input complexity caps, with/without top-9 FP64 direct minimization')
    p.add_argument('--timeout', type=int, default=360)
    args = p.parse_args()
    if args.repeats < 1 or args.timeout < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error('positive repeats/timeout and distinct seeds required')
    tasks = load_source(args)
    args.out.mkdir(parents=True)
    schedules = list(dict.fromkeys(a for sweep in args.sweeps for a in SWEEPS[sweep]))
    refs = {}
    results = []
    arms = [(s, 'fixed') for s in schedules]
    if args.policy_trial:
        arms = [(CONTROL, 'fixed')] + [((1024, 15, 48), name) for name in
                                     ('fixed', 'complexity', 'fixed-direct', 'complexity-direct')]
    (args.out / 'binary.sha256').write_text(hashlib.sha256(args.binary.read_bytes()).hexdigest() + '\n')
    run = 0
    for repeat in range(args.repeats):
        for i, seed in enumerate(args.seeds):
            order = arms.copy()
            if repeat or i:
                random.Random(seed + repeat).shuffle(order)
            for schedule, policy in order:
                rows = measure(args, tasks, seed, schedule, run, repeat, refs, policy)
                results.extend(rows)
                run += 1
                hits = [sum(r.get(f'top{k}_sym_rmsd', 999) <= 2 for r in rows) for k in (1, 9)] if args.panel else []
                print(seed, schedule, policy, round(rows[0]['batch_wall'], 3),
                      sum(r['status'] == 'completed' for r in rows), hits, flush=True)
                tmp = args.out / 'results.tmp'
                with tmp.open('w', newline='') as f:
                    writer = csv.DictWriter(f, dict.fromkeys(k for r in results for k in r))
                    writer.writeheader()
                    writer.writerows(results)
                tmp.replace(args.out / 'results.csv')
                if not any(r['status']=='completed' for r in rows):
                    raise RuntimeError(f'all tasks failed: {schedule}')


if __name__ == '__main__':
    main()
