"""Single-process-per-target redocking comparison. Serialize GPU runs externally."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import run_external_panel as panel


def command(arm, binary, paths, box, out, seed, budget):
    if arm == 'vina':
        cmd, pose = panel.build_command('vina_cpu_exh8', {'vina_python': sys.executable}, paths, box, out, seed)
        if cmd[3].count('cpu=1,') != 1:
            raise ValueError('unexpected Vina worker')
        cmd[3] = cmd[3].replace('cpu=1,', 'cpu=8,')
        return cmd, pose
    cmd = [str(binary.resolve()), 'dock', '--receptor', str(paths['receptor_manifest']),
           '--ligand', str(paths['ligand_manifest']), '--box-json', str(paths['box']),
           '--out-dir', str(out), '--backend', 'cuda', '--seed', str(seed),
           '--policy-preset', 'steric-cooperative-v1', '--search-evaluation-budget', str(budget),
           '--local-evals', '48']
    if arm == 're8':
        cmd.append('--benchmark-steric-re8')
    return cmd, out / 'poses.pdbqt'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--lane', choices=['vina', 'gpu'], required=True)
    p.add_argument('--budget', type=int, default=32768)
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    args = p.parse_args()
    if args.lane == 'vina':
        import vina
        if vina.__version__ != '1.2.7':
            raise ValueError('Vina 1.2.7 required')
    targets = sorted(f.parent for f in args.panel.glob('*/ligand.fdmol'))
    if not targets or len(set(args.seeds)) != len(args.seeds):
        p.error('empty panel or duplicate seeds')
    root = args.out.resolve()
    root.mkdir(parents=True)
    fields = 'target seed arm status wall top1_sym_rmsd top9_sym_rmsd top1_direct_rmsd top9_direct_rmsd pose_count pose_hash total_evaluations mc_proposals_completed failed_local_solves truncated_local_solves converged_local_solves exchanges exchange_accepts cross_joint_evaluations'.split()
    with (root / 'rows.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fields, extrasaction='ignore')
        writer.writeheader()
        for i, case in enumerate(targets):
            paths, box, template, heavy, ref = panel.ce.load_case(case)
            sym, method = panel.rdkit_symmetry_permutations(case, heavy, ref)
            if method != 'rdkit_chiral_substruct':
                raise ValueError(method)
            for seed in args.seeds:
                arms = ['vina'] if args.lane == 'vina' else (['v1', 're8'] if (i+seed)%2 == 0 else ['re8', 'v1'])
                for arm in arms:
                    out = root / f'{case.name}-{seed}-{arm}'
                    cmd, pose = command(arm, args.binary, paths, box, out, seed, args.budget)
                    row = dict(target=case.name, seed=seed, arm=arm)
                    with out.with_suffix('.log').open('xb') as log:
                        start = time.perf_counter()
                        try:
                            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=180).returncode
                        except subprocess.TimeoutExpired:
                            code = 124
                        row.update(wall=time.perf_counter()-start, status='completed' if not code else f'exit-{code}')
                    if not code:
                        if arm != 'vina':
                            m = json.loads((out / 'manifest.json').read_text())
                            s, e, cfg = m['steric_cooperative'], m['effort'], m['configuration']
                            if (cfg['backend'], cfg['seed'], cfg['num_modes'], cfg['local_max_evaluations']) != ('cuda', seed, 9, 48):
                                raise ValueError('configuration drift')
                            if (cfg['search_execution'] == 'experimental-steric-cooperative-re8-v1') != (arm == 're8'):
                                raise ValueError('exchange policy drift')
                            if s['joint_evaluations'] != e['total_evaluations'] or s['joint_evaluations'] + s['unused_evaluations'] != args.budget:
                                raise ValueError('work mismatch')
                            row.update(e)
                            for key in ('exchanges', 'exchange_accepts', 'cross_joint_evaluations'):
                                row[key] = s.get(key, 0)
                        try:
                            row.update(panel.evaluate_pdbqt_poses(pose, template, heavy, ref, sym))
                            row['pose_hash'] = hashlib.sha256(pose.read_bytes()).hexdigest()
                        except (ValueError, OSError) as error:
                            row['status'] = f'invalid: {error}'
                    writer.writerow(row)
                    f.flush()
                    if i == 0 and row['status'] != 'completed':
                        raise RuntimeError(f'first target failed: {out} {row}')


if __name__ == '__main__':
    main()
