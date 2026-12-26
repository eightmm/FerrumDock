"""Independently reduce P5 or PR371 attempts. Never load the runner's summary."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import digest, atomic_json, evaluate_poses, load_case, paired_json

REPO = Path(__file__).resolve().parents[2]
from run_p5_search_ablation import ARMS, ROLE_ARMS, SEEDS
from run_p5b_sampling_ablation import DEFAULT_ARMS as WIDE_ARMS


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(text):
    value = json.loads(text)
    json.dumps(value, allow_nan=False)
    return value


def validate_p5(r, raw, *, wide=False):
    check(r['returncode'] == 0, 'successful P5 row with child error')
    check(all(k in r and type(r[k]) is type(v) and r[k] == v for k, v in raw.items()), 'raw stdout mismatch')
    # Legacy records have none of the termination fields. A partial record
    # must not bypass the partition and solve checks by losing its reason.
    termination = {'search_termination', 'unused_search_evals', 'unused_audit_evals',
                   'failed_solves', 'truncated_solves'}
    if termination.intersection(raw) or termination.intersection(r):
        counters = (termination - {'search_termination'}) | {
            'audit_reserve', 'search_evals', 'fast_min', 'full_ref', 'clash_audit_checked'}
        check(termination.issubset(raw) and all(type(raw.get(k)) is int and raw[k] >= 0 for k in counters),
              'missing or invalid termination counters')
    for field in ('seed', 'arm', 'max_evals'):
        check(raw[field] == r[field], 'invalid P5 identity')
    keys = ('screen_evals', 'fast_evals', 'full_evals', 'emp_evals', 'audit_evals', 'final_evals')
    check(all(type(raw[k]) is int and raw[k] >= 0 for k in keys), 'invalid evaluation count')
    work = sum(raw[k] for k in keys)
    check(0 < work == raw['total_evals'] <= raw['max_evals'], 'wrong total work')
    if wide:
        check(raw['search_evals'] == work - raw['final_evals'], 'wrong search subtotal')
        if raw['arm'] == 'S00_vina_mc':
            check(raw['final_evals'] == raw['post_evals'] == raw['emp_refine_evals'] == 0, 'unexpected post work')
        else:
            check(raw['search_and_final_capped'] is True, 'uncapped wide arm')
            baseline, verify = raw['baseline_evals'], raw['verification_evals']
            refinement = raw['arm'].endswith('_emp_refine')
            check(all(type(v) is int and v >= 0 for v in (baseline, verify, raw['emp_refine_evals'],
                  raw['emp_refine_accepted'], raw['post_evals'])), 'bad final counter')
            check(raw['emp_refine_accepted'] <= verify <= baseline <= 20 and
                  raw['emp_refine_evals'] <= 32 * baseline, 'wrong refinement work')
            check((raw['post_evals'] == 0 and baseline >= raw['modes']) if refinement else
                  (baseline == 0 and raw['modes'] <= raw['post_evals'] <= 20), 'wrong post pool')
            check(raw['final_evals'] == 2*raw['post_evals'] + raw['emp_refine_evals'] + baseline + verify,
                  'wrong final subtotal')
            check(raw['search_evals'] <= raw['max_evals'] - (680 if refinement else 40), 'unreserved final work')
    check(raw['audit_evals'] <= raw.get('audit_reserve', 32768), 'audit overrun')
    if 'search_termination' in raw:
        remaining = raw['unused_search_evals']
        audit_left = raw['unused_audit_evals']
        check(remaining in (0, 1) and audit_left >= 0 and audit_left + raw['audit_evals'] == raw['audit_reserve'],
              'invalid unused search or audit credits')
        reason = 'insufficient_proposal_credit' if remaining else 'search_budget_exhausted'
        check(raw['search_termination'] == reason, 'wrong budget termination')
        reserve = (680 if raw['arm'].endswith('_emp_refine') else 40) if wide and raw['arm'] != 'S00_vina_mc' else (
            18 if raw['arm'] in ('S01_vina_mc_emp_rank', 'S04_clash_fast_full_emp') else 0)
        check(raw['search_evals'] == work - raw['final_evals'] and
              raw['search_evals'] + remaining + audit_left + reserve == raw['max_evals'], 'unbalanced partitions')
        solves = raw['fast_min'] + raw['full_ref'] + raw['clash_audit_checked']
        check(0 <= raw['failed_solves'] <= solves and 0 <= raw['truncated_solves'] <= solves - raw['failed_solves'],
              'inconsistent solve counts')
    rank = raw['first_hit']
    check(0 <= rank <= raw['modes'] <= 9, 'bad rank')
    if raw['modes']:
        check(r['status'] == ('ok' if wide else 'completed') and
              0 <= raw['best_rmsd'] <= raw['top1_rmsd'], 'invalid RMSD')
        # RMSD is printed at finite precision; do not infer a hit at rounded 2.000.
        for value, hit in [(raw['top1_rmsd'], rank == 1), (raw['best_rmsd'], rank != 0)]:
            check(abs(value - 2) <= 0.0005 or (value < 2) == hit, 'inconsistent RMSD and hit')
    else:
        check(r['status'] == 'no_valid_pose' and raw['best_rmsd'] is raw['top1_rmsd'] is None
              and r['reason'], 'invalid empty result')
    return rank, work


def cuda_cases(plan, targets_dir):
    panel = REPO / 'benchmarks/panel_v2/manifest.json'
    check(digest(panel) == plan['panel_sha256'], 'panel changed')
    specs = load(panel.read_text())['targets']
    cases = {}
    for t in plan['targets']:
        case = load_case(targets_dir / t)
        pins = {k: v['sha256'] for k, v in specs[t]['files'].items()}
        check({p.name: digest(p) for p in case[0].values()} == pins, f'{t}: changed reference inputs')
        cases[t] = case, pins
    return cases


def check_manifest(r, m, plan):
    for key in ('status', 'exit_code', 'effort', 'configuration', 'cuda_execution', 'objective', 'timing_ms'):
        check(r[key] == m[key], f'attempt differs from manifest: {key}')
    check(r['steric_cooperative'] == m.get('steric_cooperative'), 'steric counters differ from manifest')
    check(m['build']['executable_sha256'] == plan['binary_sha256'] and
          m['cuda_execution']['device_ordinal'] == plan['device_ordinal'], 'wrong binary or device')
    cfg = m['configuration']
    check(cfg['seed'] == r['seed'] and cfg['search_evaluation_budget'] == r['cap'] and
          cfg['num_modes'] == plan['modes'] == 50 and cfg['exhaustiveness'] == 16 and
          cfg['local_max_evaluations'] == 128 and cfg['optimizer'] == 'opt00' and
          cfg['rmsd_metric'] == 'direct' and cfg['rmsd_cutoff_angstrom'] == 2.0, 'control policy drift')
    check((r['mode'] == 'mc') == (m.get('steric_cooperative') is None) and
          ('--benchmark-steric-control' in r['argv']) == (r['mode'] != 'batch'), 'wrong control arm')


def cuda_result(r, folder, plan, inputs):
    check(r['exit_code'] == 0 and r['configuration']['backend'] == 'cuda', 'not a CUDA success')
    check(digest(folder / 'manifest.json') == r['manifest_sha256'], 'manifest drift')
    m = paired_json((folder/'manifest.json').read_bytes())
    check_manifest(r, m, plan)
    (_, box, template, heavy, reference), pins = inputs
    for role in ('ligand', 'receptor'):
        check(m['inputs'][role]['fdmol_sha256'] == pins[role+'.fdmol'], 'wrong prepared input')
    for k in ('center', 'size'):
        check(all(abs(a-b) <= 5.01e-7 for a,b in zip(m['box'][k+'_angstrom'], box[k], strict=True)),
              'physical box mismatch')
    artifacts = {a['path']: a['sha256'] for a in m['artifacts']}
    for name in ('scores.tsv', 'poses.sdf', 'poses.pdbqt'):
        check(digest(folder / name) == r['outputs'][name] == artifacts[name], 'output drift')
    poses = evaluate_poses(folder/'poses.pdbqt', template, heavy, reference, [heavy], False)['poses']
    for actual, saved in zip(poses, r['metrics']['poses'], strict=True):
        check(all(actual[k] == saved[k] for k in ('rank','reported_score','direct_rmsd_angstrom')),
              'attempt differs from replayed PDBQT metrics')
    work = r['effort']['total_evaluations']
    check(0 < work <= r['cap'] and len(poses) == r['effort']['num_modes_written'], 'invalid CUDA work')
    for i, p in enumerate(poses, 1):
        check(p['rank'] == i and p['direct_rmsd_angstrom'] >= 0, 'invalid CUDA pose')
    return next((p['rank'] for p in poses if p['direct_rmsd_angstrom'] <= 2), 0), work


def cuda_science(row):
    # Execution epochs contain timing and grouping, not scientific counters.
    return (row['outputs'], row['effort'],
            {k: v for k, v in (row['steric_cooperative'] or {}).items() if k != 'resident_epochs'})


def actually_grouped(policy):
    solves = policy['checkpoint_promotions_attempted'] + policy['terminal_promotions_attempted']
    groups = policy['resident_epochs']['hard_solve_batches'] - policy['fresh_restarts_attempted']
    return 0 < groups < solves <= 16 * groups


def reduce_run(root, targets_dir=REPO/'data/local/panel_v2/targets'):
    plan = load((root / 'plan.json').read_text())
    cpu = 'cohort' in plan
    targets = plan['cohort' if cpu else 'targets']
    wide = cpu and 'cap_search_and_final' in plan
    seeds = list(range(42, 47)) if wide else list(SEEDS) if cpu else [42, 43]
    cells = [(a, plan['max_evals']) for a in plan['arms']] if cpu else [
        (mode, cap) for cap in (16384, 32768, 65536) for mode in ('mc', 'serial', 'batch')
    ] + [('mc', 131072)]
    if wide:
        panel = REPO/'benchmarks/panel_v2/manifest.json'
        check(plan['split'] in ('dev', 'held_out') and plan['manifest'] == digest(panel), 'unverified split')
        roster = sorted(k for k,v in load(panel.read_text())['targets'].items() if v['split'] == plan['split'])
        check(targets == roster and plan['arms'] == WIDE_ARMS and plan['max_evals'] == 32768 and
              plan['cap_search_and_final'] is True, 'unexpected P5b plan')
    elif cpu:
        check(plan['arms'] in (ARMS, ROLE_ARMS) and plan['max_evals'] == 32768, 'unexpected P5 plan')
    else:
        check(plan['cells'] == [list(cell) for cell in cells], 'unexpected control plan')
    count = {'dev':82, 'held_out':39}[plan['split']] if wide else 24 if cpu else 8
    check(len(set(targets)) == len(targets) == count and plan['seeds'] == seeds,
          'unexpected target count or seeds')
    check(all(t.isalnum() and len(t) == 4 for t in targets), 'bad target ID')
    inputs = {} if cpu else cuda_cases(plan, targets_dir)
    expected = {(t, s, a, cap) for t in targets for s in seeds for a, cap in cells}
    rows, records, issues, ptx = {}, [], [], set()
    for line in (root / 'attempts.jsonl').read_text().splitlines():
        r = load(line)
        t, s = r['target'], r['seed']
        a, cap = (r['arm'], r['max_evals']) if cpu else (r['mode'], r['cap'])
        key = (t, s, a, cap)
        check(key in expected and key not in rows, f'duplicate or unexpected {key}')
        rows[key] = r
        status = r['status']
        if wide and status == 'ok':
            status = 'completed'
        check(status in ('completed', 'no_valid_pose', 'failed', 'timeout', 'error'), 'invalid status')
        if status != 'completed':
            issues.append(dict(key=key, status=status, reason=r.get('reason') or status))
        if status != 'completed' and not (cpu and status == 'no_valid_pose'):
            hit, work = 0, None
        elif cpu:
            text = (root / 'logs' / f'{t}-{s}-{a}.stdout').read_text()
            hit, work = validate_p5(r, load(text.strip().splitlines()[-1]), wide=wide)
        else:
            hit, work = cuda_result(r, root / f'{t}-{s}-{a}-{cap}' / 'dock', plan, inputs[t])
            ptx.add(r['cuda_execution']['ptx_sha256'])
        wall = r['wall_s' if cpu else 'process_wall_seconds']
        check(math.isfinite(wall) and wall >= 0, 'invalid wall time')
        records.append(dict(target=t, seed=s, arm=a, cap=cap, status=status, first_hit=hit,
                            evaluations=work, wall_s=wall))
    check(set(rows) == expected, 'missing attempts')
    if not cpu:
        check(len(ptx) <= 1, 'mixed CUDA modules')
        for cap in (16384, 32768, 65536):
            grouped = 0
            for (t, s, a, budget), r in rows.items():
                if a != 'batch' or cap != budget or r['status'] != 'completed':
                    continue
                grouped += actually_grouped(r['steric_cooperative'])
            if not grouped:
                issues.append(dict(cap=cap, status='no_grouping'))
        for t, s, a, cap in sorted(rows):
            if a != 'serial':
                continue
            pair = [rows[t, s, mode, cap] for mode in ('serial', 'batch')]
            if any(x['status'] != 'completed' for x in pair):
                continue
            if cuda_science(pair[0]) != cuda_science(pair[1]):
                issues.append(dict(key=(t, s, a, cap), status='serial_batch_mismatch'))
    summary = []
    for a, cap in cells:
        subset = [x for x in records if (x['arm'], x['cap']) == (a, cap)]
        hits = {f'top{k}': sum(0 < x['first_hit'] <= k for x in subset) for k in (1, 3, 5, 9)}
        summary.append(dict(arm=a, cap=cap, attempts=len(subset), **hits,
                            no_pose=sum(x['status'] == 'no_valid_pose' for x in subset),
                            median_wall_s=statistics.median(x['wall_s'] for x in subset)))
    return records, summary, issues, sorted(ptx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--targets-dir', type=Path, default=REPO/'data/local/panel_v2/targets')
    args = parser.parse_args()
    records, summary, issues, ptx = reduce_run(args.root, args.targets_dir)
    out = args.out
    out.mkdir()
    blocked = any(x['status'] != 'no_valid_pose' for x in issues)
    atomic_json(out / 'summary.json', dict(cells=summary, loaded_ptx=ptx, comparison_blocked=blocked,
                attempts_sha256=digest(args.root / 'attempts.jsonl'), plan_sha256=digest(args.root / 'plan.json')))
    atomic_json(out / 'failures.json', issues)
    with (out / 'metrics.tsv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(records)
    with (out / 'REPORT.md').open('x') as f:
        print('# Independent replay\n\nDescriptive only. Comparison blocked:', blocked,
              '\n\n| arm | cap | N | Top1 | Top3 | Top5 | Top9 | no pose | median process s |',
              '\n|---|---:|---:|---:|---:|---:|---:|---:|---:|', file=f)
        for cell in summary:
            print('| ' + ' | '.join(map(str, cell.values())) + ' |', file=f)
    with (out / 'SHA256SUMS').open('x') as f:
        for path in sorted(out.iterdir()):
            if path.name != 'SHA256SUMS':
                print(digest(path), path.name, sep='  ', file=f)
    return 3 if blocked else 0


if __name__ == '__main__':
    raise SystemExit(main())
