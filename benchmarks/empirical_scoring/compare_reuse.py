"""Compare two explicit binaries under the same multi-receptor overlap policy."""
import argparse
import json
import math
from pathlib import Path
import statistics

from compare_overlap import compare, inspect, require, sha
from overlap_pairs import order, telemetry, validate_receipt, write_report
from cpu_cache_pairs import paired
from verify_scale import check_build, check_oom_counters


def compare_builds(root, binaries, reader, size, *, reference=None, staged_trial=False, reuse_trial=False):
    require(not (staged_trial and reuse_trial), 'choose only one workspace trial')
    trial = staged_trial or reuse_trial
    hashes = {key: sha(path) for key, path in binaries.items()}
    require(set(hashes) == {'base', 'candidate'} and len(set(hashes.values())) == (1 if trial else 2),
            'same executable required for workspace trial' if trial else 'two distinct builds required')
    results = {}
    expected = None
    for key in ('base', 'candidate'):
        folder = root/key
        staged = staged_trial and key == 'candidate'
        reuse = reuse_trial and key == 'candidate'
        override = {'reuse_workspaces': True} if reuse else {'staged_opt00_workspace': True} if staged else None
        identity, signatures, measures = inspect(folder, reader, size, True, override=override)
        require(identity['binary'] == hashes[key] and identity['multi'], 'wrong executable or policy')
        proof = json.loads((root/(key+'.json')).read_text())
        effort = validate_receipt(folder, size, identity, proof, staged=staged)
        plan = json.loads((folder/'plan.json').read_text())
        flags = plan['flags'].copy()
        if staged:
            # inspect has already matched the full argv against execution_flags.
            flags.remove('--staged-opt00-workspace')
        if reuse:
            flags.remove('--reuse-workspaces')
        require(proof.get('effort_validator') == sha(Path(__file__).with_name('scale_effort.py')),
                'missing or stale effort validator; reverify both runs')
        common = (effort, plan['inputs'], plan['script'], flags, proof['verifier'], proof['effort_validator'])
        batch = json.loads((folder/str(size)/'batch_manifest.json').read_text())
        if trial:
            record, = proof['reports']
            require(proof.get('warm_batch_verified') is True and
                    proof.get('warm_batch_sha256') == sha(folder/'warm/batch_manifest.json'),
                    'missing or changed warm batch')
            warm = json.loads((folder/'warm/batch_manifest.json').read_text())
            check_oom_counters(warm)
            cfg = warm['configuration']
            require(cfg.get('reuse_workspaces') is reuse and cfg.get('dynamic_slots') is False,
                    'wrong warm workspace policy')
            for field in ('resident_stream_limit', 'max_inflight', 'verify_overlap', 'verify_overlap_receptors'):
                require(type(cfg.get(field)) is int and cfg[field] == batch['configuration'].get(field),
                        f'warm policy drift: {field}')
            revision = proof.get('expected_revision')
            require(revision and check_build(*record['build'], expected_revision=revision) and
                    record.get('embedded_clean_revision') is True and
                    proof.get('oom_recovery_allowed') is False and 'restart_summary_sha256' not in record,
                    'workspace trial requires clean, uninterrupted verifier proof')
            common += (revision,)
        if expected is None:
            expected = common
        require(expected == common, 'effort, input or runner drift')
        if not trial:
            # The executable is the sole allowed difference in a build comparison.
            identity.pop('binary')
        if reference is not None:
            science = (identity, signatures, common, hashes)
            require(reference.setdefault('science', science) == science, 'across-launch scientific drift')
        measures['prepare_ms_total'] = batch['stage_timing_ms']['prepare_ms_total']
        results[key] = identity, signatures, measures
    result = compare(results['base'], results['candidate'])
    result['base'] = result.pop('inline')
    result['candidate'] = result.pop('overlap')
    result['builds'] = hashes
    if staged_trial:
        result.update(staged_workspace_trial=True, revision=common[-1])
    if reuse_trial:
        result.update(reuse_workspace_trial=True, revision=common[-1])
    return result


def selection_stages(batch):
    # These counters overlap. Never sum them or substitute them for wall time.
    names = ('resident_candidate_selection', 'resident_wait_snapshot', 'resident_workspace',
             'resident_tail', 'resident_no_pending', 'writer_commit_ack')
    profile = batch['stage_profile_ms']
    require(all(type(profile.get(k)) in (int,float) and math.isfinite(profile[k]) and
                profile[k]>0 for k in names), 'missing or invalid selection stage')
    return {k+'_ms':profile[k] for k in names}


def snapshot_stages(batch, *, required=True):
    # Nested inside resident_wait_snapshot. Never sum them into outer wait or wall time.
    profile = batch.get('stage_profile_ms')
    require(isinstance(profile, dict), 'missing stage profile')
    nested = ('resident_stream_sync', 'resident_snapshot_decode')
    if not required and not any(k in profile for k in nested):
        return {}
    wait = profile.get('resident_wait_snapshot')
    require(type(wait) in (int, float) and math.isfinite(wait) and wait >= 0,
            'missing or invalid enclosing wait stage')
    require(all(type(profile.get(k)) in (int, float) and math.isfinite(profile[k]) and
                profile[k] >= 0 for k in nested), 'invalid snapshot breakdown')
    # Each manifest duration is independently rounded to micro-millisecond precision.
    require(sum(profile[k] for k in nested) <= wait + 0.000002,
            'snapshot subintervals exceed enclosing wait')
    return {k+'_ms': profile[k] for k in nested}


def paired_metric(pairs, key):
    if not any(r['A'][key] == 0 for r in pairs):
        return paired(pairs, key)
    return dict(paired_delta_pct=None, ci95=None, reason='zero baseline in at least one pair',
                medians={k: statistics.median(r[k][key] for r in pairs) for k in 'AB'},
                variance={k: statistics.variance(r[k][key] for r in pairs) for k in 'AB'})


def analyze(root, binaries, reader, size, *, stages=False, snapshot=False, staged_trial=False, reuse_trial=False):
    arms = ('base', 'candidate')
    order((root/'order.log').read_text().splitlines(), arms)
    reference, rows, pairs = {}, [], []
    for i in range(1, 11):
        folder = root/str(i)
        report = compare_builds(folder, binaries, reader, size, reference=reference, staged_trial=staged_trial,
                                reuse_trial=reuse_trial)
        require(report == json.loads((folder/'pair.json').read_text()), 'pair replay drift')
        for arm in arms:
            if stages or snapshot:
                batch = json.loads((folder/arm/str(size)/'batch_manifest.json').read_text())
                if stages:
                    report[arm].update(selection_stages(batch))
                if snapshot:
                    report[arm].update(snapshot_stages(batch))
            rows.append(dict(pair=i, policy=arm, **report[arm], **telemetry(folder/arm, size)))
        pairs.append(dict(A=report['base'], B=report['candidate']))
    stats = {key: paired_metric(pairs, key) for key in pairs[0]['A'] if key != 'peak_open'}
    identity, _, common, builds = reference['science']
    return rows, dict(identity=identity, builds=builds, effort_per_launch=common[0], tasks=size,
                      launches=len(rows), baseline='base', candidate='candidate', stats=stats,
                      **(dict(staged_workspace_trial=True, revision=common[-1]) if staged_trial else {}),
                      **(dict(reuse_workspace_trial=True, revision=common[-1]) if reuse_trial else {}),
                      wins=sum(r['B']['wall_ms'] < r['A']['wall_ms'] for r in pairs))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('root', 'base', 'candidate', 'reader', 'out'):
        parser.add_argument(field, type=Path)
    parser.add_argument('size', type=int)
    trials = parser.add_mutually_exclusive_group()
    trials.add_argument('--reuse-workspace-trial', action='store_true', help='same clean binary; candidate reuses idle workspaces')
    trials.add_argument('--staged-workspace-trial', action='store_true', help='same clean binary; base ordered, candidate staged OPT00')
    parser.add_argument('--abba', action='store_true', help='audit ten numbered pairs and write a report directory')
    parser.add_argument('--selection-stages', action='store_true', help='include positive profiled selection/wait stages in ABBA reports')
    parser.add_argument('--snapshot-stages', action='store_true', help='include nested snapshot sync/decode stages in ABBA reports')
    args = parser.parse_args(argv)
    if args.selection_stages and not args.abba:
        parser.error('--selection-stages requires --abba')
    if args.snapshot_stages and not args.abba:
        parser.error('--snapshot-stages requires --abba')
    return args


if __name__ == '__main__':
    args = parse_args()
    inputs = (args.root, dict(base=args.base, candidate=args.candidate), args.reader.resolve(), args.size)
    if args.abba:
        write_report(args.out, *analyze(*inputs, stages=args.selection_stages, snapshot=args.snapshot_stages,
                                          staged_trial=args.staged_workspace_trial, reuse_trial=args.reuse_workspace_trial))
        raise SystemExit(0)
    report = compare_builds(*inputs, staged_trial=args.staged_workspace_trial, reuse_trial=args.reuse_workspace_trial)
    with args.out.open('x') as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        print(file=stream)
    print(report['tasks'], report['evaluations'], report['throughput_delta_pct'])
