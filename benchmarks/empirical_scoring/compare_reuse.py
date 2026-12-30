"""Compare two explicit binaries under the same multi-receptor overlap policy."""
import argparse
import json
import math
from pathlib import Path
import statistics

from compare_overlap import compare, inspect, require, sha
from overlap_pairs import order, telemetry, validate_receipt, write_report
from cpu_cache_pairs import paired


def compare_builds(root, binaries, reader, size, *, reference=None):
    hashes = {key: sha(path) for key, path in binaries.items()}
    require(set(hashes) == {'base', 'candidate'} and len(set(hashes.values())) == 2,
            'two distinct builds required')
    results = {}
    expected = None
    for key in ('base', 'candidate'):
        folder = root/key
        identity, signatures, measures = inspect(folder, reader, size, True)
        require(identity['binary'] == hashes[key] and identity['multi'], 'wrong executable or policy')
        proof = json.loads((root/(key+'.json')).read_text())
        effort = validate_receipt(folder, size, identity, proof)
        plan = json.loads((folder/'plan.json').read_text())
        common = (effort, plan['inputs'], plan['script'], plan['flags'], proof['verifier'])
        if expected is None:
            expected = common
        require(expected == common, 'effort, input or runner drift')
        # The executable is the sole allowed difference and both digests are
        # recorded separately. Never loosen the ordinary same-build guard.
        identity.pop('binary')
        if reference is not None:
            science = (identity, signatures, common, hashes)
            require(reference.setdefault('science', science) == science, 'across-launch scientific drift')
        batch = json.loads((folder/str(size)/'batch_manifest.json').read_text())
        measures['prepare_ms_total'] = batch['stage_timing_ms']['prepare_ms_total']
        results[key] = identity, signatures, measures
    result = compare(results['base'], results['candidate'])
    result['base'] = result.pop('inline')
    result['candidate'] = result.pop('overlap')
    result['builds'] = hashes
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


def analyze(root, binaries, reader, size, *, stages=False, snapshot=False):
    arms = ('base', 'candidate')
    order((root/'order.log').read_text().splitlines(), arms)
    reference, rows, pairs = {}, [], []
    for i in range(1, 11):
        folder = root/str(i)
        report = compare_builds(folder, binaries, reader, size, reference=reference)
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
                      wins=sum(r['B']['wall_ms'] < r['A']['wall_ms'] for r in pairs))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('root', 'base', 'candidate', 'reader', 'out'):
        parser.add_argument(field, type=Path)
    parser.add_argument('size', type=int)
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
        write_report(args.out, *analyze(*inputs, stages=args.selection_stages, snapshot=args.snapshot_stages))
        raise SystemExit(0)
    report = compare_builds(*inputs)
    with args.out.open('x') as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        print(file=stream)
    print(report['tasks'], report['evaluations'], report['throughput_delta_pct'])
