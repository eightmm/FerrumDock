"""Audit alternating same-build verification controls including across-pair drift."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median, variance

from compare_overlap import compare, inspect, require, sha
from cpu_cache_pairs import paired


def paired_metric(pairs, key):
    if key in ('first_visible_journal_commit_s', 'resident_no_pending_ms'):
        missing = {arm: sum(row[arm][key] is None for row in pairs) for arm in 'AB'}
        if any(missing.values()):
            # Do not silently drop a launch or impute a zero-duration interval.
            reason = ('first journal commit not observed before process exit'
                      if key == 'first_visible_journal_commit_s' else
                      'drain-to-resubmission interval not observed in stage profile')
            return dict(paired_delta_pct=None, ci95=None, missing=missing, reason=reason)
    if not any(r['A'][key] == 0 for r in pairs):
        return paired(pairs, key)
    return dict(paired_delta_pct=None, ci95=None, reason='zero baseline in at least one pair',
                medians={k: median(r[k][key] for r in pairs) for k in 'AB'},
                variance={k: variance(r[k][key] for r in pairs) for k in 'AB'})


def order(lines, arms=('inline', 'overlap')):
    actual = [line.split()[1:] for line in lines]
    expected = [[str(i), mode] for i in range(1, 11) for mode in
                (arms if i % 2 else arms[::-1])]
    require(actual == expected, 'wrong ABBA order or missing launches')


def validate_receipt(root, size, identity, proof, *, staged=False):
    require(proof.get('expect_staged_opt00_workspace', False) is staged,
            'wrong staged workspace receipt')
    require(proof['source_verified'] and proof['multi'] and
            proof['plan_sha256'] == sha(root/'plan.json') and
            proof['records_sha256'] == sha(root/'verified.jsonl') and
            all(proof[k] == identity[k] for k in ('binary', 'ptx', 'library')), 'stale verifier receipt')
    report, = proof['reports']
    # Old receipts may omit the bindings. A verified warm archive must not
    # silently become a legacy measured-only run if warm/ disappears.
    if 'warm_batch_verified' in proof or 'warm_batch_sha256' in proof:
        warm = root/'warm'/'batch_manifest.json'
        verified = proof.get('warm_batch_verified')
        require((verified is True and warm.is_file() and proof.get('warm_batch_sha256') == sha(warm)) or
                (verified is False and not staged and 'warm_batch_sha256' in proof and
                 proof['warm_batch_sha256'] is None and not warm.parent.exists()),
                'missing or changed warm batch receipt')
    if 'batch_sha256' in report:
        measured = root/str(size)/'batch_manifest.json'
        require(measured.is_file() and report['batch_sha256'] == sha(measured),
                'missing or changed measured batch receipt')
    # Historical reports predate explicit recovery opt-in. A present flag
    # must be a literal false, and no reported recovery can qualify as fresh.
    for source in (proof, report):
        require(source.get('oom_recovery_allowed', False) is False,
                'OOM recovery proof cannot qualify a fresh comparison')
    for field in ('workspace_oom_splits', 'workspace_oom_exact_retries', 'grid_oom_exact_retries'):
        count = report.get(field, 0)
        require(type(count) is int and count == 0, f'nonzero or invalid OOM counter: {field}')
    require(report['roster'] == identity['roster'] and report['n'] == size and
            report['receptor_count'] == 4 and report['sha256'] == sha(root/str(size)/'results.parquet'),
            'wrong result receipt')
    return report['effort']


def telemetry(path, size):
    with (path/f'{size}.gpu.csv').open() as stream:
        samples = list(csv.reader(stream))[1:]
    require(samples and all(len(s) == 6 for s in samples), 'missing GPU telemetry')
    values = {key: median(float(s[col]) for s in samples) for col, key in enumerate(
        ('sm_mhz', 'power_w', 'temperature_c', 'utilization_pct', 'device_used_mib'), 1)}
    return dict(samples=len(samples), **values)


def analyze(root, reader, size):
    order((root/'order.log').read_text().splitlines())
    reference = None
    pairs, metrics = [], []
    for i in range(1, 11):
        runs = []
        for mode in ('inline', 'overlap'):
            path = root/f'{i}-{mode}'
            run = inspect(path, reader, size, mode == 'overlap')
            proof = json.loads((root/f'{i}-{mode}.json').read_text())
            effort = validate_receipt(path, size, run[0], proof)
            science = (run[0], run[1], effort)
            if reference is None:
                reference = science
            require(reference == science, f'{i} {mode}: across-launch scientific drift')
            metrics.append(dict(pair=i, policy=mode, **run[2], **telemetry(path, size)))
            runs.append(run)
        result = compare(*runs)
        require(result == json.loads((root/f'pair-{i}.json').read_text()), 'pair replay drift')
        pairs.append(dict(A=result['inline'], B=result['overlap']))
    stats = {k: paired_metric(pairs, k) for k in ('throughput', 'wall_ms', 'peak_rss_mib',
                                           'peak_process_vram_mib', 'first_visible_journal_commit_s')}
    return metrics, dict(identity=reference[0], effort_per_launch=reference[2], tasks=size,
                         launches=len(metrics), baseline='inline', candidate='overlap',
                         wins=sum(r['B']['wall_ms'] < r['A']['wall_ms'] for r in pairs), stats=stats)


def write_report(out, rows, summary):
    out.mkdir()
    with (out/'launches.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'summary.json').write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n')
    print(summary['wins'], summary['stats'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'reader', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--size', type=int, default=1000)
    args = parser.parse_args()
    write_report(args.out, *analyze(args.root, args.reader.resolve(), args.size))
