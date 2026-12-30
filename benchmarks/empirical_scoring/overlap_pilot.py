"""Audit a four-launch verification-depth pilot. Not a scale qualification."""
import argparse
import csv
import json
import math
from pathlib import Path

from compare_overlap import compare, inspect, require
from compare_reuse import selection_stages
from overlap_pairs import telemetry, validate_receipt


def stages(batch, size):
    wait = batch['recovery_profile']['verify_overlap_wait']
    require(type(wait['count']) is int and wait['count'] == size and
            type(wait['ms']) in (float, int) and math.isfinite(wait['ms']) and wait['ms'] >= 0,
            'invalid verification wait')
    result = selection_stages(batch)
    profile = batch['stage_profile_ms']
    nested = ('resident_stream_sync', 'resident_snapshot_decode')
    if any(k in profile for k in nested):
        require(all(type(profile.get(k)) in (float, int) and math.isfinite(profile[k]) and
                    profile[k] >= 0 for k in nested), 'invalid snapshot breakdown')
        # Each manifest duration is independently rounded to micro-millisecond precision.
        require(sum(profile[k] for k in nested) <= profile['resident_wait_snapshot'] + 0.000002,
                'snapshot subintervals exceed enclosing wait')
        result.update({k+'_ms': profile[k] for k in nested})
    return dict(result, verify_wait_ms=wait['ms'], peak_pending=batch['batches']['peak_pending_chunks'],
                launches=batch['batches']['packed_launches'])


def analyze(root, reader, size, depth):
    require(type(depth) is int and 0 < depth < 32 and depth != 16, 'expected a non-control depth')
    reference = None
    rows = []
    for i, arm in enumerate('ABBA'):
        path = root/f'{i}-{arm}'
        override = None if arm == 'A' else {'verify_overlap': depth}
        run = inspect(path, reader, size, True, override=override)
        plan = json.loads((path/'plan.json').read_text())
        proof = json.loads(path.with_suffix('.json').read_text())
        effort = validate_receipt(path, size, run[0], proof)
        require(plan['multi'] is True and plan['sizes'] == [size] and not plan['soak_hours'],
                'expected a single four-receptor pilot')
        batch = json.loads((path/str(size)/'batch_manifest.json').read_text())
        timing = stages(batch, size)
        common = (plan['inputs'], plan['script'], proof['verifier'], effort, set(timing))
        if reference is None:
            reference = run, common
        require(reference[1] == common, 'input, runner, effort or stage drift')
        result = compare(reference[0], run)
        require(result['evaluations'] == effort['total_evaluations'], 'effort receipt drift')
        rows.append(dict(index=i, arm=arm, depth=16 if arm == 'A' else depth, tasks=size,
                         evaluations=result['evaluations'], ms_per_task=run[2]['wall_ms']/size,
                         **run[2], **timing, **telemetry(path, size)))
    rates = {arm: 2000*size/sum(r['wall_ms'] for r in rows if r['arm'] == arm) for arm in 'AB'}
    return rows, dict(pilot_only=True, identity=reference[0][0], effort_per_launch=effort,
                      pooled_tasks_s=rates, throughput_delta_pct=100*(rates['B']/rates['A']-1),
                      paired_delta_pct=[100*(rows[a]['wall_ms']/rows[b]['wall_ms']-1)
                                        for a, b in ((0, 1), (3, 2))])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'reader', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--depth', type=int, default=8)
    args = parser.parse_args()
    rows, summary = analyze(args.root, args.reader.resolve(), args.size, args.depth)
    text = json.dumps(summary, allow_nan=False, indent=2)
    args.out.mkdir()
    with (args.out/'launches.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out/'summary.json').write_text(text+'\n')
    print(summary['pooled_tasks_s'], summary['paired_delta_pct'])
