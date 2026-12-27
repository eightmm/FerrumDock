"""Re-verify one saved strict_panel run against its frozen PB139 baseline. Read-only; runs no search.

"Before" is the historical native report frozen in plan.json; "after" is recomputed from the saved
stdout of each attempt. The run's prepared inputs and wheel references must still be present.
Exit 0: all attempts verified, no previously matched target lost (other targets may still mismatch).
Exit 1: failed, missing or unverifiable attempts, or an unusable run. Exit 3: previously matched losses.
"""
import argparse
import json
import math
from pathlib import Path
import re

from strict_panel import COUNTERS, FLAGS, LIMIT, check_inputs, compare_files, digest, require

# targets, stock_modes, rust_modes, matching_ranks, all_match: the baseline strict_panel.freeze enforces
BASELINE = (139, 1250, 1249, 801, 89)
TOTALS = ('stock_modes', 'rust_modes', 'matching_ranks', 'all_match')
INVALID = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError)


def verify(run, target, source, rec):
    """Return the recomputed report and unchanged-bytes flag, never trusting recorded metrics."""
    require(rec['status'] == 'completed', f'recorded failure: {rec.get("error")}')
    folder, ref = Path(source['directory']), Path(source['reference'])
    require('error' not in rec and rec['returncode'] == 0 and folder.name == target
            and rec['cmd'][1:] == [str(folder), *FLAGS], 'inconsistent attempt receipt')
    check_inputs(folder, source['inputs'])
    require(digest(ref) == source['wheel_sha'], 'wheel drift')
    stdout = run/f'{target}.stdout'
    sha = digest(stdout)
    require(sha == rec['sha'], 'stdout drift')
    timing = re.fullmatch(r'timing setup_s=(\S+) dock_and_output_s=(\S+)\n',
                          (run/f'{target}.stderr').read_text())
    require(timing and all(math.isfinite(float(v)) and float(v) >= 0 for v in timing.groups()),
            'missing timing or unexpected stderr')
    report = json.loads(json.dumps(compare_files(stdout.read_text(), folder, ref)))
    same = sha == source['previous_sha']
    require({k: rec[k] for k in report} == report and rec['same_as_previous'] is same,
            'recorded comparison drift')
    return report, same


def aggregate(run):
    plan = json.loads((run/'plan.json').read_text())
    targets = plan['targets']
    require(plan['flags'] == FLAGS and plan['tolerance'] == LIMIT and plan['binary'],
            'not a strict full search run')
    require(all(re.fullmatch(r'[A-Za-z0-9_-]+', t) for t in targets)
            and (len(targets), *(sum(s['previous'][k] for s in targets.values()) for k in TOTALS))
            == BASELINE, 'baseline changed')

    text = (run/'attempts.jsonl').read_text()
    require(text.endswith('\n'), 'truncated attempts')
    records = {}
    for line in text.splitlines():
        rec = json.loads(line)
        target = rec['target']
        require(target in targets and target not in records, f'unknown or repeated attempt: {target}')
        require(rec['previous'] == targets[target]['previous']['all_match'], f'baseline flag drift: {target}')
        records[target] = rec

    verified, failures, unchanged = {}, {}, 0
    for target, source in targets.items():
        if target not in records:
            failures[target] = 'missing attempt'
            continue
        try:
            verified[target], same = verify(run, target, source, records[target])
            unchanged += same
        except INVALID as exc:
            failures[target] = str(exc)

    # summary.json is written last; its absence means the run did not finish.
    summary = run/'summary.json'
    complete = summary.is_file()
    if complete:
        rows = records.values()
        require(json.loads(summary.read_text()) == dict(
            planned=BASELINE[0], completed=sum(r['status'] == 'completed' for r in rows),
            matched=sum(r.get('all_match', 0) for r in rows),
            same_as_previous=sum(r.get('same_as_previous', False) for r in rows),
            regressions=[r['target'] for r in rows if r['previous'] and not r.get('all_match')]),
            'summary drift')

    # Totals cover the same verified targets on both sides, so failures cannot look like saved effort.
    before = {t: targets[t]['previous'] for t in verified}
    matched = {t for t, r in verified.items() if r['all_match']}
    previously = {t for t, s in targets.items() if s['previous']['all_match']}

    def totals(reports):
        return {**{k: sum(r[k] for r in reports.values()) for k in TOTALS},
                'finalization_total': sum(r['finalization_total'] for r in reports.values()),
                'work': {k: sum(r['work'][k] for r in reports.values()) for k in COUNTERS}}

    return dict(planned=len(targets), attempted=len(records), verified=len(verified), run_complete=complete,
                before=totals(before), after=totals(verified), lost=sorted(previously - matched),
                gained=sorted(matched - previously), unchanged_bytes=unchanged,
                changed_bytes=len(verified) - unchanged, failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='strict_panel output directory from a --binary run')
    run = parser.parse_args().run
    try:
        report = aggregate(run)
    except INVALID as exc:
        print(json.dumps(dict(error=f'{type(exc).__name__}: {exc}')))
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if report['failures'] or not report['run_complete'] else 3 if report['lost'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
