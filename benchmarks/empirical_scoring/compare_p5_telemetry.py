"""Require exact P5/P5b scientific continuity across the termination telemetry change."""
import argparse
import csv
from pathlib import Path

from replay_wave import atomic_json, check, digest, load, reduce_run

TIMES = {'wall_s', 'total_ms', 'search_ms', 'refine_ms', 'multiconf_init_ms'}
ADDED = {'search_termination', 'unused_search_evals', 'unused_audit_evals',
         'truncated_solves', 'failed_solves'}


def compare_row(old, new):
    check(not ADDED.intersection(old) and new.keys() == old.keys() | ADDED, 'unexpected schema change')
    check(old['command'][1:] == new['command'][1:], 'changed input or arguments')
    for field in old.keys() - TIMES - {'command'}:
        check(type(old[field]) is type(new[field]) and old[field] == new[field], f'changed {field}')


def read_run(root, binary):
    plan = load((root/'plan.json').read_text())
    check(plan['binary'] == digest(binary), 'binary digest mismatch')
    records, cells, issues, _ = reduce_run(root)
    check(all(x['status'] == 'no_valid_pose' for x in issues), 'incomplete attempts')
    rows = {}
    for line in (root/'attempts.jsonl').read_text().splitlines():
        r = load(line)
        key = (r['target'], r['seed'], r['arm'])
        check(key not in rows and r['command'][0] == str(binary.resolve()), 'duplicate or wrong command')
        rows[key] = r
    check(len(rows) == len(records), 'replay size mismatch')
    return plan, rows, cells


def compare(old_root, new_root, old_binary, new_binary, out):
    a, old, _ = read_run(old_root, old_binary)
    b, new, cells = read_run(new_root, new_binary)
    check(a.keys() == b.keys() and all(a[k] == b[k] for k in a.keys() - {'workers', 'binary'}),
          'plan drift')
    check(old.keys() == new.keys(), 'roster mismatch')
    rows = []
    for key in sorted(old):
        try:
            compare_row(old[key], new[key])
        except ValueError as exc:
            raise ValueError(f'{key}: {exc}') from exc
        rows.append({k: v for k, v in new[key].items() if k not in TIMES and k != 'command'})
    counts = ('total_evals', 'failed_solves', 'truncated_solves', 'unused_search_evals', 'unused_audit_evals')
    for cell in cells:
        del cell['median_wall_s']
        group = [r for r in rows if r['arm'] == cell['arm']]
        cell.update({k: sum(r[k] for r in group) for k in counts})
        cell['exhausted'] = sum(r['search_termination'] == 'search_budget_exhausted' for r in group)
    out.mkdir()
    for name, data in [('matched', rows), ('arms', cells)]:
        with (out/f'{name}.csv').open('x') as stream:
            # S00 has no refinement or final verification counters.
            fields = dict.fromkeys(k for row in data for k in row)
            writer = csv.DictWriter(stream, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(data)
    atomic_json(out/'summary.json', dict(attempts=len(rows), old_binary=a['binary'], new_binary=b['binary'],
                old_attempts=digest(old_root/'attempts.jsonl'), new_attempts=digest(new_root/'attempts.jsonl'),
                old_plan=digest(old_root/'plan.json'), new_plan=digest(new_root/'plan.json'),
                matched=digest(out/'matched.csv'), arms=digest(out/'arms.csv'),
                totals={k: sum(r[k] for r in rows) for k in counts}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('old_root', 'new_root', 'old_binary', 'new_binary', 'out'):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
