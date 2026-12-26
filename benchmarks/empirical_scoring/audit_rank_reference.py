"""Read-only audit of sealed PB2 scores. No rescoring or pose selection."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def check_scores(data, expected):
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8')), delimiter='\t'))
    if not rows or len(rows) != expected:
        raise ValueError('missing score rows')
    for rank, row in enumerate(rows, 1):
        if int(row['rank']) != rank or not all(math.isfinite(float(row[k])) for k in (
                'intramolecular', 'intramolecular_reference', 'reported_score')):
            raise ValueError('invalid rank or nonfinite score')
    # Compare at published precision only; do not reconstruct full precision scores.
    refs = {float(r['intramolecular_reference']) for r in rows}
    return refs != {float(rows[0]['intramolecular'])}, len(refs) > 1


def audit(records):
    groups = defaultdict(dict)
    for row in records:
        key = row['target_id'], row['seed']
        arm = row['arm']
        if key in groups[arm]:
            raise ValueError(f'duplicate trial: {arm} {key}')
        groups[arm][key] = row
    base = groups['G0_deep_default']
    if not base:
        raise ValueError('missing reference arm')
    for arm, trials in sorted(groups.items()):
        if trials.keys() != base.keys():
            raise ValueError(f'unpaired arm: {arm}')
        counts = Counter()
        for key, row in trials.items():
            if row['status'] != 'ok':
                counts['failed'] += 1
                continue
            data = (Path(row['task_dir']) / 'scores.tsv').read_bytes()
            if hashlib.sha256(data).hexdigest() != row['scores_tsv_sha256']:
                raise ValueError(f'scores hash mismatch: {arm} {key}')
            stale, mixed = check_scores(data, row['modes_written'])
            counts['stale_reference'] += stale
            counts['multiple_references'] += mixed
            counts['different_evals_vs_G0'] += row['total_evaluations'] != base[key]['total_evaluations']
            counts['uninitialized'] += row['chains_requested'] - row['chains_completed']
            if not row['ligand_identity_match']:
                counts['unmatched_identity'] += 1
            elif row['sym_first_hit'] == 0:
                counts['no_top9_hit'] += 1
            elif row['sym_first_hit'] > 1:
                counts['hit_only_below_rank1'] += 1
            elif not row['top1_joint_hit']:
                counts['rank1_hit_not_pb_valid'] += 1
            else:
                counts['joint1'] += 1
        fields = ('failed', 'stale_reference', 'multiple_references', 'different_evals_vs_G0',
                  'uninitialized', 'unmatched_identity', 'no_top9_hit', 'hit_only_below_rank1',
                  'rank1_hit_not_pb_valid', 'joint1')
        yield dict(arm=arm, tasks=len(trials), **{k: counts[k] for k in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rows', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    results = list(audit(json.loads(args.rows.read_text())))
    with args.output.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    main()
