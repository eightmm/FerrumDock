"""Independently stream-check every embedded result and build receipt using PyArrow."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import digest, atomic_json
from run_throughput_bench import require


def validate(row, task, binary, kernel):
    key = row['task_id']
    m = json.loads(row['manifest_json'])
    c, e, build = m['configuration'], m['effort'], m['build']
    require(row['status'] == m['status'] == 'completed' and m['exit_code'] == 0 and
            not row['failure_kind'] and math.isfinite(row['best_score']), f'{key}: task status')
    require(c['seed'] == task['seed'] and c['backend'] == 'cuda' and
            m['cuda_execution']['ptx_sha256'] == kernel and build['executable_sha256'] == binary,
            f'{key}: execution identity')
    require((c['exhaustiveness'], c['mc_steps_per_chain'], c['local_max_evaluations']) == (1024, 15, 128)
            and e['chains_requested'] == 1024 and e['mc_proposals_requested'] == 15360
            and e['num_modes_requested'] == 9 and e['num_modes_written'] == row['modes_written'] == 3
            and row['total_evaluations'] == e['total_evaluations'] > 0, f'{key}: budget mismatch')
    require(len(m['artifacts']) == 3, f'{key}: artifact count')
    files = {a['path']: a for a in m['artifacts']}
    for name in ('poses.sdf', 'poses.pdbqt', 'scores.tsv'):
        value = row[name.replace('.', '_')]
        data = value.encode() if isinstance(value, str) else value
        require(len(data) == files[name]['bytes'] and hashlib.sha256(data).hexdigest() == files[name]['sha256'],
                f'{key}: corrupt {name}')
    scores = list(csv.DictReader(row['scores_tsv'].splitlines(), delimiter='\t'))
    require(len(scores) == len(m['poses']) == 3 and len({p['candidate_id'] for p in m['poses']}) == 3,
            f'{key}: rank count')
    for i, (score, pose) in enumerate(zip(scores, m['poses'], strict=True), 1):
        require(int(score['rank']) == pose['rank'] == i and
                all(int(score[k]) == pose[k] for k in ('candidate_id', 'chain_id', 'proposal_index')) and
                float(score['reported_score']) == pose['reported_score'], f'{key}: mismatched mode {i}')
    require(abs(row['best_score'] - m['poses'][0]['reported_score']) <= 5.001e-7, f'{key}: rank one score')
    return e, build['source_revision'], build['source_dirty']


def verify(root, size, binary, kernel):
    import pyarrow.parquet as pq
    tasks = json.loads((root/f'{size}.json').read_text())['tasks']
    by_id = {t['task_id']: t for t in tasks}
    require(len(by_id) == len(tasks) == size and len({t['ligand_row'] for t in tasks}) == size, 'bad roster')
    directory = root/str(size)
    batch = json.loads((directory/'batch_manifest.json').read_text())
    require([r['task_id'] for r in batch['tasks']] == list(by_id), 'batch output order mismatch')
    path = directory/'results.parquet'
    require(digest(path) == batch['result_db_sha256'], 'bad Parquet digest')
    file = pq.ParquetFile(path)
    require(file.metadata.num_rows == size, 'Parquet count')
    builds, effort = set(), Counter()
    for block in file.iter_batches(batch_size=128):
        block.validate(full=True)
        for row in block.to_pylist():
            task = by_id.pop(row['task_id'])
            e, revision, dirty = validate(row, task, binary, kernel)
            builds.add((revision, dirty))
            effort.update(e)
    require(not by_id and len(builds) == 1 and effort['total_evaluations'] ==
            batch['stage_timing_ms']['total_evaluations'], 'missing records or mixed builds')
    return dict(n=size, row_groups=file.metadata.num_row_groups, effort=dict(effort),
                build=builds.pop(), sha256=batch['result_db_sha256'])


def main():
    import pyarrow
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--ptx', type=Path, required=True)
    args = p.parse_args()
    require(not args.out.exists(), 'provide a new output file')
    plan = json.loads((args.root/'plan.json').read_text())
    kernel = digest(args.ptx)
    reports = []
    for size in plan['sizes']:
        rec = verify(args.root, size, plan['binary'], kernel)
        print(size, rec['build'], rec['effort']['total_evaluations'], flush=True)
        reports.append(rec)
    atomic_json(args.out, dict(pyarrow=pyarrow.__version__, binary=plan['binary'], ptx=kernel, reports=reports))


if __name__ == '__main__':
    main()
