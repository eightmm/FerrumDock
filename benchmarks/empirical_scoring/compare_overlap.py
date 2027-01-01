"""Compare matched cold-process scale runs, never raw Parquet row order."""
import argparse
import json
from pathlib import Path
import subprocess

from verify_scale import STAGED_FLAG, check_oom_counters, check_warm_batch

from scale_wave import (OVERRIDES, check_switches, check_override_receipt, execution_flags, journal_check, require, sha, signature,
                        summarize, verify_readback)


def inspect(root, reader, size, overlap, *, override=None, width_series=False):
    plan = json.loads((root/'plan.json').read_text())
    multi = plan.get('multi', False)
    require(plan.get('override') == override and plan.get('width_series', False) is width_series,
            'wrong override cohort')
    expected = execution_flags(multi, not overlap, multi and overlap, override, width_series)
    require(plan['flags'] == expected and plan['reader'] == sha(reader), 'execution control drift')
    records = [json.loads(line) for line in (root/'verified.jsonl').read_text().splitlines()]
    require([r['name'] for r in records] == ['warm', *map(str, plan['sizes'])], 'partial run')
    rec, = [r for r in records if r['name'] == str(size)]
    source = root/f'{size}.json'
    dest = root/str(size)
    require(sha(source) == rec['manifest_sha256'], 'changed roster')
    tasks = json.loads(source.read_text())['tasks']
    ids = {t['task_id'] for t in tasks}
    require(len(ids) == size == rec['count'], 'wrong task count')
    batch = json.loads((dest/'batch_manifest.json').read_text())
    check_warm_batch(root, STAGED_FLAG in expected, record=records[0])
    check_oom_counters(batch, record=rec)
    cfg = batch['configuration']
    check_switches(batch, expected)
    if override:
        for name,(flag,_,_) in OVERRIDES.items():
            if flag in expected:
                check_override_receipt(cfg, {name:int(expected[expected.index(flag)+1])})
            elif name == 'streams' and width_series:
                check_override_receipt(cfg, {name:16})
    limit = int(expected[expected.index('--verify-overlap')+1]) if overlap else None
    require(cfg.get('verify_overlap') == limit and
            cfg.get('verify_overlap_receptors') == (4 if overlap and multi else None), 'wrong policy')
    require(summarize(batch, tasks) == rec['groups'], 'changed batch')
    require(journal_check(dest/'journal.jsonl', ids) == rec['peak_open'], 'credit drift')
    require(sha(dest/'results.parquet') == rec['result_sha256'] == batch['result_db_sha256'], 'DB drift')
    lines = subprocess.check_output([reader, str(size)], cwd=dest, text=True).splitlines()
    verify_readback(lines, batch)
    identity = {k: plan[k] for k in ('binary', 'source', 'reader', 'library')}
    with (dest/'journal.jsonl').open() as stream:
        kernel = json.loads(next(stream))['event']['kernel_sha256']
    require(kernel and rec.get('kernel', kernel) == kernel, 'kernel drift')
    identity.update(multi=multi, roster=rec['manifest_sha256'], ptx=kernel)
    measurement = {k: rec[k] for k in ('wall_ms', 'peak_rss_mib', 'peak_process_vram_mib',
                                       'first_visible_journal_commit_s', 'peak_open', 'throughput')}
    return identity, signature(lines, ids), measurement


def compare(inline, overlap):
    a, x, first = inline
    b, y, second = overlap
    require(a == b and x.keys() == y.keys() and x, 'unmatched runs')
    drift = [k for k in x if x[k] != y[k]]
    require(not drift, f'{len(drift)} tasks differ, first five: {drift[:5]}')
    for m in (first, second):
        require(m['wall_ms'] > 0 and m['throughput'] == len(x)*1000/m['wall_ms'], 'bad wall time')
    return dict(identity=a, tasks=len(x), evaluations=sum(v[-1]['total_evaluations'] for v in x.values()),
                inline=first, overlap=second, throughput_delta_pct=100*(first['wall_ms']/second['wall_ms']-1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('inline', 'overlap', 'reader', 'out'):
        p.add_argument(field, type=Path)
    p.add_argument('size', type=int)
    args = p.parse_args()
    report = compare(*(inspect(root, args.reader.resolve(), args.size, mode)
                       for mode, root in enumerate((args.inline, args.overlap))))
    with args.out.open('x') as f:
        json.dump(report, f, allow_nan=False, indent=2)
        print(file=f)
    print(report['tasks'], report['evaluations'], report['throughput_delta_pct'])
