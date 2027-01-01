"""Audit a single fixed-work CUDA soak. Not a per-wave lease/starvation certificate."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess

from recovery_wave import by_task
from verify_scale import check_oom_counters, check_warm_batch
from overlap_pairs import telemetry, validate_receipt
from scale_wave import execution_flags, journal_check, require, sha, soak_steps, summarize

# The sampler waits one second between samples and permits a ten-second
# nvidia-smi timeout. Allow scheduling slack, but not an unobserved interval.
MAX_MEMORY_GAP_S = 15


def progress_counts(lines, size):
    counts = []
    for line in lines:
        if line.startswith('progress '):
            match = re.match(r'progress (\d+)/(\d+) completed=(\d+) failed=0 reused=0 ', line)
            require(match is not None, 'bad progress or failure')
            done, total, ok = map(int, match.groups())
            require(total == size and done == ok and 0 <= done <= size and
                    (not counts or counts[-1] <= done), 'progress drift')
            counts.append(done)
    require(counts and counts[0] == 0 and counts[-1] == size, 'missing progress endpoints')
    return counts


def memory(rows, elapsed):
    require(math.isfinite(elapsed) and elapsed > 0, 'invalid duration')
    bins = [[] for _ in range(10)]
    previous = gap = 0
    last_valid = [0., 0.]
    for row in rows:
        t = float(row['elapsed_s'])
        require(previous < t <= elapsed + 1, 'bad sample time')
        gap, previous = max(gap, t-previous), t
        rss, vram = (int(row[k]) if row[k] else None for k in ('rss_kib', 'vram_mib'))
        require(all(x is None or x > 0 for x in (rss, vram)), 'invalid memory sample')
        for j, value in enumerate((rss, vram)):
            if value is not None:
                require(t - last_valid[j] <= MAX_MEMORY_GAP_S, 'process memory sample gap')
                last_valid[j] = t
        bins[min(9, int(10*t/elapsed))].append((rss, vram))
    require(all(elapsed - t <= MAX_MEMORY_GAP_S for t in last_valid), 'process memory sample gap at exit')
    windows = []
    for i, group in enumerate(bins):
        record = dict(decile=i+1, start_s=i*elapsed/10, end_s=(i+1)*elapsed/10, samples=len(group))
        for j, name in enumerate(('rss', 'vram')):
            values = [v[j]/(1024 if j == 0 else 1) for v in group if v[j] is not None]
            require(values, 'empty memory window')
            record[name+'_missing'] = len(group)-len(values)
            record[name+'_median_mib'] = median(values)
            record[name+'_max_mib'] = max(values)
        windows.append(record)
    return windows, max(gap, elapsed-previous)


def peak_rss(attempt, verified):
    peak = verified['peak_rss_mib']
    require(type(peak) in (int, float) and math.isfinite(peak) and peak > 0 and
            type(attempt.get('peak_rss_mib')) in (int, float) and
            peak == attempt['peak_rss_mib'], 'GNU time RSS receipt drift')
    return peak


def audit(root, proof):
    plan = json.loads((root/'plan.json').read_text())
    hours = plan['soak_hours']
    steps = soak_steps(hours)
    flags = execution_flags(True, False, True)
    flags[flags.index('--mc-steps')+1] = str(steps)
    flags.append('--progress')
    size = 100000
    require(plan['flags'] == flags and plan['sizes'] == [size], 'wrong soak configuration')
    attempts, records = ([json.loads(line) for line in (root/name).read_text().splitlines()]
                         for name in ('attempts.jsonl', 'verified.jsonl'))
    for group in (attempts, records):
        require([v['name'] for v in group] == ['warm', str(size)], 'unexpected attempts')
    require(all(v['returncode'] == 0 and v['status'] == 'ok' and v['cmd'][-len(flags):] == flags
                for v in attempts), 'failed or mismatched command')
    attempt, rec = attempts[-1], records[-1]
    elapsed = rec['wall_ms']/1000
    require(attempt['wall_ms'] == rec['wall_ms'] and elapsed >= 3600*hours, 'short run')
    identity = dict(binary=plan['binary'], library=plan['library'], ptx=rec['kernel'], roster=rec['manifest_sha256'])
    effort = validate_receipt(root, size, identity, json.loads(proof.read_text()))
    require(effort['mc_proposals_requested'] == size*1024*steps, 'wrong work')
    directory = root/str(size)
    manifest = root/f'{size}.json'
    require(sha(manifest) == identity['roster'], 'input drift')
    tasks = json.loads(manifest.read_text())['tasks']
    batch = json.loads((directory/'batch_manifest.json').read_text())
    check_warm_batch(root, False, record=records[0])
    check_oom_counters(batch, record=rec)
    # The summary publishes the entire recorded object, not just its OOM fields.
    require(json.dumps(batch['batches'], sort_keys=True, allow_nan=False) ==
            json.dumps(rec.get('batches'), sort_keys=True, allow_nan=False), 'batch telemetry drift')
    require(len(tasks) == size and summarize(batch, tasks) == rec['groups'] and
            batch['result_db_sha256'] == rec['result_sha256'] and batch['stage_timing_ms'] == rec['stages'] and
            batch['configuration'].get('verify_overlap_receptors') == 4 and
            batch['configuration'].get('verify_overlap') == 16, 'batch drift')
    require(journal_check(directory/'journal.jsonl', {t['task_id'] for t in tasks}) == rec['peak_open'],
            'credit drift')
    counts = progress_counts((root/attempt['stderr']).read_text().splitlines(), size)
    trace = root/'attempts'/f'0002-{size}.memory.tsv'
    with trace.open() as f:
        windows, gap = memory(csv.DictReader(f, delimiter='\t'), elapsed)
    require(sum(w['samples']-w['vram_missing'] for w in windows) == attempt['vram_samples'] and
            max(w['vram_max_mib'] for w in windows) == attempt['peak_process_vram_mib'] ==
            rec['peak_process_vram_mib'], 'VRAM trace drift')
    return windows, dict(hours_requested=hours, wall_s=elapsed, steps=steps, identity=identity, effort=effort,
        accounting=batch['accounting'], verification=batch['recovery_profile']['verify_inputs'],
        peak_open=rec['peak_open'], cache=rec['cache'], batches=rec['batches'], progress_reports=len(counts),
        gnu_time_peak_rss_mib=peak_rss(attempt, rec), max_sample_gap_s=gap, trace_sha256=sha(trace),
        proof_sha256=sha(proof), device=telemetry(root,size), lease_and_wait_qualified=False)


def matched_plans(base, candidate):
    require(base['binary'] != candidate['binary'], 'expected distinct builds')
    require({k: v for k, v in base.items() if k != 'binary'} ==
            {k: v for k, v in candidate.items() if k != 'binary'}, 'unmatched soak plans')


def compare_memory(base, proof, candidate, reader, windows, report):
    plans = [json.loads((folder/'plan.json').read_text()) for folder in (base, candidate)]
    matched_plans(*plans)
    require(sha(reader) == plans[0]['reader'], 'reader drift')
    prior, old = audit(base, proof)
    require(old['effort'] == report['effort'] and old['identity']['ptx'] == report['identity']['ptx'] and
            old['identity']['roster'] == report['identity']['roster'], 'work or input drift')
    size, = plans[0]['sizes']
    ids = {t['task_id'] for t in json.loads((base/f'{size}.json').read_text())['tasks']}
    def signatures(folder):
        return by_task(subprocess.check_output([reader, str(size)], cwd=folder/str(size)), ids)
    require(signatures(base) == signatures(candidate), 'per-task payload drift')
    return dict(base=old['identity']['binary'], base_proof=old['proof_sha256'], identical_per_id=True,
                delta_peak_rss_mib=report['gnu_time_peak_rss_mib'] - old['gnu_time_peak_rss_mib'],
                delta_decile_median_rss_mib=[b['rss_median_mib'] - a['rss_median_mib']
                                             for a, b in zip(prior, windows, strict=True)])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'proof', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--compare', type=Path, nargs=3, metavar=('BASE', 'BASE_PROOF', 'READER'))
    args = p.parse_args()
    windows, report = audit(args.root, args.proof)
    if args.compare:
        base, proof, reader = args.compare
        report['memory_comparison'] = compare_memory(base, proof, args.root, reader.resolve(), windows, report)
    args.out.mkdir()
    with (args.out/'windows.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(windows[0]))
        writer.writeheader()
        writer.writerows(windows)
    (args.out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report['wall_s'], report['progress_reports'], report['max_sample_gap_s'], report['device'])
