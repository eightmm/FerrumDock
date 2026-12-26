"""Linux NVIDIA screen pilot. Run under the GPU benchmark lock on prepared data.

The device budget is a ceiling, not a reservation. Peak process memory is a
sampled lower bound; pending chunks measure submissions, not SM concurrency.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time
import tempfile


def screen(args, tasks, source, rep, width, window, budget, *, expected_ptx=None):
    stem = args.out / f'{rep}-{width}-{window}-{budget}'
    cmd = [args.binary, 'screen', '--manifest', source, '--out-dir', stem,
           '--backend', 'cuda', '--device-ordinal', '0', '--scoring', 'vina',
           '--optimizer', 'opt00', '--resident-mc', '--search-strategy', 'mc',
           '--ordered-pair-gradients', '--seed', '42', '--num-modes', '9',
           '--mc-steps', '15', '--exhaustiveness', '1024', '--local-evals', '128',
           '--profile-stages', '--output-worker', '--max-inflight', str(window),
           '--resident-streams', str(width), '--device-budget-mib', str(budget)]
    # Do not persist unrelated GPU processes' PIDs or memory observations.
    with tempfile.TemporaryFile(mode='w+t') as raw, subprocess.Popen([
                           'stdbuf', '-oL', 'nvidia-smi', '--query-compute-apps=pid,used_memory',
                           '--format=csv,noheader,nounits', '-lms', '100'],
                          stdout=raw, text=True) as monitor:
        try:
            with stem.with_suffix('.log').open('xb') as log:
                start = time.monotonic()
                with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as job:
                    try:
                        code = job.wait(timeout=240)
                    except subprocess.TimeoutExpired:
                        job.kill()
                        job.wait()
                        raise
                wall = time.monotonic() - start
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
            raw.seek(0)
            trace = raw.read()
    samples = [int(mib) for row in csv.reader(trace.splitlines()) if len(row) == 2
               for pid, mib in [row] if pid.strip() == str(job.pid) and mib.strip().isdigit()]
    if code or not samples:
        raise RuntimeError(f'{stem}: screen exit={code}, process VRAM samples={len(samples)}')
    m = json.loads((stem / 'batch_manifest.json').read_text())
    a, b = m['accounting'], m['batches']
    if not (a['pipeline_drained'] and a['credits_released'] and a['completed'] == len(tasks)
            and m['configuration']['resident_stream_limit'] == width
            and 0 < b['peak_pending_chunks'] <= width
            and 0 < b['peak_estimated_workspace_bytes'] <= budget * 2**20):
        raise ValueError(f'{stem}: invalid pipeline receipt')
    digest = hashlib.sha256()
    for task, result in zip(tasks, m['tasks'], strict=True):
        tid = task['task_id']
        if result['task_id'] != tid or not result['evaluations_complete'] or result['status'] != 'completed':
            raise ValueError(f'{stem}: incomplete task {tid}')
        folder = stem / 'tasks' / tid
        receipt = json.loads((folder / 'manifest.json').read_text())
        cfg = receipt['configuration']
        if (cfg['seed'], cfg['exhaustiveness'], cfg['mc_steps_per_chain'], cfg['local_max_evaluations'],
                cfg['cuda_mapping']) != (42, 1024, 15, 128, 'ordered-pair-warp4-per-chain'):
            raise ValueError(f'{tid}: budget drift')
        ptx = receipt['cuda_execution']['ptx_sha256']
        if expected_ptx is not None and ptx != expected_ptx:
            raise ValueError(f'{tid}: unexpected PTX identity')
        # Across kernel variants validate each identity separately, then compare work and poses.
        digest.update(json.dumps([tid, receipt['effort'], ptx if expected_ptx is None else None,
                                  hashlib.sha256((folder/'poses.pdbqt').read_bytes()).hexdigest()],
                                 sort_keys=True).encode())
    return dict(rep=rep, streams=width, window=window, budget_mib=budget, tasks=len(tasks),
                pending=b['peak_pending_chunks'], waves=b['packed_launches'],
                workspace_mib=b['peak_estimated_workspace_bytes']/2**20,
                process_peak_mib=max(samples), samples=len(samples),
                host_charge_mib=m['managed_host_charge_peak_bytes']/2**20,
                wall=wall, rate=len(tasks)/wall, evaluations=m['stage_timing_ms']['total_evaluations'],
                digest=digest.hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('binary','manifest','out'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--count', type=int, default=256)
    p.add_argument('--pairs', type=int, default=2)
    args = p.parse_args()
    data = json.loads(args.manifest.read_text())
    tasks = data['tasks'][:args.count]
    if args.pairs < 1 or args.count < 128 or len({x['task_id'] for x in tasks}) != args.count:
        p.error('need distinct tasks and at least one timed repeat')
    if any(not Path(t[k]).is_absolute() for t in tasks for k in ('ligand','receptor','box_json')):
        p.error('use absolute manifest paths')
    args.out.mkdir(parents=True)
    source = args.out/'manifest.json'
    source.write_text(json.dumps(dict(data,tasks=tasks)))
    arms = [(16,16,4096), (32,32,8192), (64,64,16384), (128,128,24576), (16,128,24576)]
    writer = None
    with (args.out/'times.csv').open('x', newline='') as f:
        for rep in range(args.pairs+1):
            for arm in (arms if rep%2 == 0 else arms[::-1]):
                row = screen(args,tasks,source,rep,*arm)
                if writer is None:
                    writer = csv.DictWriter(f,row.keys())
                    writer.writeheader()
                    baseline = row['digest']
                writer.writerow(row)
                f.flush()
                print(row,flush=True)
                if baseline != row['digest']:
                    raise ValueError('pose, work, task order or PTX mismatch')


if __name__ == '__main__':
    main()
