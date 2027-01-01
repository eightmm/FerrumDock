"""Exercise real process interruption, recovery and rejection on private packed inputs."""
from pathlib import Path
import argparse
import collections
import json
import math
import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import digest, atomic_json
from run_throughput_bench import require, REPO


REQUEST_MISMATCH = 'screen resume request or shard digest mismatch'
FINAL_FILES = ('journal.jsonl', 'results.parquet', 'batch_summary.tsv', 'batch_manifest.json')
WAVE_HISTORY_LIMIT = 512
DRAIN_KEYS = frozenset({'unfinished', 'running_batches', 'occupied_slots', 'grid_pins', 'pending_loads', 'work_bytes'})
WAVE_INT_KEYS = frozenset({
    'terminal', 'unfinished', 'ready', 'grid_charge_bytes', 'idle_workspace_charge_bytes',
    'running_batches', 'occupied_slots', 'grid_pins', 'pending_loads', 'work_bytes',
    'host_items', 'host_bytes', 'staging_bytes', 'output_items', 'output_bytes', 'ready_wait_attempts',
})
WAVE_SAMPLE_KEYS = WAVE_INT_KEYS | {'phase', 'device_ordinal', 'owner_elapsed_ms', 'max_ready_wait_ms_so_far'}
WAVE_EXIT_ZERO_KEYS = DRAIN_KEYS | {
    'ready', 'idle_workspace_charge_bytes', 'host_items', 'host_bytes',
    'staging_bytes', 'output_items', 'output_bytes',
}


CUDA_FLAGS = ('--backend cuda --scoring vina --optimizer opt00 --search-strategy mc --seed 42 --num-modes 9 '
              '--profile-stages --output-worker --max-inflight 32 --result-db --store-modes 3 --resume '
              '--device-ordinal 0 --resident-mc --ordered-pair-gradients --mc-steps 15 --exhaustiveness 1024 '
              '--local-evals 128 --resident-streams 32 --device-budget-mib 8192 --verify-overlap 16').split()


def assign_receptors(tasks, fixtures=REPO/'fixtures/pdb_complexes'):
    names = ('3ptb', '10gs', '1stp', '1hsg')
    for i, task in enumerate(tasks):
        root = fixtures/names[i % len(names)]
        task.update(receptor=str(root/'receptor.fdmol'), box_json=str(root/'box.json'))


def private_receptors(tasks, root):
    require(len(tasks) >= 4, 'need four tasks for cyclic recovery')
    assign_receptors(tasks, root)
    for folder in {Path(t['receptor']).parent for t in tasks}:
        folder.mkdir(parents=True)
        for name in ('receptor.fdmol', 'receptor.pdbqt', 'box.json'):
            shutil.copyfile(REPO/'fixtures/pdb_complexes'/folder.name/name, folder/name)


def _is_uint(value):
    return type(value) is int and value >= 0


def _is_pos_int(value):
    return type(value) is int and value > 0


def _is_nonneg_num(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_wave_history(m, count, *, min_live_samples=0):
    require(isinstance(m, dict) and _is_pos_int(count) and _is_uint(min_live_samples),
            'invalid manifest or task count')
    cfg = m.get('configuration')
    require(isinstance(cfg, dict), 'missing configuration')
    backend, routing = cfg.get('backend'), cfg.get('routing')
    devices, ordinals = cfg.get('devices'), cfg.get('device_ordinals')
    if backend == 'cpu':
        require(routing == 'cpu' and type(devices) is int and devices == 0 and ordinals == [],
                'wave history validator requires single-owner cpu configuration')
        expected_device = None
    elif backend == 'cuda':
        require(routing == 'single-device' and type(devices) is int and devices == 1
                and isinstance(ordinals, list) and len(ordinals) == 1 and _is_uint(ordinals[0]),
                'wave history validator requires single-owner cuda configuration')
        expected_device = ordinals[0]
    else:
        raise ValueError('unsupported backend for wave history')

    max_inflight = cfg.get('max_inflight')
    host_budget = cfg.get('host_budget_bytes')
    device_budget = cfg.get('device_budget_bytes')
    grid_cache_entries = cfg.get('grid_cache_entries')
    resident_mc = cfg.get('resident_mc')
    ragged_mc = cfg.get('ragged_mc')
    reuse_workspaces = cfg.get('reuse_workspaces')
    dynamic_slots = cfg.get('dynamic_slots')
    require(_is_pos_int(max_inflight) and _is_pos_int(host_budget) and _is_pos_int(device_budget)
            and _is_pos_int(grid_cache_entries)
            and all(type(flag) is bool for flag in (resident_mc, ragged_mc, reuse_workspaces, dynamic_slots)),
            'missing or invalid configuration bounds')
    if 'max_inflight_per_device' in cfg:
        require(type(cfg['max_inflight_per_device']) is int and cfg['max_inflight_per_device'] == max_inflight,
                'mismatched max_inflight_per_device')
    verify_overlap = cfg.get('verify_overlap')
    if verify_overlap is not None:
        require(_is_pos_int(verify_overlap) and verify_overlap < max_inflight, 'invalid verify_overlap')
    if backend == 'cuda' and resident_mc and not ragged_mc:
        stream_limit = cfg.get('resident_stream_limit')
        require(_is_pos_int(stream_limit), 'missing resident_stream_limit')
        device_slots = min(max_inflight, stream_limit * (2 if dynamic_slots else 1))
    else:
        device_slots = 1
    allow_idle_workspaces = backend == 'cuda' and resident_mc and not ragged_mc and reuse_workspaces

    reused = m.get('verified_tasks_reused', 0)
    require(_is_uint(reused) and reused < count, 'invalid verified_tasks_reused')
    fresh = count - reused

    host_peak = None
    if 'managed_host_charge_peak_bytes' in m:
        host_peak = m['managed_host_charge_peak_bytes']
        require(_is_uint(host_peak) and host_peak <= host_budget, 'invalid managed_host_charge_peak_bytes')
    idle_peak = None
    if 'resident_workspace_profile' in m:
        profile = m['resident_workspace_profile']
        require(isinstance(profile, dict), 'invalid resident_workspace_profile')
        idle_peak = profile.get('peak_idle_estimated_bytes')
        require(_is_uint(idle_peak) and idle_peak <= device_budget, 'invalid peak_idle_estimated_bytes')
        # Older receipts omit the entire group. Retired streams are bounded by
        # active owner slots, not the wider dynamic staging window.
        retired_keys = ('peak_retired_count', 'peak_retired_estimated_bytes', 'retired_flushes')
        if any(key in profile for key in retired_keys):
            retired, retired_bytes, flushes = (profile.get(key) for key in retired_keys)
            require(all(_is_uint(value) for value in (retired, retired_bytes, flushes)),
                    'invalid retired workspace counters')
            attempts, failures = profile.get('fresh_attempts'), profile.get('fresh_failures')
            require(backend == 'cuda' and resident_mc and not ragged_mc and
                    _is_uint(attempts) and _is_uint(failures) and failures <= attempts,
                    'invalid retired workspace construction counts')
            # One flush reached the peak; each other flush dropped at least one
            # distinct workspace. Rebinding never constructs a new workspace.
            require(retired + max(0, flushes - 1) <= attempts - failures,
                    'retired more workspaces than successfully constructed')
            limit = 0
            if cfg.get('ordered_pair_gradients') is True or _is_pos_int(cfg.get('opt01_history')):
                limit = min(stream_limit, max_inflight - (verify_overlap or 0))
            require(retired <= limit and retired_bytes <= device_budget and
                    bool(retired) == bool(retired_bytes) == bool(flushes),
                    'retired workspace peak or flush count inconsistent')
    total_ms = None
    if 'total_ms' in m:
        total_ms = m['total_ms']
        require(_is_nonneg_num(total_ms), 'invalid total_ms')

    interval = m.get('scheduler_wave_interval_tasks')
    live_samples = m.get('scheduler_wave_samples')
    history = m.get('scheduler_wave_history')
    require(_is_pos_int(interval) and _is_uint(live_samples) and isinstance(history, list) and len(history) > 0,
            'missing or invalid scheduler_wave_history envelope')
    require(live_samples >= min_live_samples, 'too few live wave samples')
    require(live_samples <= (fresh - 1) // interval, 'live wave sample count exceeds threshold crossings')
    require(len(history) == min(live_samples + 1, WAVE_HISTORY_LIMIT),
            'scheduler_wave_history length does not match bounded single-owner retention')

    live = history[:-1]
    exit_sample = history[-1]
    dropped_live = live_samples - len(live)
    prev_live_terminal = None
    prev_elapsed = None
    prev_attempts = None
    prev_wait = None

    for idx, sample in enumerate(history):
        is_exit = idx == len(history) - 1
        require(isinstance(sample, dict) and sample.keys() == WAVE_SAMPLE_KEYS,
                'invalid wave sample schema')
        require(sample['phase'] == ('exit' if is_exit else 'live'), 'invalid wave sample phase order')
        dev = sample['device_ordinal']
        require(dev is None if expected_device is None else (type(dev) is int and dev == expected_device),
                'wave sample device_ordinal mismatch')
        require(all(_is_uint(sample[k]) for k in WAVE_INT_KEYS), 'invalid integer counter in wave sample')

        elapsed = sample['owner_elapsed_ms']
        require(_is_nonneg_num(elapsed), 'invalid owner_elapsed_ms')
        if prev_elapsed is not None:
            require(elapsed >= prev_elapsed, 'non-monotonic owner_elapsed_ms')
        prev_elapsed = elapsed

        attempts = sample['ready_wait_attempts']
        wait_ms = sample['max_ready_wait_ms_so_far']
        if attempts == 0:
            require(wait_ms is None, 'unexpected max_ready_wait_ms_so_far with zero attempts')
        else:
            require(_is_nonneg_num(wait_ms) and wait_ms <= elapsed + 0.002,
                    'invalid or out-of-range max_ready_wait_ms_so_far')
        if prev_attempts is not None:
            require(attempts >= prev_attempts, 'non-monotonic ready_wait_attempts')
        if prev_wait is not None:
            require(wait_ms is not None and wait_ms >= prev_wait, 'non-monotonic max_ready_wait_ms_so_far')
        prev_attempts, prev_wait = attempts, wait_ms

        terminal, unfinished = sample['terminal'], sample['unfinished']
        require(terminal + unfinished == fresh, 'wave sample terminal/unfinished conservation mismatch')
        if is_exit:
            require(terminal == fresh and unfinished == 0, 'exit wave sample is not terminal')
            require(all(sample[k] == 0 for k in WAVE_EXIT_ZERO_KEYS),
                    'exit wave sample did not drain all leases and credits')
        else:
            require(unfinished > 0 and interval <= terminal < fresh, 'live wave sample out of range')
            if prev_live_terminal is None:
                require(terminal // interval >= dropped_live + 1,
                        'first retained live wave sample below dropped threshold bound')
            else:
                require(terminal > prev_live_terminal and terminal // interval > prev_live_terminal // interval,
                        'live wave sample did not cross a new threshold')
            prev_live_terminal = terminal

        # Bounds and credit invariants on both live and exit samples.
        host_items, output_items, ready = sample['host_items'], sample['output_items'], sample['ready']
        host_bytes, output_bytes, staging_bytes = sample['host_bytes'], sample['output_bytes'], sample['staging_bytes']
        running, slots, pins = sample['running_batches'], sample['occupied_slots'], sample['grid_pins']
        pending_loads = sample['pending_loads']
        grid_bytes, work_bytes = sample['grid_charge_bytes'], sample['work_bytes']
        idle_bytes = sample['idle_workspace_charge_bytes']

        require(host_items <= max_inflight and host_items <= unfinished
                and output_items <= max_inflight and ready + output_items <= host_items,
                'wave sample host/output/ready item bound exceeded')
        require(host_bytes <= host_budget and output_bytes <= host_budget
                and staging_bytes <= host_budget // 4 and staging_bytes <= host_bytes,
                'wave sample host/output/staging byte bound exceeded')
        if verify_overlap is not None:
            require(host_bytes + output_bytes <= host_budget, 'wave sample overlap host budget exceeded')
        if host_peak is not None:
            require(host_bytes <= host_peak, 'wave sample host_bytes exceeds managed_host_charge_peak_bytes')
        if host_items == 0:
            require(host_bytes == 0 and ready == 0 and staging_bytes == 0, 'leaked host credits with zero host_items')
        if output_items == 0:
            require(output_bytes == 0, 'leaked output_bytes with zero output_items')

        require(running == slots == pins and slots <= device_slots and running <= output_items,
                'wave sample batch/slot/pin invariant violated')
        require(pending_loads <= grid_cache_entries, 'wave sample pending_loads exceeds grid_cache_entries')
        require(grid_bytes + work_bytes <= device_budget, 'wave sample device budget exceeded')
        require(idle_bytes <= device_budget, 'wave sample idle_workspace_charge_bytes exceeds device budget')
        if not allow_idle_workspaces:
            require(idle_bytes == 0, 'unexpected idle_workspace_charge_bytes')
        if idle_peak is not None:
            require(idle_bytes <= idle_peak, 'wave sample idle_workspace_charge_bytes exceeds profile peak')
        if running == 0:
            require(work_bytes == 0 and staging_bytes == 0, 'leaked work or staging bytes with zero running batches')

    if total_ms is not None:
        require(exit_sample['owner_elapsed_ms'] <= total_ms + 0.002,
                'exit owner_elapsed_ms exceeds manifest total_ms')

    # Cross-check single-owner drain, ready-wait and accounting receipts at exit.
    drain_samples = m.get('scheduler_drain_samples')
    drain_max = m.get('scheduler_drain_max')
    require(type(drain_samples) is int and drain_samples == 1 and 'scheduler_drain_reason' not in m
            and isinstance(drain_max, dict) and drain_max.keys() == DRAIN_KEYS
            and all(type(v) is int and v == 0 for v in drain_max.values()),
            'single-owner scheduler drain receipt missing or nonempty')

    top_attempts = m.get('ready_wait_attempts')
    require(type(top_attempts) is int and top_attempts == exit_sample['ready_wait_attempts'],
            'exit ready_wait_attempts disagrees with manifest')
    if top_attempts == 0:
        require(m.get('max_ready_wait_ms') is None and m.get('ready_wait_reason') == 'no-dispatched-attempts',
                'manifest ready_wait fields disagree with zero attempts')
    else:
        top_wait = m.get('max_ready_wait_ms')
        require('ready_wait_reason' not in m and _is_nonneg_num(top_wait)
                and abs(exit_sample['max_ready_wait_ms_so_far'] - top_wait) <= 0.0015,
                'exit max_ready_wait_ms_so_far disagrees with manifest max_ready_wait_ms')

    accounting = m.get('accounting')
    if accounting is not None:
        require(isinstance(accounting, dict) and accounting.get('pipeline_drained') is True
                and accounting.get('credits_released') is True, 'manifest accounting did not drain')
        if (accounting.get('completed') == count and accounting.get('failed') == 0
                and accounting.get('cancelled') == 0):
            require(exit_sample['ready_wait_attempts'] >= fresh,
                    'completed fresh tasks missing ready_wait dispatch attempts')

    return dict(
        interval_tasks=interval,
        live_samples=live_samples,
        retained_samples=len(history),
        retained_live_samples=len(live),
        truncated=live_samples + 1 > WAVE_HISTORY_LIMIT,
        fresh_tasks=fresh,
        device_ordinal=expected_device,
        owner_elapsed_ms=exit_sample['owner_elapsed_ms'],
        ready_wait_attempts=exit_sample['ready_wait_attempts'],
        max_ready_wait_ms_so_far=exit_sample['max_ready_wait_ms_so_far'],
        peak_ready=max(s['ready'] for s in history),
        peak_host_items=max(s['host_items'] for s in history),
        peak_host_bytes=max(s['host_bytes'] for s in history),
        peak_output_items=max(s['output_items'] for s in history),
        peak_output_bytes=max(s['output_bytes'] for s in history),
        peak_staging_bytes=max(s['staging_bytes'] for s in history),
        peak_running_batches=max(s['running_batches'] for s in history),
        peak_grid_charge_bytes=max(s['grid_charge_bytes'] for s in history),
        peak_work_bytes=max(s['work_bytes'] for s in history),
        peak_idle_workspace_charge_bytes=max(s['idle_workspace_charge_bytes'] for s in history),
    )


def validate_drain(m, count):
    samples = m.get('scheduler_drain_samples')
    peaks = m.get('scheduler_drain_max')
    keys = {'unfinished', 'running_batches', 'occupied_slots', 'grid_pins', 'pending_loads', 'work_bytes'}
    require(type(samples) is int and samples > 0 and isinstance(peaks, dict) and peaks.keys() == keys
            and all(type(v) is int and v == 0 for v in peaks.values()), 'missing or nonempty scheduler drain')
    reused, attempts = m.get('verified_tasks_reused'), m.get('ready_wait_attempts')
    wait = m.get('max_ready_wait_ms')
    require(type(reused) is int and 0 <= reused < count and type(attempts) is int
            and attempts == count - reused and type(wait) in (int, float) and math.isfinite(wait)
            and wait >= 0 and 'ready_wait_reason' not in m, 'missing ready wait or unexpected dispatch count')
    return dict(samples=samples, attempts=attempts, max_ready_wait_ms=wait)


def validate_lineage(batch, events, prefix, tasks, multi_overlap):
    """One interruption: keep committed tasks and retry only open intents."""
    require(events and events[0]['kind'] == 'header' and events[-1]['kind'] == 'finalized'
            and sum(e['kind'] == 'finalized' for e in events) == 1
            and events[:len(prefix)] == prefix, 'journal prefix or finalization drift')
    ids = [t['task_id'] for t in tasks]
    commits = {e['task_id'] for e in prefix if e['kind'] == 'db_commit'}
    opened = {e['task_id'] for e in prefix if e['kind'] == 'intent'}
    pending = opened - commits
    require(commits <= opened and batch['verified_tasks_reused'] == len(commits), 'reuse mismatch')
    require(collections.Counter(e['task_id'] for e in events if e['kind'] == 'db_commit')
            == collections.Counter(ids), 'duplicate or missing commit')
    expected = collections.Counter((key, 1) for key in ids)
    expected.update((key, 2) for key in pending)
    intents = [e for e in events if e['kind'] == 'intent']
    require(all(type(e['attempt']) is int for e in intents)
            and collections.Counter((e['task_id'], e['attempt']) for e in intents) == expected
            and all(e['attempt'] == 1 for e in prefix if e['kind'] == 'intent'),
            'unexpected attempt roster')
    active = {}
    for event in events:
        if event['kind'] == 'intent':
            key = event['task_id']
            require((key in active) == (event['attempt'] == 2), 'out-of-order attempt')
            active[key] = event['attempt']
        elif event['kind'] == 'db_commit':
            require(type(event.get('attempt')) is int and active.pop(event['task_id'], None) == event['attempt'],
                    'commit without matching open attempt')
    require(len(batch['tasks']) == len(tasks) and all(
        row['task_id'] == task['task_id'] and row['seed'] == task['seed']
        and row['attempts'] == 1 + (task['task_id'] in pending)
        for row, task in zip(batch['tasks'], tasks)), 'order, seed or attempts drift')
    if multi_overlap:
        require(batch['configuration']['verify_overlap_receptors'] == 4 and
                [t['receptor'] for t in batch['tasks']] == [t['receptor'] for t in tasks],
                'wrong receptor policy')


def validate_execution(m, events, backend, count):
    cfg, accounting = m['configuration'], m['accounting']
    require(cfg['backend'] == backend and accounting['completed'] == accounting['tasks_total'] == count
            and accounting['pipeline_drained'] and accounting['credits_released']
            and not accounting['failed'] and not accounting['cancelled'], 'backend or task failure')
    require(len(m['tasks']) == count and all(
        t['status'] == 'completed' and t['evaluations_complete'] is True
        and type(t['total_evaluations']) is int and t['total_evaluations'] > 0
        and (t['device_ordinal'] is None if backend == 'cpu' else t['device_ordinal'] == 0)
        for t in m['tasks']), 'missing task effort or unexpected device')
    if backend == 'cuda':
        require(cfg['resident_mc'] and cfg['ordered_pair_gradients'] and cfg['ptx_source'] == 'rust-bundled'
                and events[0]['kernel_sha256'] == digest(REPO/'kernels/rust-ptx/fd_cuda_kernels.ptx'),
                'missing or unexpected CUDA execution')


def interrupt(cmd, log, timeout, *, minimum=1):
    # Trigger only on a real post-commit progress line, never on elapsed time alone.
    deadline = time.monotonic() + timeout
    with log.open('xb') as dest, selectors.DefaultSelector() as selector:
        with subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=dest, start_new_session=True) as proc:
            try:
                selector.register(proc.stderr, selectors.EVENT_READ)
                captured = b''
                while selector.select(max(0, deadline - time.monotonic())):
                    data = os.read(proc.stderr.fileno(), 65536)
                    if not data:
                        break
                    dest.write(data)
                    captured += data
                    for match in re.finditer(rb'progress (\d+)/(\d+) completed=(\d+) ', captured):
                        n, total, complete = map(int, match.groups())
                        if minimum <= n < total and complete == n:
                            os.killpg(proc.pid, signal.SIGKILL)
                            return proc.wait(), n
                    # Keep a possible split line, not the full progress history.
                    captured = captured[-256:]
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    raise ValueError('no partial successful progress report before exit or timeout')


def journal(folder, partial=False):
    data = (folder / 'journal.jsonl').read_bytes()
    if partial:
        data = data[:data.rfind(b'\n')+1]
    rows = [json.loads(line) for line in data.splitlines()]
    require(all(r['sequence'] == i for i, r in enumerate(rows)), 'journal gap')
    return [r['event'] for r in rows]


def by_task(data, ids):
    rows = data.decode().splitlines()
    require(len(rows) == len(ids), 'wrong readback count')
    result = {}
    for row in rows:
        key, fields = row.split('\t', 1)
        require(key not in result and len(fields.split('\t')) == 7, 'invalid or duplicate readback')
        result[key] = fields
    require(result.keys() == set(ids), 'wrong readback IDs')
    return result


def probe_requests(run, manifest, resumed, interrupted_hash):
    # Start both probes from the same full checkpoint, including any torn tail.
    data = json.loads(manifest.read_text())
    tasks = data['tasks']
    require(len(tasks) >= 2, 'need two tasks for order probe')
    seed = tasks[0]['seed']
    changed = int(seed) ^ 1  # Stay in range even at the maximum u64 seed.
    seeded = [dict(tasks[0], seed=str(changed) if isinstance(seed, str) else changed), *tasks[1:]]
    reordered = [tasks[1], tasks[0], *tasks[2:]]
    for name, roster in (('reject-changed-seed', seeded), ('reject-task-order', reordered)):
        src = manifest.with_name(name + '.json')
        atomic_json(src, dict(data, tasks=roster))
        folder = resumed.with_name(name)
        shutil.copytree(resumed, folder)
        require(digest(folder/'journal.jsonl') == interrupted_hash, f'{name}: wrong copied journal')
        try:
            run(name, folder, src, expected=None, diagnostic=REQUEST_MISMATCH)
        finally:
            require(digest(folder/'journal.jsonl') == interrupted_hash, f'{name}: modified copied journal')
            require(digest(resumed/'journal.jsonl') == interrupted_hash, f'{name}: modified original journal')
        require(not (folder/'batch_manifest.json').exists(), f'{name}: unexpectedly finalized')


def verify_finalized_resume(run, resumed):
    before = {name: digest(resumed/name) for name in FINAL_FILES}
    run('sealed', resumed)
    for name, expected in before.items():
        require(digest(resumed/name) == expected, f'finalized resume modified {name}')
    return before


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('binary', 'library', 'reader', 'out'):
        p.add_argument(field, type=Path)
    p.add_argument('--count', type=int, default=256)
    p.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--multi-overlap', action='store_true', help='four interleaved private receptor copies and mutation probes')
    p.add_argument('--negative-probes', action='store_true',
                   help='reject changed task seed and order on separate copies of the interrupted output')
    p.add_argument('--require-drain', action='store_true', help='require measured scheduler drains and one dispatch per fresh task')
    p.add_argument('--require-wave-history', action='store_true',
                   help='require valid single-owner scheduler_wave_history receipts on live and exit samples')
    args = p.parse_args()
    out, library, fd, reader = [v.resolve() for v in (args.out, args.library, args.binary, args.reader)]
    out.mkdir()
    manifest = out / 'manifest.json'
    data = json.loads((library/'screen.json').read_text())
    tasks = data['tasks'][:args.count]
    ids = [t['task_id'] for t in tasks]
    require(0 < len(set(ids)) == len(ids) == args.count, 'expected distinct tasks')
    if args.multi_overlap:
        private_receptors(tasks, out/'fixtures')
    atomic_json(manifest, dict(data, tasks=tasks))
    flags = ['screen', '--ligand-library', str(library/'pack'), '--backend', 'cpu', '--cpu-threads', '1',
             '--scoring', 'vina', '--optimizer', 'opt00', '--exhaustiveness', '8', '--mc-steps', '12',
             '--local-evals', '64', '--num-modes', '3', '--max-inflight', '8', '--result-db',
             '--store-modes', '3', '--resume', '--progress']
    if args.backend == 'cuda':
        flags = ['screen', '--ligand-library', str(library/'pack'), *CUDA_FLAGS, '--progress']
    if args.multi_overlap:
        if args.backend == 'cpu':
            flags.extend(['--verify-overlap', '4', '--profile-stages'])
        flags.extend(['--verify-overlap-receptors', '4'])
    if (args.require_drain or args.require_wave_history) and '--profile-stages' not in flags:
        flags.append('--profile-stages')
    drains, waves = {}, {}
    atomic_json(out/'plan.json', dict(binary=digest(fd), require_drain=args.require_drain,
                negative_probes=args.negative_probes, manifest=digest(manifest), reader=digest(reader),
                library=digest(library/'pack/prepared-library.pack'), flags=flags, script=digest(__file__),
                **({'require_wave_history': True} if args.require_wave_history else {})))

    def run(name, folder, src=manifest, expected=0, *, limit=False, diagnostic=None):
        cmd = [str(fd), *flags, '--manifest', str(src), '--out-dir', str(folder)]
        if limit:
            require(signal.getsignal(signal.SIGXFSZ) == signal.SIG_IGN, 'need ignored SIGXFSZ for EFBIG')
            cmd = ['prlimit', '--fsize=32768:32768', '--', *cmd]
        start = time.monotonic()
        log = out / (name+'.log')
        progress = None
        if expected == -signal.SIGKILL:
            rc, progress = interrupt(cmd, log, 300)
        else:
            with log.open('xb') as f:
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=600,
                                    restore_signals=not limit).returncode
        with (out/'attempts.jsonl').open('a') as f:
            print(json.dumps(dict(name=name, argv=cmd, returncode=rc, progress=progress,
                                  wall_s=time.monotonic()-start, log=digest(log))), file=f)
        require(rc == expected if expected is not None else rc > 0, f'{name}: unexpected exit {rc}')
        if diagnostic:
            require(diagnostic in log.read_text(), f'{name}: wrong failure reason')
        return progress

    resumed, clean = out/'resumed', out/'clean'
    n = run('kill', resumed, expected=-signal.SIGKILL)
    before = journal(resumed, partial=True)
    commits = [r['task_id'] for r in before if r['kind'] == 'db_commit']
    require(n <= len(commits) < args.count and len(set(commits)) == len(commits), 'bad commit prefix')
    open_ids = {e['task_id'] for e in before if e['kind'] == 'intent'} - set(commits)
    shutil.copyfile(resumed/'journal.jsonl', out/'interrupted.jsonl')
    interrupted_hash = digest(out/'interrupted.jsonl')
    if args.negative_probes:
        probe_requests(run, manifest, resumed, interrupted_hash)
    if args.multi_overlap:
        # Change only freshly copied files, never the repository fixtures. Probe
        # one different path per type and restore before the genuine restart.
        for index, name in enumerate(('receptor.fdmol', 'receptor.pdbqt', 'box.json'), 1):
            path = Path(tasks[index]['receptor']).with_name(name)
            original = path.read_bytes()
            require(original.endswith(b'\n'), 'expected newline-terminated fixture')
            try:
                path.write_bytes(original[:-1] + b' ')
                run('reject-changed-'+name, resumed, expected=None,
                    diagnostic=REQUEST_MISMATCH)
                require(digest(resumed/'journal.jsonl') == interrupted_hash,
                        'mismatched resume modified journal')
            finally:
                path.write_bytes(original)
    run('resume', resumed)
    run('clean', clean)
    outputs = []
    for folder in (resumed, clean):
        m = json.loads((folder/'batch_manifest.json').read_text())
        events = journal(folder)
        validate_execution(m, events, args.backend, args.count)
        if args.require_drain:
            drains[folder.name] = validate_drain(m, args.count)
        if args.require_wave_history:
            waves[folder.name] = validate_wave_history(m, args.count)
        validate_lineage(m, events, before if folder == resumed else [], tasks, args.multi_overlap)
        if args.multi_overlap and folder == clean:
            require(m['recovery_profile']['verify_inputs']['count'] == 2 * args.count, 'wrong verification count')
        require(digest(folder/'results.parquet') == m['result_db_sha256'], 'wrong DB digest')
        outputs.append(subprocess.check_output([reader, str(args.count)], cwd=folder))
    # Physical Parquet row groups follow completion order. Require exact logical
    # order in both batch manifests above, and exact per-ID payloads here.
    require(by_task(outputs[0], ids) == by_task(outputs[1], ids), 'per-task rank/effort drift')
    finalized_hashes = verify_finalized_resume(run, resumed)
    for filename in ('journal.jsonl', 'results.parquet'):
        folder = out / ('corrupt-' + filename)
        shutil.copytree(resumed, folder)
        path = folder / filename
        content = bytearray(path.read_bytes())
        if filename == 'journal.jsonl':
            # Keep the framing valid so the digest check sees the corruption.
            marker = b'"sha256":"'
            offset = content.index(marker) + len(marker)
            content[offset] = ord('1') if content[offset] == ord('0') else ord('0')
        else:
            content[len(content)//2] ^= 1
        path.write_bytes(content)
        run('reject-'+filename, folder, expected=None, diagnostic='journal digest or sequence mismatch'
            if filename == 'journal.jsonl' else 'published result database digest mismatch')
        require(path.read_bytes() == content, 'corruption was silently replaced')
    duplicate = out/'duplicate.json'
    atomic_json(duplicate, dict(data, tasks=[tasks[0], tasks[0]]))
    run('duplicate', out/'duplicate', duplicate, expected=None, diagnostic='duplicate task_id')
    blocker = out/'not-a-directory'
    blocker.write_text('must remain unchanged')
    run('blocked-path', blocker/'out', expected=None, diagnostic='Not a directory')
    require(blocker.read_text() == 'must remain unchanged', 'output clobbered')
    limited = out/'limited'
    run('file-limit', limited, expected=1, limit=True, diagnostic='File too large')
    require(not (limited/'batch_manifest.json').exists(), 'failure appeared finalized')
    shutil.copyfile(limited/'journal.jsonl', out/'limited-prefix.jsonl')
    limited_before = journal(limited, partial=True)
    run('file-limit-recovery', limited)
    recovered = json.loads((limited/'batch_manifest.json').read_text())
    restored_events = journal(limited)
    validate_execution(recovered, restored_events, args.backend, args.count)
    validate_lineage(recovered, restored_events, limited_before, tasks, args.multi_overlap)
    if args.require_drain:
        drains[limited.name] = validate_drain(recovered, args.count)
    if args.require_wave_history:
        waves[limited.name] = validate_wave_history(recovered, args.count)
    require(digest(limited/'results.parquet') == recovered['result_db_sha256'] and
            [t['task_id'] for t in recovered['tasks']] == ids, 'restored DB digest or order drift')
    restored = subprocess.check_output([reader, str(args.count)], cwd=limited)
    require(by_task(restored, ids) == by_task(outputs[1], ids), 'write failure recovery drift')
    atomic_json(out/'summary.json', dict(count=args.count, progress=n, reused=len(commits),
                same_physical_order=outputs[0] == outputs[1], identical_per_id=True, retries=len(open_ids),
                same_manifest_order=True, rejection_checks=4 + 3*args.multi_overlap + 2*args.negative_probes,
                negative_probes=args.negative_probes, interrupted_journal_sha256=interrupted_hash,
                finalized_resume_idempotent=True, finalized_sha256=finalized_hashes,
                multi_overlap=args.multi_overlap, recovered_efbig=True, backend=args.backend,
                **({'scheduler_drains': drains} if args.require_drain else {}),
                **({'scheduler_waves': waves} if args.require_wave_history else {})))
    print((out/'summary.json').read_text())


if __name__ == '__main__':
    main()
