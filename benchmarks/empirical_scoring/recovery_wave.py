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


def validate_execution(m, events, backend, count):
    cfg, accounting = m['configuration'], m['accounting']
    require(cfg['backend'] == backend and accounting['completed'] == accounting['tasks_total'] == count
            and accounting['pipeline_drained'] and accounting['credits_released']
            and not accounting['failed'] and not accounting['cancelled'], 'backend or task failure')
    if backend == 'cuda':
        require(cfg['resident_mc'] and cfg['ordered_pair_gradients'] and cfg['ptx_source'] == 'rust-bundled'
                and events[0]['kernel_sha256'] == digest(REPO/'kernels/rust-ptx/fd_cuda_kernels.ptx')
                and all(t['device_ordinal'] == 0 and t['evaluations_complete'] and t['total_evaluations'] > 0
                        for t in m['tasks']), 'missing or unexpected CUDA execution')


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
    if args.require_drain and '--profile-stages' not in flags:
        flags.append('--profile-stages')
    drains = {}
    atomic_json(out/'plan.json', dict(binary=digest(fd), require_drain=args.require_drain,
                negative_probes=args.negative_probes, manifest=digest(manifest), reader=digest(reader),
                library=digest(library/'pack/prepared-library.pack'), flags=flags, script=digest(__file__)))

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
        require([t['task_id'] for t in m['tasks']] == ids and [t['seed'] for t in m['tasks']] ==
                [t['seed'] for t in tasks], 'order or seed drift')
        if args.multi_overlap:
            require(m['configuration']['verify_overlap_receptors'] == 4 and
                    [t['receptor'] for t in m['tasks']] == [t['receptor'] for t in tasks], 'wrong receptor policy')
            if folder == clean:
                require(m['recovery_profile']['verify_inputs']['count'] == 2 * args.count, 'wrong verification count')
        require(m['verified_tasks_reused'] == (len(commits) if folder == resumed else 0), 'reuse mismatch')
        require(events[-1]['kind'] == 'finalized' and collections.Counter(
                r['task_id'] for r in events if r['kind'] == 'db_commit') == collections.Counter(ids),
                'duplicate or missing commit')
        retries = [e['task_id'] for e in events if e['kind'] == 'intent' and e['attempt'] != 1]
        require(collections.Counter(retries) == collections.Counter(open_ids if folder == resumed else []),
                'unexpected retry roster')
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
    run('file-limit-recovery', limited)
    recovered = json.loads((limited/'batch_manifest.json').read_text())
    validate_execution(recovered, journal(limited), args.backend, args.count)
    if args.require_drain:
        drains[limited.name] = validate_drain(recovered, args.count)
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
                **({'scheduler_drains': drains} if args.require_drain else {})))
    print((out/'summary.json').read_text())


if __name__ == '__main__':
    main()
