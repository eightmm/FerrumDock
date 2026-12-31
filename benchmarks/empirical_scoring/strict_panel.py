"""Full strict CPU search, frozen PB139 wheel comparison. No shortened trajectories."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import atomic_json, digest, parse_poses
from run_throughput_bench import require

LIMIT = 0.00050001  # historical per-axis and affinity serialized comparison
FLAGS = '--cpp-search --vina-finalize --seed 42 --chains 8 --grid-threads 8 --cpu-workers 8 --dock-only'.split()
INPUTS = {'receptor.pdbqt', 'receptor.fdmol', 'ligand.pdbqt', 'ligand.fdmol', 'box.json'}
COUNTERS = ('proposals', 'accepted', 'extra_solves', 'search_calls', 'refinement_calls', 'score_calls')
WORK = (r'cpu_mc rng=mt19937-boost182-gcc-v1 seed=42 chains=8 probe_steps=None Work \{ '
        + ', '.join(k + r': ([0-9]+)' for k in COUNTERS) + r' \}')


def historical(folder, arm):
    with (folder/'times.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['arm'] == arm]
    require(len(rows) == len({r['target'] for r in rows}) == 139, 'incomplete history')
    files = {}
    for r in rows:
        target = r['target']
        require(re.fullmatch(r'[A-Za-z0-9_-]+', target) and re.fullmatch('[1-9]', r['ranks']) and
                [r[k] for k in ('repeat','seeds','chains','steps','exit')] == ['0','1','8','0','0'],
                'not full search')
        path = folder/f'{target}.{arm}.0'
        raw = path.read_text()
        require(raw.endswith('\n'), f'truncated history {target}')
        normalized = '\n'.join(raw.splitlines()).encode()
        require(hashlib.sha256(normalized).hexdigest() == r['hash'], f'history drift {target}')
        if arm == 'native':
            require(re.findall(r'search_calls: ([0-9]+)', raw) == [r['calls']]
                    and int(r['ranks']) == raw.count('rank='), f'native receipt drift {target}')
        else:
            markers = [line for line in raw.splitlines() if line.startswith(('MODEL', 'REMARK VINA RESULT:', 'ENDMDL'))]
            require(len(markers) == 3 * int(r['ranks']) and all(
                markers[i] == f'MODEL {i//3+1}' and markers[i+1].startswith('REMARK VINA RESULT:')
                and markers[i+2] == 'ENDMDL' for i in range(0, len(markers), 3)), f'wheel mode drift {target}')
        files[target] = path
    return files


def search_schedule(ligand, atoms):
    # fd_optim::vina127::steps uses active branches, not reported TORSDOF.
    branches = sum(line.startswith('BRANCH ') for line in ligand.read_text().splitlines())
    require(1 <= atoms <= 1024 and branches <= 64, 'unsupported reference dimensions')
    return 105 * (50 + atoms + 10 * (6 + branches)), branches


def max_solve_calls(atoms):
    return 1 + 10 * ((25 + atoms) // 3)


def compare(raw, order, upstream, expected_proposals=None, *, serial=False):
    lines = raw.splitlines()
    # Serial producer output has no cpu_workers line; the caller says which form to expect.
    preamble = ['numerics=cpp-search-audit'] + ([] if serial else ['cpu_workers=8'])
    start = len(preamble)
    require(raw.endswith('\n') and len(lines) >= start + 3 and lines[:start] == preamble,
            'not strict full search')
    counters = re.fullmatch(WORK, lines[start])
    header = re.fullmatch(r'finalization=vina127 margin=0\.0001 slope=1000000 energy_range=100 '
                          r'outside=([0-9]) total=([1-9]) best_penalty=(\S+)', lines[start+1])
    require(counters and header, 'invalid CPU search or finalization header')
    work = dict(zip(COUNTERS, map(int, counters.groups())))
    outside, total, best_penalty = int(header[1]), int(header[2]), float(header[3])
    proposals, accepted, saves, searches, refinements, scores = work.values()
    # Each chain accepts and saves its first proposal. Each solve evaluates
    # the initial pose and at least one trial. Direct scoring includes suppressed poses.
    # At most ten trials per local step, with up to five refinement passes.
    max_calls = max_solve_calls(len(order))
    require(max(8, total) <= saves <= accepted <= proposals < 2**64 and proposals % 8 == 0
            and (expected_proposals is None or proposals == expected_proposals)
            and 2 * (proposals + saves) <= searches <= max_calls * (proposals + saves)
            and 2 * total <= refinements <= 5 * max_calls * total and scores == total, 'invalid search effort')
    require(len(lines) == start + 2 + total and 0 < len(upstream) <= 9 and order, 'bad rank count')
    for atoms, ref in upstream:
        require(atoms.keys() == order.keys() and ref is not None and math.isfinite(ref)
                and all(len(v[1]) == 3 and all(map(math.isfinite, v[1])) for v in atoms.values()),
                'atom serial or score drift')
    deltas = []
    emitted = rejected = 0
    for i, line in enumerate(lines[start+2:], 1):
        record = re.fullmatch(r'(rank|outside_energy_range)=([1-9]) affinity=(-?[0-9]+(?:\.[0-9]+)?) '
                              r'penalty=([0-9]+(?:\.[0-9]+)?)(?: coords=(.+))?', line)
        require(record and int(record[2]) == i, 'bad rank')
        score, penalty = float(record[3]), float(record[4])
        require(math.isfinite(score) and math.isfinite(penalty) and penalty >= 0, 'invalid affinity or penalty')
        rejected += penalty > 0
        if i == 1:
            best = score
            require(penalty == best_penalty, 'best penalty drift')
        # Affinities are rounded to eight decimals after the producer applies the cutoff.
        if record[1] == 'outside_energy_range':
            require(i > 1 and record[5] is None and score >= best + 100 - 1e-8, 'invalid suppression')
            continue
        require(i == emitted + 1 and record[5] and score <= best + 100 + 1e-8, 'invalid emitted rank')
        emitted += 1
        xyz = json.loads(record[5])
        require(isinstance(xyz, list) and len(xyz) == len(order) and all(isinstance(v, list) and len(v) == 3 and
                all(type(x) in (int,float) and math.isfinite(x) for x in v) for v in xyz), 'invalid pose')
        if i <= len(upstream):
            atoms, ref = upstream[i-1]
            axis = max(abs(x-y) for serial,v in zip(order, xyz, strict=True)
                       for x,y in zip(v, atoms[serial][1], strict=True))
            delta = abs(score-ref)
            require(math.isfinite(axis) and math.isfinite(delta), 'nonfinite comparison')
            deltas.append((axis, delta))
    require(rejected == outside, 'outside penalty count drift')
    matches = [max(pair) <= LIMIT for pair in deltas]
    first = next((i for i,x in enumerate(matches,1) if not x), None)
    if first is None and emitted != len(upstream):
        first = len(matches)+1
    return dict(stock_modes=len(upstream), rust_modes=emitted, finalization_total=total, matching_ranks=sum(matches),
                all_match=int(first is None), first_output_difference=first, rank_deltas=deltas, work=work)


def check_inputs(folder, hashes):
    require(INPUTS <= hashes.keys() and all(Path(name).name == name and name != '..' and
            digest(folder/name) == h for name, h in hashes.items()), f'input drift: {folder.name}')


def compare_files(raw, folder, ref, *, serial=False):
    ligand = folder/'ligand.pdbqt'
    order = parse_poses(ligand)[0][0]
    upstream = parse_poses(ref)
    require(all(atoms.keys() == order.keys() and all(atoms[k][0] == order[k][0] for k in order)
                for atoms, _ in upstream), 'wheel atom identity drift')
    steps, _ = search_schedule(ligand, len(order))
    return compare(raw, order, upstream, 8 * steps, serial=serial)


def freeze(manifest, old, wheel):
    native, stock = historical(old, 'native'), historical(wheel, 'wheel')
    rows = [r for r in json.loads(manifest.read_text())['targets'] if r['prep_status'] == 'prepared']
    frozen = {}
    for row in rows:
        folder = Path(row['target_dir'])
        target = folder.name
        hashes = row['prepared_sha256']
        require(target not in frozen and target in native and target in stock, f'wrong target: {target}')
        check_inputs(folder, hashes)
        prev = native[target]
        ref = stock[target]
        previous_sha, wheel_sha = digest(prev), digest(ref)
        report = compare_files(prev.read_text(), folder, ref)
        require(digest(prev) == previous_sha and digest(ref) == wheel_sha, f'history drift {target}')
        frozen[target] = dict(directory=str(folder), inputs=hashes, reference=str(ref), wheel_sha=wheel_sha,
                              previous_sha=previous_sha, previous=report)
    require(len(frozen) == 139 and [sum(r['previous'][k] for r in frozen.values()) for k in
            ('stock_modes','rust_modes','matching_ranks','all_match')] == [1250,1249,801,89], 'baseline changed')
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','old','wheel','out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--binary', type=Path, help='omit to verify and freeze only')
    a = parser.parse_args()
    manifest_sha = digest(a.manifest)
    frozen = freeze(a.manifest, a.old, a.wheel)
    require(digest(a.manifest) == manifest_sha, 'manifest drift')
    a.out.mkdir()
    binary = a.binary.resolve() if a.binary else None
    sha = digest(binary) if binary else None
    atomic_json(a.out/'plan.json', dict(script=digest(__file__), binary=sha, flags=FLAGS,
                manifest=manifest_sha, targets=frozen, tolerance=LIMIT))
    if not binary:
        print('verified 139 historical rows; 89 exact targets at serialized precision')
        return 0
    records = []
    for target, source in frozen.items():
        folder, ref = Path(source['directory']), Path(source['reference'])
        cmd = [str(binary), str(folder), *FLAGS]
        rec = dict(target=target, cmd=cmd, returncode=None, status='failed', previous=source['previous']['all_match'])
        stdout, stderr = a.out/f'{target}.stdout', a.out/f'{target}.stderr'
        try:
            check_inputs(folder, source['inputs'])
            require(digest(binary) == sha and digest(ref) == source['wheel_sha'], 'binary or wheel drift')
            with stdout.open('xb') as out, stderr.open('xb') as err:
                start = time.monotonic()
                try:
                    rec['returncode'] = subprocess.run(cmd, stdout=out, stderr=err, timeout=900).returncode
                finally:
                    rec['wall_s'] = time.monotonic() - start
            require(rec['returncode'] == 0, 'nonzero exit')
            timing = re.fullmatch(r'timing setup_s=(\S+) dock_and_output_s=(\S+)\n', stderr.read_text())
            require(timing and all(math.isfinite(float(v)) and float(v) >= 0 for v in timing.groups()),
                    'missing timing or unexpected stderr')
            report = compare_files(stdout.read_text(), folder, ref)
            check_inputs(folder, source['inputs'])
            require(digest(binary) == sha and digest(ref) == source['wheel_sha'], 'binary or wheel drift')
            output_sha = digest(stdout)
            rec.update(report, status='completed', sha=output_sha, same_as_previous=output_sha == source['previous_sha'])
        except (OSError, subprocess.TimeoutExpired, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            rec['error'] = str(exc)
        records.append(rec)
        with (a.out/'attempts.jsonl').open('a') as f:
            print(json.dumps(rec, allow_nan=False),file=f)
    summary = dict(planned=139, completed=sum(r['status']=='completed' for r in records),
                   matched=sum(r.get('all_match',0) for r in records), same_as_previous=sum(r.get('same_as_previous',False) for r in records),
                   regressions=[r['target'] for r in records if r['previous'] and not r.get('all_match')])
    atomic_json(a.out/'summary.json', summary)
    print(summary)
    return 1 if summary['completed'] != 139 else 3 if summary['matched'] != 139 else 0


if __name__ == '__main__':
    raise SystemExit(main())
