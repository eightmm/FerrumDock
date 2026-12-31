"""Full CPU trajectories, first 16 proposals observed; diagnostic C++ driver is external."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import time

from strict_panel import (FLAGS, atomic_json, check_inputs, digest, max_solve_calls,
                          parse_poses, require, search_schedule)
from vina127_trace import read


def prefix_calls(events, index, branches, max_calls):
    """Validate a full 16-proposal prefix even after the first trace divergence."""
    stages = ''.join(stage for stage, _ in events)
    require(re.fullmatch(r'inittrialhuntsave(?:trialhunt(?:save)?){15}', stages),
            f'chain {index}: incomplete prefix')
    calls = 0
    for stage, values in events:
        count = int(values[0])
        require(len(values) == 9 + branches, f'chain {index}: wrong torsion count')
        delta = count - calls
        valid = 2 <= delta <= max_calls if stage in ('hunt', 'save') else delta == 0
        require(valid, f'chain {index}: invalid {stage} effort')
        calls = count
    return calls


def cpp_effort(log, ligand):
    """Check each full-chain receipt against its own observed prefix and ligand schedule."""
    atoms = len(parse_poses(ligand)[0][0])
    steps, branches = search_schedule(ligand, atoms)
    max_calls = max_solve_calls(atoms)
    chains, _ = read(log, upstream=True)
    require(len(chains) == 8, 'expected eight C++ chains')
    text = log.read_text()
    require(text.endswith('\n'), 'truncated C++ trace')
    lines = text.splitlines()
    offset = 0
    chain_calls = []
    for index, events in enumerate(chains):
        calls = prefix_calls(events, index, branches, max_calls)
        # The shared reader sums calls and discards global_steps. Bind the
        # original footer to this chain, before the next initialization.
        offset += len(events)
        require(offset < len(lines), f'chain {index}: missing work receipt')
        footer = re.fullmatch(r'calls ([0-9]+) ([0-9]+)', lines[offset])
        require(footer and int(footer[2]) == steps, f'chain {index}: wrong full schedule')
        total = int(footer[1])
        # Every remaining proposal runs Hunt and at most one additional Save.
        remaining = steps - 16
        require(2 * remaining <= total - calls <= 2 * max_calls * remaining,
                f'chain {index}: impossible full search calls')
        chain_calls.append(total)
        offset += 1
    require(offset == len(lines), 'unexpected trailing C++ trace')
    return dict(steps_per_chain=steps, chain_calls=chain_calls)


def run(target, source, out, ref, cpp):
    folder = Path(source['directory'])
    box = json.loads((folder/'box.json').read_text())
    base = FLAGS.copy()
    index = base.index('--cpu-workers')
    del base[index:index+2]  # observed CPU search requires serial chains
    commands = {'cpp':[str(cpp), str(folder), '42', *map(str,box['center']+box['size']), '8', '0'],
                'serial':[str(ref), str(folder), *base],
                'observed':[str(ref), str(folder), *base, '--trace-prefix']}
    rows = []
    for arm, cmd in commands.items():
        path = out/f'{target}.{arm}'
        log = out/f'{target}.{arm}.stderr'
        rec = dict(target=target, arm=arm, cmd=cmd, returncode=None)
        start = time.monotonic()
        try:
            check_inputs(folder, source['inputs'])
            with path.open('xb') as stdout, log.open('xb') as stderr:
                rec['returncode'] = subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=1800).returncode
            # Retain evidence even when an exited process or its trace fails validation.
            rec.update(stdout_sha=digest(path), stderr_sha=digest(log))
            require(rec['returncode'] == 0, 'nonzero exit')
            if arm == 'cpp':
                rec.update(cpp_effort(log, folder/'ligand.pdbqt'))
            check_inputs(folder, source['inputs'])
        except (subprocess.TimeoutExpired, OSError, ValueError) as error:
            rec['error'] = str(error)
        rec['wall_s'] = time.monotonic()-start
        rows.append(rec)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['full','ref','cpp','out']:
        p.add_argument(name, type=Path)
    p.add_argument('--workers', type=int, default=5)
    a = p.parse_args()
    plan = json.loads((a.full/'plan.json').read_text())
    require(plan['binary'] == digest(a.ref) and plan['flags']==FLAGS, 'full-search build mismatch')
    rows = [json.loads(s) for s in (a.full/'attempts.jsonl').read_text().splitlines()]
    require(len(rows)==len({r['target'] for r in rows})==139 and all(r['status']=='completed' and
            r['sha']==digest(a.full/(r['target']+'.stdout')) for r in rows), 'invalid original run')
    selected = sorted(r['target'] for r in rows if not r['all_match'])
    controls = sorted(r['target'] for r in rows if r['all_match'])[:4]
    a.out.mkdir()
    atomic_json(a.out/'plan.json',dict(full=digest(a.full/'plan.json'), attempts=digest(a.full/'attempts.jsonl'),
                binary=digest(a.ref), driver=digest(a.cpp), script=digest(__file__), workers=a.workers,
                mismatches=selected, controls=controls))
    failed = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool, (a.out/'attempts.jsonl').open('x') as stream:
        for attempts in pool.map(lambda t: run(t,plan['targets'][t],a.out,a.ref,a.cpp), controls+selected):
            for rec in attempts:
                failed += 'error' in rec
                print(json.dumps(rec,allow_nan=False), file=stream, flush=True)
    print(len(selected), 'mismatches;', len(controls), 'controls;', failed, 'failed attempts')
    return int(failed != 0)


if __name__ == '__main__':
    raise SystemExit(main())
