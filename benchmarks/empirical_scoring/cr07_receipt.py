"""Check a single --exact --nocapture CR07 run against the full expected schedule."""
import argparse
import hashlib
import json
from pathlib import Path
import re

TEST = 'live_cr07_first_resident_mc_divergence'
FOLDS = ('ordinary', 'in-loop ordered', 'staged ordered')


def schedule(replays):
    if type(replays) is not int or not 0 <= replays <= 32:
        raise ValueError('expected 0 (no prefixes) or 1..32 replays')
    for names in [('3ptb',), ('1stp',), ('3ptb', '1stp', '10gs', '1hsg')]:
        comparison, steps = ('same seed', 8) if len(names) == 1 else ('sequential vs concurrent', 6)
        for fold in FOLDS:
            def results(kind, count):
                for name in names:
                    yield f'{fold} {comparison} {kind} {name}: matched through {count} requested proposals'
            yield from results('original chunk', steps)
            yield from results('one proposal', steps)
            for slot in range(1, 4 + steps + 1):
                cap, n = min(slot, 4), max(slot - 4, 0)
                for trial in range(1, replays + 1):
                    yield f'fresh prefix init_cap={cap} proposals={n} replay={trial}/{replays}'
                    yield from results('original chunk', n)


def verify(data, ptx, replays, exit_code):
    if not re.fullmatch('[0-9a-f]{64}', ptx):
        raise ValueError('expected a PTX SHA-256 digest')
    lines = [line.strip() for line in data.decode().splitlines() if line.strip()]
    divergence = next((line for line in lines if 'first differing checkpoint' in line), None)
    if divergence:
        raise ValueError(divergence)
    if exit_code != 0:
        raise ValueError(f'CR07 process exit {exit_code}')
    if len(lines) < 4 or lines[0] != 'running 1 test' or not re.fullmatch(
            r'test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; \d+ filtered out; finished in [\d.]+s',
            lines[-1]):
        raise ValueError('incomplete or non-single CR07 process log')
    # libtest prints the test name before the diagnostic with --test-threads=1,
    # and immediately before the final ok on a parallel harness.
    label = f'test {TEST} ... '
    if sum(line.startswith(label) for line in lines) != 1:
        raise ValueError('unexpected CR07 test identity')
    lines[1] = lines[1].removeprefix(label)
    lines[-2] = lines[-2].removeprefix(label)
    if lines[1] != f'CR07 PTX {ptx}' or lines[-2] != 'ok':
        raise ValueError('PTX or test completion mismatch')
    actual = lines[2:-2]
    expected = list(schedule(replays))
    if len(expected) != len(actual):
        raise ValueError(f'incomplete or extra diagnostics: {len(actual)} vs {len(expected)}')
    for i, (got, want) in enumerate(zip(actual, expected), 1):
        if got != want:
            raise ValueError(f'diagnostic {i}: expected {want!r}, got {got!r}')
    prefixes = sum(line.startswith('fresh prefix ') for line in actual)
    return dict(log_sha256=hashlib.sha256(data).hexdigest(), ptx_sha256=ptx,
                replays=replays, prefix_launch_groups=prefixes,
                fixture_comparisons=len(actual) - prefixes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--ptx-sha256', required=True)
    parser.add_argument('--replays', type=int, required=True)
    parser.add_argument('--exit-code', type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.log.read_bytes(), args.ptx_sha256, args.replays, args.exit_code)))
