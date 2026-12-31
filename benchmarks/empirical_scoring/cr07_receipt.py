"""Check a single --exact --nocapture CR07 run against the full expected schedule."""
import argparse
import hashlib
import json
from pathlib import Path
import re

TEST = 'live_cr07_first_resident_mc_divergence'
FOLDS = ('ordinary', 'in-loop ordered', 'staged ordered')
CONCURRENT = ('3ptb', '1stp', '10gs', '1hsg')


def schedule(replays):
    if type(replays) is not int or not 0 <= replays <= 32:
        raise ValueError('expected 0 (no prefixes) or 1..32 replays')
    for names in [('3ptb',), ('1stp',), CONCURRENT]:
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


def fresh_context(diagnostics, expected, index):
    # Prefix markers omit fold and fixture. Require the preceding schedule
    # and the exact fixture, seed and proposal count before attaching one.
    if index >= len(expected) or diagnostics[:index] != expected[:index]:
        return None
    label, _, count = expected[index].partition(': matched through ')
    if ' original chunk ' not in label:
        return None
    fixture_index = CONCURRENT.index(label.split()[-1]) if ' sequential vs concurrent ' in label else 0
    seed = 42 + fixture_index
    checkpoint = f'{label} seed={seed} first differing checkpoint after {count}:'
    if not diagnostics[index].startswith(checkpoint):
        return None
    # The initial full chunk in each fold has no marker, even if the
    # preceding fold finished with a prefix of the same proposal count.
    marker = index - fixture_index - 1
    if marker >= 0 and expected[marker].startswith('fresh prefix '):
        return expected[marker]
    return None


def first_divergence(diagnostics, expected):
    """Return the first emitted checkpoint, in log order, with its local context."""
    for i, line in enumerate(diagnostics):
        if 'first differing checkpoint' in line:
            prefix = fresh_context(diagnostics, expected, i)
            details = [prefix, line] if prefix else [line]
            if i + 1 < len(diagnostics) and re.match(
                    r'chain [0-9]+ first unequal field ', diagnostics[i + 1]):
                details.append(diagnostics[i + 1])
            return '\n'.join(details)
    return None


def verify(data, ptx, replays, exit_code):
    if not isinstance(ptx, str) or not re.fullmatch('[0-9a-f]{64}', ptx):
        raise ValueError('expected a PTX SHA-256 digest')
    if type(exit_code) is not int:
        raise ValueError('expected an integer process exit code')
    expected = list(schedule(replays))
    # libtest and eprintln! emit physical lines. splitlines() also splits
    # vertical tabs and Unicode separators, which can mask damaged records.
    raw = data.decode()
    physical = raw.replace('\r\n', '\n').split('\n')
    positions = [i for i, line in enumerate(physical) if line]
    lines = [physical[i] for i in positions]
    label = f'test {TEST} ... '
    header = f'CR07 PTX {ptx}'
    if len(lines) < 2 or lines[0] != 'running 1 test':
        divergence = first_divergence(lines, [])
        if divergence:
            raise ValueError(f'unverified CR07 log fragment: {divergence}')
        raise ValueError('incomplete or non-single CR07 process log')
    if lines[1] not in (header, label + header):
        raise ValueError('PTX or test identity mismatch')
    divergence = first_divergence(lines[2:], expected)
    if divergence:
        raise ValueError(divergence)
    if exit_code != 0:
        raise ValueError(f'CR07 process exit {exit_code}')
    if len(lines) < 4 or not re.fullmatch(
            r'test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; '
            r'[0-9]+ filtered out; finished in [0-9]+(?:\.[0-9]+)?s',
            lines[-1]):
        raise ValueError('incomplete or non-single CR07 process log')
    # libtest prints the test name before the diagnostic with --test-threads=1,
    # and immediately before the final ok on a parallel harness.
    completion = 'ok' if lines[1] == label + header else label + 'ok'
    if lines[-2] != completion:
        raise ValueError('CR07 test identity or completion mismatch')
    # Libtest can pad the run and separate completion from the summary.
    # The test itself emits a contiguous stream from the header through ok.
    if '\r\n' in raw and re.search(r'(?<!\r)\n', raw):
        raise ValueError('mixed LF and CRLF line endings in CR07 log')
    for i in range(1, len(positions) - 1):
        if positions[i] != positions[i - 1] + 1:
            raise ValueError(f'blank line at CR07 log line {positions[i - 1] + 2}')
    actual = lines[2:-2]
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
