"""Instrument a private Vina 1.2.7 source copy or compare two MC stderr traces.

Never overwrites source. Build the generated file *instead of* monte_carlo.cpp,
using the upstream headers. Run with a single CPU worker for chain order.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


SOURCE = '93b139c946699252abe150533918601286b1688b76790241b6b143f74e4bc25b'
TRACE = r'''
    auto emit = [&](const char* stage, const output_type& state) {
        const auto& l = state.c.ligands[0];
        const auto& q = l.rigid.orientation;
        const auto& p = l.rigid.position;
        std::cerr.precision(17);
        std::cerr << stage << " " << evalcount << " " << state.e
                  << " " << p[0] << " " << p[1] << " " << p[2]
                  << " " << q.R_component_1() << " " << q.R_component_2()
                  << " " << q.R_component_3() << " " << q.R_component_4();
        for (auto t : l.torsions) std::cerr << " " << t;
        std::cerr << "\n";
    };
    emit("init", tmp);'''
# Strict --dock-only stderr, as printed by vina127_reference.rs.
NUMBER = r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?'
EVENT = rf'(?:init|trial|hunt|save) [0-9]+(?: -?{NUMBER}){{8,}} +# chain=[0-9]+'
FOOTER = rf'timing setup_s=({NUMBER}) dock_and_output_s=({NUMBER})'


def instrument(source, dest):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError('expected the unmodified PyPI vina 1.2.7 monte_carlo.cpp')
    lines = raw.decode().splitlines(keepends=True)
    for marker, statement in [
        ('tmp.c.randomize(', TRACE),
        ('mutate_conf(', 'if (step < 16) emit("trial", candidate);'),
        ('hunt_cap, evalcount);', 'if (step < 16) emit("hunt", candidate);'),
        ('authentic_v, evalcount);', 'if (step < 16) emit("save", tmp);'),
        ('VINA_CHECK(!out.empty());', 'std::cerr << "calls " << evalcount << " " << global_steps << "\\n";'),
    ]:
        index, = [i for i, line in enumerate(lines) if marker in line]
        lines.insert(index + 1, statement + '\n')
    with dest.open('x', encoding='utf-8') as out:
        out.write('// Modified for FerrumDock: single-ligand trace only.\n')
        out.writelines(lines)


def read(path, upstream, *, dock_only=False):
    chains, work = [], []
    text = path.read_text()
    strict = dock_only and not upstream
    if strict:
        # Only newlines separate records; splitlines() would also hide form feeds etc.
        lines = text.removesuffix('\n').split('\n')
        footer = re.fullmatch(FOOTER, lines.pop())
        if not footer or not all(math.isfinite(float(v)) for v in footer.groups()):
            raise ValueError('missing dock timing footer')
    else:
        lines = text.splitlines()
    for line in lines:
        if strict and not re.fullmatch(EVENT, line):
            raise ValueError(f'unexpected trace line: {line[:80]!r}')
        fields = line.partition('#')[0].split()
        if not fields:
            continue
        key = fields[0]
        if key == 'calls' and upstream:
            if len(fields) != 3 or int(fields[1]) < 1 or int(fields[2]) < 1 or len(chains) != len(work) + 1:
                raise ValueError('invalid upstream counter')
            work.append(int(fields[1]))
            continue
        if key not in ('init', 'trial', 'hunt', 'save'):
            raise ValueError(f'unexpected trace line: {line[:80]}')
        if key == 'init':
            chains.append([])
        if not chains or (not upstream and line.partition('#')[2].strip() != f'chain={len(chains)-1}'):
            raise ValueError('chain order mismatch')
        values = list(map(float, fields[1:]))
        if (len(values) < 9 or not all(map(math.isfinite, values)) or
                values[0] < 0 or not values[0].is_integer() or
                abs(math.hypot(*values[5:9]) - 1) > 1e-6):
            raise ValueError('malformed trace')
        chains[-1].append((key, values))
    if not chains or (upstream and len(chains) != len(work)):
        raise ValueError('missing chains or upstream counters')
    for c in chains:
        if [k for k, _ in c[:3]] != ['init', 'trial', 'hunt']:
            raise ValueError('missing first proposal')
    return chains, sum(work)


def pose_delta(a, b):
    # Absolute root anchor, quaternion (q and -q are equivalent), torsions.
    if len(a) != len(b):
        raise ValueError('different torsion counts')
    q = min(max(abs(x - s*y) for x, y in zip(a[5:9], b[5:9])) for s in (-1, 1))
    return max(q, max(abs(x-y) for x, y in zip(a[2:5], b[2:5])),
               max((abs(math.remainder(x-y, math.tau)) for x, y in zip(a[9:], b[9:])), default=0))


def require_prefix(pairs):
    """Compare all 16 steps including the conditional Save, not just starts."""
    events = 0
    maximum = 0.0
    for chain, (upstream, native) in enumerate(pairs):
        stages = [stage for stage, _ in upstream]
        if not re.fullmatch(r'init(?:trialhunt(?:save)?){16}', ''.join(stages)):
            raise ValueError(f'chain {chain}: expected 16 complete proposals')
        if len(upstream) != len(native):
            raise ValueError(f'chain {chain}: different prefix lengths')
        for i, ((stage, a), (other, b)) in enumerate(zip(upstream, native, strict=True)):
            delta = pose_delta(a, b)
            if stage != other or a[:2] != b[:2] or delta > 1e-12:
                raise ValueError(f'chain {chain}, event {i} ({stage}): stage, calls, energy or pose differs')
            maximum = max(maximum, delta)
            events += 1
    return dict(prefix_events=events, prefix_pose_max=maximum)


def compare(cpp, rust, strict_prefix=False):
    reference, calls = read(cpp, True)
    native, _ = read(rust, False)
    pairs = list(zip(reference, native, strict=True))
    initial, trial = [max(pose_delta(a[i][1], b[i][1]) for a, b in pairs) for i in (0, 1)]
    # An optimizer diagnostic only, not the RNG pass criterion.
    close = [(a, b) for a, b in pairs if pose_delta(a[2][1], b[2][1]) < 1e-5]
    first = sum(a[2][1][0] == b[2][1][0] for a, b in close)
    return dict(chains=len(pairs), upstream_calls=calls, initial_max=initial,
                first_trial_max=trial, first_hunt_close=len(close), first_hunt_close_with_equal_calls=first,
                **(require_prefix(pairs) if strict_prefix else {}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['instrument', 'compare'])
    parser.add_argument('source', type=Path)
    parser.add_argument('other', type=Path)
    parser.add_argument('--require-prefix', action='store_true',
                        help='require matching stages, cumulative calls, energy and poses for all 16 steps')
    args = parser.parse_args()
    if args.mode == 'instrument':
        if args.require_prefix:
            parser.error('--require-prefix requires compare')
        instrument(args.source, args.other)
    else:
        row = compare(args.source, args.other, args.require_prefix)
        print(json.dumps(row))
        if max(row['initial_max'], row['first_trial_max']) > 1e-12:
            raise SystemExit('start or first proposal mismatch')
