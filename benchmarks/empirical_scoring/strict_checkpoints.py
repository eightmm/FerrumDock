"""Strict comparator for Vina 1.2.7 / FerrumDock MC traces with dyadic suffix checkpoints.

Reuses ``vina127_trace`` (read, pose_delta, require_prefix) and ``strict_traces.prefix_calls``.
Because trace lines omit an explicit step column, suffix checkpoint step attribution relies on
verified instrumentation emitting ``hunt`` marks in exact ``checkpoint_steps(steps)`` order;
structural checks verify mark count, suffix stage, gap-bounded call deltas, and exact footers.
"""
import math
from pathlib import Path
import re
import sys

for _d in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from strict_panel import require
from strict_traces import prefix_calls
from vina127_trace import pose_delta, read, require_prefix

POSE_TOL = 1e-12
_STAGE = {'init': 'I', 'trial': 'T', 'hunt': 'H', 'save': 'S'}
_MAX_FLOAT_INT = float(1 << 53)


def _exact_int(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f'{name} must be exact int >= {minimum}')
    return value


def checkpoint_steps(steps):
    """Return zero-based suffix checkpoint steps: dyadic steps >= 16 plus final step."""
    _exact_int(steps, 'steps', 16)
    marks, step = [], 16
    while step < steps:
        marks.append(step)
        step *= 2
    if steps - 1 >= 16 and (not marks or marks[-1] != steps - 1):
        marks.append(steps - 1)
    return tuple(marks)


def validate_chain(events, *, steps, max_calls, footer, branches=None, chain_index=0):
    """Structurally validate one chain trace and its required exact call footer."""
    marks = checkpoint_steps(steps)
    _exact_int(max_calls, 'max_calls', 2)
    _exact_int(footer, f'chain {chain_index} footer', 0)
    if branches is not None:
        _exact_int(branches, 'branches', 0)
    require(isinstance(events, (list, tuple)) and len(events) > 0, f'chain {chain_index}: empty chain')
    expected_len, codes = (None if branches is None else 9 + branches), []
    for idx, ev in enumerate(events):
        lbl = f'chain {chain_index} event {idx}'
        require(isinstance(ev, (list, tuple)) and len(ev) == 2, f'{lbl}: expected pair')
        stage, vals = ev
        require(isinstance(stage, str) and stage in _STAGE and isinstance(vals, (list, tuple))
                and len(vals) >= 9 and (expected_len is None or len(vals) == expected_len), lbl)
        expected_len = len(vals)
        require(all(type(v) in (int, float) and math.isfinite(v) for v in vals), lbl)
        c, qnorm = vals[0], math.hypot(*vals[5:9])
        require(((type(c) is int and c >= 0) or (type(c) is float and 0.0 <= c <= _MAX_FLOAT_INT
                 and c.is_integer())) and math.isfinite(qnorm) and abs(qnorm - 1.0) <= 1e-6, lbl)
        codes.append(_STAGE[stage])
    match = re.match(r'ITHS(?:THS?){15}', ''.join(codes))
    require(match is not None, f'chain {chain_index}: incomplete prefix')
    prefix_len, n_branches = match.end(), expected_len - 9
    calls = prefix_calls(events[:prefix_len], chain_index, n_branches, max_calls)
    suffix = events[prefix_len:]
    require(all(s == 'hunt' for s, _ in suffix) and len(suffix) == len(marks),
            f'chain {chain_index}: expected {len(marks)} hunt suffix marks')
    for k, (step, (_, vals)) in enumerate(zip(marks, suffix)):
        count, gap = int(vals[0]), (1 if k == 0 else step - marks[k - 1])
        lo, hi = (2, max_calls) if k == 0 else (2 * gap, 2 * gap * max_calls)
        require(lo <= count - calls <= hi, f'chain {chain_index}: bad suffix delta at step {step}')
        calls = count
    tail = footer - calls
    require((tail == 0) if not marks else (tail == 0 or 2 <= tail <= max_calls),
            f'chain {chain_index}: bad footer {footer} (final mark {calls})')
    return dict(prefix_len=prefix_len, marks=marks, footer=footer, torsions=n_branches)


def _mismatch(chain, section, event, step, rs, ns, rc, nc, re_, ne, delta, reasons):
    return dict(chain=chain, section=section, event=event, step=step, stage=rs or ns,
                reference_stage=rs, native_stage=ns, reference_calls=rc, native_calls=nc,
                reference_energy=re_, native_energy=ne, pose_delta=delta, reasons=tuple(reasons))


def _diff(ref_ev, nat_ev):
    (rs, rv), (ns, nv) = ref_ev, nat_ev
    rc, nc, re_, ne = int(rv[0]), int(nv[0]), rv[1], nv[1]
    delta = pose_delta(rv, nv)
    require(math.isfinite(delta), 'nonfinite pose delta')
    reasons = tuple(k for k, bad in (('stage', rs != ns), ('calls', rc != nc),
                                     ('energy', re_ != ne), ('pose', delta > POSE_TOL)) if bad)
    return rs, ns, rc, nc, re_, ne, delta, reasons


def _compare_pair(ref, nat, ri, ni, steps, chain):
    marks, ref_pre, nat_pre = ri['marks'], ref[:ri['prefix_len']], nat[:ni['prefix_len']]
    first, max_pose, matched_pre = None, 0.0, 0
    for i in range(min(len(ref_pre), len(nat_pre))):
        rs, ns, rc, nc, re_, ne, delta, reasons = _diff(ref_pre[i], nat_pre[i])
        if not reasons:
            matched_pre, max_pose = matched_pre + 1, max(max_pose, delta)
            continue
        if first is None:
            step = (min(sum(s == 'trial' for s, _ in ref_pre[:i + 1]) - 1,
                        sum(s == 'trial' for s, _ in nat_pre[:i + 1]) - 1) if i else None)
            first = _mismatch(chain, 'prefix', i, step, rs, ns, rc, nc, re_, ne, delta, reasons)
        if rs != ns:
            break

    if first is None and len(ref_pre) != len(nat_pre):
        idx = min(len(ref_pre), len(nat_pre))
        rv, nv = (ref_pre[idx][1], None) if len(ref_pre) > len(nat_pre) else (None, nat_pre[idx][1])
        first = _mismatch(chain, 'prefix', idx, 15, 'save' if rv else None, 'save' if nv else None,
                          int(rv[0]) if rv else None, int(nv[0]) if nv else None,
                          rv[1] if rv else None, nv[1] if nv else None, None, ('stage',))
    prefix_pose_max = max_pose
    if first is None:
        legacy = require_prefix([([(s, list(v)) for s, v in ref_pre],
                                  [(s, list(v)) for s, v in nat_pre])])
        matched_pre, prefix_pose_max = legacy['prefix_events'], legacy['prefix_pose_max']
        max_pose = max(max_pose, prefix_pose_max)
    matched_marks = 0
    for k, step in enumerate(marks):
        rs, ns, rc, nc, re_, ne, delta, reasons = _diff(ref[ri['prefix_len'] + k],
                                                        nat[ni['prefix_len'] + k])
        if not reasons:
            matched_marks, max_pose = matched_marks + 1, max(max_pose, delta)
        elif first is None:
            first = _mismatch(chain, 'suffix', ri['prefix_len'] + k, step,
                              rs, ns, rc, nc, re_, ne, delta, reasons)
    rf, nf = ri['footer'], ni['footer']
    if rf != nf and first is None:
        first = _mismatch(chain, 'footer', ri['prefix_len'] + len(marks), steps - 1,
                          'footer', 'footer', rf, nf, None, None, None, ('calls',))
    return dict(chain=chain, equivalent=first is None, steps=steps, reported_marks=len(marks),
                matched_marks=matched_marks, max_matched_pose_delta=max_pose,
                prefix_events=matched_pre, prefix_pose_max=prefix_pose_max,
                reference_footer=rf, native_footer=nf, first_mismatch=first)


def compare_checkpoints(reference_chains, native_chains, *, steps, max_calls,
                        reference_footers, native_footers, branches=None):
    """Validate all chains and required footers first, then compare checkpoints per chain."""
    marks = checkpoint_steps(steps)
    _exact_int(max_calls, 'max_calls', 2)
    if branches is not None:
        _exact_int(branches, 'branches', 0)
    require(isinstance(reference_chains, (list, tuple)) and isinstance(native_chains, (list, tuple))
            and len(reference_chains) > 0 and len(reference_chains) == len(native_chains),
            'expected non-empty matching chain sequences')
    n = len(reference_chains)
    require(isinstance(reference_footers, (list, tuple)) and len(reference_footers) == n
            and isinstance(native_footers, (list, tuple)) and len(native_footers) == n,
            'reference_footers and native_footers must match chain count')
    validated = []
    for i in range(n):
        ri = validate_chain(reference_chains[i], steps=steps, max_calls=max_calls,
                            footer=reference_footers[i], branches=branches, chain_index=i)
        ni = validate_chain(native_chains[i], steps=steps, max_calls=max_calls,
                            footer=native_footers[i], branches=branches, chain_index=i)
        require(ri['torsions'] == ni['torsions'], f'chain {i}: different torsion counts')
        validated.append((ri, ni))
    reports = [_compare_pair(reference_chains[i], native_chains[i], ri, ni, steps, i)
               for i, (ri, ni) in enumerate(validated)]
    first = next((r['first_mismatch'] for r in reports if r['first_mismatch'] is not None), None)
    return dict(equivalent=first is None, chains=n, steps=steps, marks=marks,
                reported_marks_per_chain=len(marks), reported_marks=len(marks) * n,
                matched_marks=sum(r['matched_marks'] for r in reports),
                matched_chains=sum(r['equivalent'] for r in reports),
                divergent_chains=sum(not r['equivalent'] for r in reports),
                max_matched_pose_delta=max(r['max_matched_pose_delta'] for r in reports),
                first_mismatch=first, chain_reports=reports)


def read_upstream_trace(path, *, steps):
    """Read an upstream trace via ``vina127_trace.read`` and bind per-chain footers."""
    _exact_int(steps, 'steps', 16)
    text = Path(path).read_text()
    require(text.endswith('\n'), 'truncated upstream trace')
    chains, total = read(Path(path), True)
    lines, offset, footers = text[:-1].split('\n'), 0, []
    for i, events in enumerate(chains):
        offset += len(events)
        footer = offset < len(lines) and re.fullmatch(r'calls ([0-9]+) ([0-9]+)', lines[offset])
        require(footer and int(footer[2]) == steps, f'chain {i}: missing or wrong work receipt')
        footers.append(int(footer[1]))
        offset += 1
    require(offset == len(lines) and sum(footers) == total, 'upstream footer mismatch')
    return chains, footers


def compare_trace_files(reference_path, native_path, *, steps, max_calls,
                        native_footers, branches=None, dock_only=True):
    """Read and compare upstream and native trace files with required per-chain footers."""
    ref_chains, ref_footers = read_upstream_trace(reference_path, steps=steps)
    native_path = Path(native_path)
    require(not dock_only or native_path.read_text().endswith('\n'), 'truncated native trace')
    nat_chains, _ = read(native_path, False, dock_only=dock_only)
    return compare_checkpoints(ref_chains, nat_chains, steps=steps, max_calls=max_calls,
                               reference_footers=ref_footers, native_footers=native_footers,
                               branches=branches)
