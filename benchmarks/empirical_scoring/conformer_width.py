"""CH46/47 research-only conformer width audit on sealed CH34 full banks.

Reuses sealed adaptive_panel prefixes and adaptive_suffix 512-attempt banks
without crystal references or new conformer generation. Compares adaptive
width selection (1..32 centers via energy, coverage and hybrid-descriptor
novelty stopping) against fixed8, fixed16 and fixed32.

All selection decisions see only the validated prefix; held suffix samples on
early stops are excluded from decisions and reported separately from prefix
coverage. Failed attempts and all-failed targets remain in all counts.
Repeated suffix samples count toward unseen-sample coverage; this is not
unique-minimum coverage, docking accuracy or a production fdprep change.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import json
import math
from pathlib import Path
import statistics

import adaptive_panel as ap
import adaptive_suffix as asuf


SCHEMA = 'conformer-width-v1'
POLICIES = ('fixed8', 'fixed16', 'fixed32', 'adaptive')
FIXED_LIMITS = {'fixed8': 8, 'fixed16': 16, 'fixed32': 32}
MIN_WIDTH = 1
MAX_WIDTH = 32
EXCLUDE_THRESHOLD = 0.5
COVERAGE_RADIUS = ap.ad.RADIUS
COVERAGE_TARGET = 0.95
CORE_ENERGY_WINDOW = 3.0
NOVELTY_THRESHOLD = 0.25


def verify_suffix_bank(suffix_bank, suffix_seal, source_digest, common, ids):
    """Verify the sealed adaptive_suffix directory against the source seal and plan."""
    seal_path = suffix_bank / 'seal.json'
    ap.require(not seal_path.is_symlink() and ap.sha(seal_path) == suffix_seal,
               f'unexpected suffix seal: {suffix_bank}')
    hashes = json.loads(seal_path.read_bytes())
    expected_plan = dict(common, source=source_digest, audit=ap.sha(Path(asuf.__file__)))
    plan_path = suffix_bank / 'plan.json'
    ap.require(not plan_path.is_symlink()
               and json.loads(plan_path.read_bytes()) == expected_plan,
               f'suffix plan drift: {suffix_bank}')
    actual = {p.name for p in suffix_bank.iterdir()}
    ap.require(actual == set(hashes) | {'seal.json'},
               f'incomplete or unexpected suffix files: {suffix_bank}')
    required = {'plan.json', 'trials.csv', 'summary.csv'}
    allowed = required | {f'{t}.json' for t in ids}
    ap.require(required <= hashes.keys() <= allowed,
               f'unexpected suffix manifest entries: {suffix_bank}')
    for name, digest in hashes.items():
        path = suffix_bank / name
        ap.require(not path.is_symlink() and ap.sha(path) == digest,
                   f'changed suffix file: {path}')
    return hashes


def load_validated_bank(target, mol, source, suffix_bank, rmsd):
    """Validate prefix/suffix identity and CH34 stop boundary, returning split streams."""
    prefix_raw = json.loads((source / f'{target}.json').read_bytes())
    early_stop = len(prefix_raw) < ap.CAP
    bank_path = suffix_bank / f'{target}.json'
    if early_stop:
        ap.require(bank_path.is_file(), f'{target}: missing suffix bank')
        full_raw = json.loads(bank_path.read_bytes())
        ap.require(len(full_raw) == ap.CAP
                   and ap.encode(prefix_raw) == ap.encode(full_raw[:len(prefix_raw)]),
                   f'{target}: regenerated prefix drift')
    else:
        ap.require(len(prefix_raw) == ap.CAP, f'{target}: invalid full prefix length')
        ap.require(not bank_path.exists(), f'{target}: unexpected suffix file for full prefix')
        full_raw = prefix_raw
    stream = ap.samples(full_raw, mol.GetNumHeavyAtoms())
    iterator = iter(stream)
    try:
        depth, _, prefix = ap.ad.stop(iterator, rmsd)
    except StopIteration as exc:
        raise ValueError(f'{target}: premature end of bank') from exc
    ap.require(depth == len(prefix_raw), f'{target}: prefix stop drift')
    suffix_stream = list(iterator)
    ap.require(len(suffix_stream) == ap.CAP - depth, f'{target}: suffix length mismatch')
    suffix = [row for row in suffix_stream if row is not None]
    return dict(
        early_stop=early_stop,
        prefix_attempts=depth,
        prefix_failed=depth - len(prefix),
        suffix_attempts=ap.CAP - depth,
        suffix_failed=(ap.CAP - depth) - len(suffix),
        prefix=prefix,
        suffix=suffix,
    )


def select_trajectory(mol, prefix, rmsd, *, max_width=MAX_WIDTH,
                      exclude_threshold=EXCLUDE_THRESHOLD,
                      coverage_radius=COVERAGE_RADIUS,
                      core_energy_window=CORE_ENERGY_WINDOW):
    """Run hybrid-descriptor max-min selection strictly on the validated prefix."""
    hy = ap.ad.hy
    ap.require(0.0 < exclude_threshold <= coverage_radius, 'invalid RMSD thresholds')
    if not prefix:
        return dict(steps=[], floor=None, eligible=0, core_eligible=0)
    energies = [e for e, _ in prefix]
    coords = [x for _, x in prefix]
    ap.require(all(map(ap.ad.finite, energies)), 'nonfinite prefix energy')
    encode = hy.descriptor(mol)
    floor = min(energies)
    eligible = [i for i, e in enumerate(energies) if e <= floor + hy.WINDOW]
    core_eligible = {i for i in eligible if energies[i] <= floor + core_energy_window}
    active = {i: encode(coords[i]) for i in eligible}
    nearest = dict.fromkeys(active, math.inf)
    uncovered = set(eligible)
    steps = []
    while active and len(steps) < max_width:
        best = min(active, key=lambda i: (-nearest[i], energies[i], i))
        novelty = None if not steps else nearest[best]
        ref = active.pop(best)
        uncovered.discard(best)
        for i in list(active):
            d = rmsd(coords[best], coords[i])
            ap.require(math.isfinite(d) and d >= 0.0, 'invalid conformer RMSD')
            if d <= coverage_radius:
                uncovered.discard(i)
            if d < exclude_threshold:
                del active[i]
            else:
                nearest[i] = min(nearest[i], hy.distance(ref, active[i], d))
        next_novelty = None
        if active:
            nxt = min(active, key=lambda i: (-nearest[i], energies[i], i))
            next_novelty = nearest[nxt]
        prefix_covered = len(eligible) - len(uncovered)
        core_covered = len(core_eligible) - len(uncovered & core_eligible)
        steps.append(dict(
            index=best,
            coords=[list(point) for point in coords[best]],
            energy_rel=energies[best] - floor,
            novelty=novelty,
            next_novelty=next_novelty,
            exhausted=not active,
            prefix_covered=prefix_covered,
            core_covered=core_covered,
        ))
    return dict(
        steps=steps,
        floor=floor,
        eligible=len(eligible),
        core_eligible=len(core_eligible),
    )


def choose_policy(trajectory, policy, *, coverage_target=COVERAGE_TARGET,
                  novelty_threshold=NOVELTY_THRESHOLD):
    """Select prefix width from the prefix-only trajectory without seeing any suffix."""
    steps = trajectory['steps']
    eligible = trajectory['eligible']
    core_eligible = trajectory['core_eligible']
    if not steps:
        return 0, 'empty'
    if policy in FIXED_LIMITS:
        limit = FIXED_LIMITS[policy]
        if len(steps) >= limit:
            return limit, 'fixed'
        return len(steps), 'exhausted'
    ap.require(policy == 'adaptive', f'unknown policy: {policy}')
    for width, step in enumerate(steps, start=1):
        if step['exhausted']:
            return width, 'exhausted'
        if width == MAX_WIDTH:
            return width, 'cap'
        prefix_cov = step['prefix_covered'] / eligible
        core_ok = step['core_covered'] == core_eligible
        if (width >= MIN_WIDTH and prefix_cov >= coverage_target and core_ok
                and step['next_novelty'] is not None
                and step['next_novelty'] <= novelty_threshold):
            return width, 'converged'
    return len(steps), 'cap' if len(steps) == MAX_WIDTH else 'exhausted'


def first_hit_index(xyz, center_coords, rmsd, radius):
    """Return earliest center index covering xyz within radius, or None."""
    for idx, center in enumerate(center_coords):
        d = rmsd(xyz, center)
        ap.require(math.isfinite(d) and d >= 0.0, 'invalid symmetry RMSD')
        if d <= radius:
            return idx
    return None


def evaluate_bank(target, mol, bank, rmsd, *, coverage_target=COVERAGE_TARGET,
                  core_energy_window=CORE_ENERGY_WINDOW,
                  novelty_threshold=NOVELTY_THRESHOLD):
    """Evaluate fixed8/16/32 and adaptive (1..32) on a validated split bank."""
    # Decisions depend strictly on bank['prefix']; suffix is untouched here.
    trajectory = select_trajectory(
        mol, bank['prefix'], rmsd, core_energy_window=core_energy_window)
    steps = trajectory['steps']
    center_coords = [step['coords'] for step in steps]
    decisions = {
        policy: choose_policy(
            trajectory, policy,
            coverage_target=coverage_target,
            novelty_threshold=novelty_threshold)
        for policy in POLICIES
    }

    # Post-hoc evaluation on held unseen suffix samples (never seen by decisions).
    full = bank['prefix'] + bank['suffix']
    full_floor = min((e for e, _ in full), default=None)
    prefix_floor = trajectory['floor']
    energy_gap = (prefix_floor - full_floor
                  if prefix_floor is not None and full_floor is not None else None)
    held = ([xyz for e, xyz in bank['suffix'] if e <= full_floor + ap.ad.hy.WINDOW]
            if full_floor is not None else [])
    held_hits = [first_hit_index(xyz, center_coords, rmsd, COVERAGE_RADIUS) for xyz in held]

    rows = []
    for policy in POLICIES:
        width, reason = decisions[policy]
        chosen_coords = center_coords[:width]
        step = steps[width - 1] if width else None
        prefix_eligible = trajectory['eligible']
        prefix_covered = step['prefix_covered'] if step else 0
        core_eligible = trajectory['core_eligible']
        core_covered = step['core_covered'] if step else 0
        suffix_eligible = len(held)
        suffix_covered = sum(hit is not None and hit < width for hit in held_hits)
        rows.append(dict(
            target=target,
            policy=policy,
            early_stop=bank['early_stop'],
            prefix_attempts=bank['prefix_attempts'],
            prefix_failed=bank['prefix_failed'],
            prefix_succeeded=len(bank['prefix']),
            suffix_attempts=bank['suffix_attempts'],
            suffix_failed=bank['suffix_failed'],
            suffix_succeeded=len(bank['suffix']),
            all_failed=len(bank['prefix']) == 0,
            selected=width,
            stop_reason=reason,
            last_novelty=step['novelty'] if step else None,
            next_novelty=step['next_novelty'] if step else None,
            prefix_floor_kcal_mol=prefix_floor,
            full_floor_kcal_mol=full_floor,
            energy_gap_kcal_mol=energy_gap,
            prefix_eligible=prefix_eligible,
            prefix_covered=prefix_covered,
            prefix_coverage=prefix_covered / prefix_eligible if prefix_eligible else None,
            prefix_core_eligible=core_eligible,
            prefix_core_covered=core_covered,
            prefix_core_coverage=core_covered / core_eligible if core_eligible else None,
            suffix_eligible=suffix_eligible,
            suffix_covered=suffix_covered,
            suffix_coverage=suffix_covered / suffix_eligible if suffix_eligible else None,
            centers_sha256=ap.ad.sha256(ap.encode(chosen_coords)),
        ))
    return rows


def measure(job):
    import pool_depth as pd
    target, smiles, source, suffix_bank, params = job
    pd.lib.pi.load_backend()
    mol, perms = pd.symmetry(smiles)
    rmsd = functools.partial(pd.lib.symmetry_rmsd, automorphisms=perms)
    bank = load_validated_bank(target, mol, source, suffix_bank, rmsd)
    return evaluate_bank(target, mol, bank, rmsd, **params)


def summarize(split, rows):
    """Aggregate per-policy metrics keeping prefix coverage, unseen suffix and failures separate."""
    summary = []
    for policy in POLICIES:
        sub = [r for r in rows if r['policy'] == policy]
        ap.require(bool(sub), f'missing policy rows: {policy}')
        widths = [r['selected'] for r in sub]
        prefix_rows = [r for r in sub if r['prefix_eligible']]
        prefix_eligible = sum(r['prefix_eligible'] for r in prefix_rows)
        prefix_covered = sum(r['prefix_covered'] for r in prefix_rows)
        core_eligible = sum(r['prefix_core_eligible'] for r in sub)
        core_covered = sum(r['prefix_core_covered'] for r in sub)
        suffix_rows = [r for r in sub if r['suffix_eligible']]
        suffix_eligible = sum(r['suffix_eligible'] for r in suffix_rows)
        suffix_covered = sum(r['suffix_covered'] for r in suffix_rows)
        gaps = [r['energy_gap_kcal_mol'] for r in sub if r['energy_gap_kcal_mol'] is not None]
        summary.append(dict(
            split=split,
            policy=policy,
            targets=len(sub),
            early_stops=sum(r['early_stop'] for r in sub),
            all_failed=sum(r['all_failed'] for r in sub),
            prefix_attempts=sum(r['prefix_attempts'] for r in sub),
            prefix_failed=sum(r['prefix_failed'] for r in sub),
            suffix_attempts=sum(r['suffix_attempts'] for r in sub),
            suffix_failed=sum(r['suffix_failed'] for r in sub),
            total_selected=sum(widths),
            mean_selected=statistics.mean(widths),
            median_selected=statistics.median(widths),
            min_selected=min(widths),
            max_selected=max(widths),
            width_1_to_8=sum(1 <= w <= 8 for w in widths),
            width_9_to_16=sum(9 <= w <= 16 for w in widths),
            width_17_to_32=sum(17 <= w <= 32 for w in widths),
            prefix_targets=len(prefix_rows),
            prefix_eligible=prefix_eligible,
            prefix_covered=prefix_covered,
            pooled_prefix_coverage=prefix_covered / prefix_eligible if prefix_eligible else None,
            mean_target_prefix_coverage=(
                statistics.mean(r['prefix_coverage'] for r in prefix_rows)
                if prefix_rows else None),
            prefix_core_eligible=core_eligible,
            prefix_core_covered=core_covered,
            pooled_prefix_core_coverage=core_covered / core_eligible if core_eligible else None,
            suffix_targets=len(suffix_rows),
            suffix_eligible=suffix_eligible,
            suffix_covered=suffix_covered,
            pooled_suffix_coverage=suffix_covered / suffix_eligible if suffix_eligible else None,
            mean_target_suffix_coverage=(
                statistics.mean(r['suffix_coverage'] for r in suffix_rows)
                if suffix_rows else None),
            gap_n=len(gaps),
            median_gap_kcal_mol=statistics.median(gaps) if gaps else None,
            max_gap_kcal_mol=max(gaps, default=None),
        ))
    return summary


def run(root, source, suffix_bank, out, *, split, digest, suffix_seal,
        workers=1, coverage_target=COVERAGE_TARGET,
        core_energy_window=CORE_ENERGY_WINDOW,
        novelty_threshold=NOVELTY_THRESHOLD):
    ap.require(type(workers) is int and 1 <= workers <= ap.MAX_WORKERS, 'invalid worker count')
    ap.require(ap.ad.finite(coverage_target) and 0.0 < coverage_target <= 1.0,
               'invalid coverage target')
    ap.require(ap.ad.finite(core_energy_window)
               and 0.0 <= core_energy_window <= ap.ad.hy.WINDOW,
               'invalid core energy window')
    ap.require(ap.ad.finite(novelty_threshold) and 0.0 <= novelty_threshold <= 1.0,
               'invalid novelty threshold')
    common, roster = ap.protocol(root, split)
    ids = ap.verify(source, digest, common)
    ap.require(ids == list(roster), 'full split required')
    verify_suffix_bank(suffix_bank, suffix_seal, digest, common, ids)
    params = dict(
        coverage_target=coverage_target,
        core_energy_window=core_energy_window,
        novelty_threshold=novelty_threshold,
    )
    jobs = [(t, roster[t], source, suffix_bank, params) for t in ids]
    if workers == 1:
        nested = list(map(measure, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            nested = list(pool.map(measure, jobs))
    rows = [row for group in nested for row in group]
    summary = summarize(split, rows)
    plan = dict(
        common,
        schema=SCHEMA,
        runner=ap.sha(Path(__file__)),
        source=digest,
        suffix_seal=suffix_seal,
        audit=ap.sha(Path(asuf.__file__)),
        policies=list(POLICIES),
        params=dict(
            min_width=MIN_WIDTH,
            max_width=MAX_WIDTH,
            exclude_threshold=EXCLUDE_THRESHOLD,
            coverage_radius=COVERAGE_RADIUS,
            **params,
        ),
        workers=workers,
    )
    out.mkdir(mode=0o700)
    (out / 'plan.json').write_bytes(ap.encode(plan))
    (out / 'trials.csv').write_bytes(ap.table(rows))
    (out / 'summary.csv').write_bytes(ap.table(summary))
    seal = ap.encode({p.name: ap.sha(p) for p in out.iterdir()})
    (out / 'seal.json').write_bytes(seal)
    return ap.ad.sha256(seal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='coop-csa-20261228 root directory')
    parser.add_argument('source', type=Path, help='sealed CH34 adaptive_panel directory')
    parser.add_argument('suffix_bank', type=Path, help='sealed CH34 adaptive_suffix directory')
    parser.add_argument('out', type=Path, help='fresh output directory')
    parser.add_argument('--split', choices=ap.SIZES, required=True)
    parser.add_argument('--digest', required=True, help='SHA-256 of source/seal.json')
    parser.add_argument('--suffix-seal', required=True, help='SHA-256 of suffix_bank/seal.json')
    parser.add_argument('--workers', type=int, default=1, choices=range(1, ap.MAX_WORKERS + 1))
    parser.add_argument('--coverage-target', type=float, default=COVERAGE_TARGET)
    parser.add_argument('--core-energy-window', type=float, default=CORE_ENERGY_WINDOW)
    parser.add_argument('--novelty-threshold', type=float, default=NOVELTY_THRESHOLD)
    args = vars(parser.parse_args())
    print(run(**args))


if __name__ == '__main__':
    main()
