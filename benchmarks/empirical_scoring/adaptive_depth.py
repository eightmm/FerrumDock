"""Replay adaptive generation on the sealed depth512-1 development pilot.

Pass the coop-csa-20261228 root and a fresh output directory. The 32-attempt
prefix establishes a baseline. Stop after two successive doubling intervals
with at most 0.01 kcal/mol cumulative floor improvement and no new eligible
shape beyond 1 Å of the previous bank. Both banks use the current prefix's
10 kcal/mol window. Empty intervals reset the streak. No minimum output width
is imposed on rigid ligands.

After stopping, measure coverage on successful suffix attempts inside the
512-attempt window, counting repeats. Compare the frozen prefix selection
and the 512 selection on those same samples. Empty suffixes have no rate.
Savings count generation attempts, not time. This is a development replay.
"""
import argparse
import functools
import json
import math
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import fdprep_diversity as hy
import fdprep_relax as relax
from meeko_offline import sha256


# Anchor the manifest itself, so replacing an attempt and resealing fails too.
PILOT_SEAL = '68081e09be9daf4d733dfdd8b33cc0879c0b19b76fac27e03b1b9a19a8432bba'
DEPTHS = (32, 64, 128, 256, 512)
FLOOR_TOL = 0.01
RADIUS = 1.0


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_seal(source):
    seal = source / 'seal.json'
    require(sha256(seal.read_bytes()) == PILOT_SEAL, 'unexpected depth512-1 seal')
    files = json.loads(seal.read_text())
    require({p.name for p in source.iterdir()} == set(files) | {seal.name},
            'incomplete or unexpected pilot files')
    for name, digest in files.items():
        require(sha256((source / name).read_bytes()) == digest, f'changed pilot file: {name}')


def pilot_inputs(root, pd):
    source = root / 'depth512-1'
    verify_seal(source)
    plan = pd.read(source / 'plan.json')
    modules = (pd.lib, pd.relax, pd.states, pd.hy)
    require(plan['modules'] == {Path(m.__file__).name: pd.sha(Path(m.__file__)) for m in modules}
            and plan['runner'] == pd.sha(Path(pd.__file__)), 'pilot source drift')
    require(plan['versions'] == pd.lib.pi.PINNED and plan['depths'] == list(pd.DEPTHS)
            and tuple(pd.DEPTHS[-len(DEPTHS):]) == DEPTHS, 'pilot protocol drift')
    pd.lib.pi.load_backend()
    panel = pd.ROOT / 'benchmarks/panel_v2/manifest.json'
    meta = pd.read(panel)['targets']
    roster = {}
    for name, digest in plan['inputs'].items():
        src = root / 'expand1' / name
        require(pd.sha(src / 'plan.json') == digest == pd.read(src / 'all.seal.json')['plan'],
                f'changed source plan: {name}')
        shard = pd.read(src / 'plan.json')
        require(shard['panel'] == pd.sha(panel) and not roster.keys() & shard['prepared'].keys(),
                f'invalid source roster: {name}')
        roster.update(shard['prepared'])
    require(set(roster) == {t for t, v in meta.items() if v['split'] == 'dev'}
            and pd.pilot(roster) == plan['targets'], 'unexpected development cohort')
    return {t: roster[t]['smiles'] for t in plan['targets']}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def attempts(rows, heavy_atoms):
    """Keep failed attempts in the budget but outside the energy and shape banks."""
    require(len(rows) == DEPTHS[-1] and heavy_atoms > 0, 'invalid attempt count or graph')
    for i, row in enumerate(rows):
        label = f'invalid attempt {i + 1}'
        require(type(row['seed']) is int and row['seed'] == 3330 + i
                and row['small_ring'] is bool(i & 2) and row['random_coords'] is bool(i & 1), label)
        report = row['relaxation']
        require(report['method'] == relax.METHOD, label)
        if 'error' in row:
            require(isinstance(row['error'], str) and 'coords' not in row and 'sdf_sha256' not in row, label)
            yield None
            continue
        before, after = report['energy_before'], report['energy_after']
        require(report['converged'] is True and type(report['status']) is int and report['status'] == 0
                and report['error'] is None and finite(before) and finite(after)
                and after <= before + relax.ENERGY_TOLERANCE, label)
        xyz = row['coords']
        require(re.fullmatch('[0-9a-f]{64}', row['sdf_sha256']) and len(xyz) == heavy_atoms
                and all(len(p) == 3 and all(map(finite, p)) for p in xyz), label)
        yield after, xyz


def covered(xyz, bank, rmsd):
    for other in bank:
        distance = rmsd(xyz, other)
        require(math.isfinite(distance) and distance >= 0, 'invalid symmetry RMSD')
        if distance <= RADIUS:
            return True
    return False


def stop(stream, rmsd):
    """Consume only the chosen prefix. Return the decision and successful samples."""
    samples = []
    floor = anchor = math.inf
    streak = previous = 0
    for depth in DEPTHS:
        start = len(samples)
        for _ in range(depth - previous):
            sample = next(stream)
            if sample is not None:
                samples.append(sample)
                floor = min(floor, sample[0])
        cutoff = floor + hy.WINDOW
        bank = [xyz for energy, xyz in samples[:start] if energy <= cutoff]
        new = [xyz for energy, xyz in samples[start:] if energy <= cutoff]
        # Anchor the whole streak so two small improvements cannot mask a drift.
        if bank and new and anchor - floor <= FLOOR_TOL and all(covered(x, bank, rmsd) for x in new):
            streak += 1
        else:
            anchor, streak = floor, 0
        if streak == 2:
            break
        previous = depth
    return depth, streak, samples


def select(mol, samples, rmsd):
    energies = [e for e, _ in samples]
    coords = [x for _, x in samples]
    indices = hy.select(mol, energies, coords, rmsd, 8, 0.5)
    return [coords[i] for i in indices]


def replay(target, mol, stream, rmsd):
    depth, streak, prefix = stop(stream, rmsd)
    centers = select(mol, prefix, rmsd)
    # Only now may the evaluation access the held attempts.
    suffix = [row for row in stream if row is not None]
    full = prefix + suffix
    require(full, 'no converged attempts')
    floor = min(e for e, _ in full)
    prefix_floor = min((e for e, _ in prefix), default=None)
    held = [x for e, x in suffix if e <= floor + hy.WINDOW]
    control = select(mol, full, rmsd) if suffix else centers
    hits = sum(covered(x, centers, rmsd) for x in held)
    control_hits = sum(covered(x, control, rmsd) for x in held)
    return dict(target=target, attempts=depth, saved=DEPTHS[-1] - depth, stable_intervals=streak,
                failed=depth - len(prefix), suffix_failed=DEPTHS[-1] - depth - len(suffix),
                selected=len(centers), selected_512=len(control), floor_kcal_mol=prefix_floor,
                floor_512_kcal_mol=floor,
                energy_gap_kcal_mol=prefix_floor - floor if prefix else None,
                suffix_eligible=len(held), suffix_covered=hits, suffix_covered_512=control_hits,
                suffix_coverage=hits / len(held) if held else None,
                suffix_coverage_512=control_hits / len(held) if held else None)


def summarize(rows):
    budget = len(rows) * DEPTHS[-1]
    saved = sum(r['saved'] for r in rows)
    gaps = [r['energy_gap_kcal_mol'] for r in rows if r['energy_gap_kcal_mol'] is not None]
    held = [r for r in rows if r['suffix_eligible']]
    eligible = sum(r['suffix_eligible'] for r in held)
    summary = dict(targets=len(rows), early_stops=sum(r['saved'] > 0 for r in rows),
                   budget=budget, attempts=budget - saved, saved=saved, saved_fraction=saved / budget,
                   failed=sum(r['failed'] for r in rows), suffix_failed=sum(r['suffix_failed'] for r in rows),
                   selected=sum(r['selected'] for r in rows), selected_512=sum(r['selected_512'] for r in rows),
                   gap_n=len(gaps), median_gap_kcal_mol=statistics.median(gaps) if gaps else None,
                   max_gap_kcal_mol=max(gaps, default=None), suffix_targets=len(held), suffix_eligible=eligible)
    for tag in ('', '_512'):
        hits = sum(r['suffix_covered' + tag] for r in held)
        summary['suffix_covered' + tag] = hits
        summary['pooled_suffix_coverage' + tag] = hits / eligible if eligible else None
        summary['mean_target_suffix_coverage' + tag] = (
            statistics.mean(r['suffix_coverage' + tag] for r in held) if held else None)
    return summary


def generate_prefix(job):
    """Real early termination: do not read the archive or embed the suffix."""
    import pool_depth as pd
    pd.lib.pi.load_backend()
    target, smiles, out = job
    mol, perms = pd.symmetry(smiles)
    rmsd = functools.partial(pd.lib.symmetry_rmsd, automorphisms=perms)
    rows = []

    def stream():
        for i in range(DEPTHS[-1]):
            report = relax.attempt()
            row = dict(seed=3330+i, small_ring=bool(i & 2), random_coords=bool(i & 1), relaxation=report)
            rows.append(row)
            try:
                block = pd.states.embed(mol, row['seed'], small_ring=row['small_ring'],
                                        random_coords=row['random_coords'])
                block = relax.relax(block, mol, report)
                xyz = pd.lib._heavy_coords_from_sdf_block(block)
            except (ValueError, RuntimeError) as exc:
                row['error'] = str(exc)
                yield None
                continue
            row.update(coords=xyz, sdf_sha256=sha256(block))
            yield report['energy_after'], xyz

    depth, _, prefix = stop(stream(), rmsd)
    require(len(rows)==depth, 'generated beyond stop')
    centers = select(mol, prefix, rmsd)
    (out/f'{target}.json').write_text(json.dumps(rows, allow_nan=False))
    # SDF coordinates are tuples in memory but JSON arrays in the sealed pilot.
    return depth, [[list(point) for point in xyz] for xyz in centers]


def run(root, out, generate=False):
    import pool_depth as pd

    targets = pilot_inputs(root, pd)
    out.mkdir(mode=0o700)
    if generate:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=8) as pool:
            actual = dict(zip(targets, pool.map(generate_prefix, [(t,s,out) for t,s in targets.items()]), strict=True))
    rows = []
    for target, smiles in targets.items():
        mol, perms = pd.symmetry(smiles)
        rmsd = functools.partial(pd.lib.symmetry_rmsd, automorphisms=perms)
        raw = pd.read(root / 'depth512-1' / f'{target}.json')
        rows.append(replay(target, mol, attempts(raw, mol.GetNumHeavyAtoms()), rmsd))
        if generate:
            depth, centers = actual[target]
            require(depth == rows[-1]['attempts'] and pd.read(out/f'{target}.json') == raw[:depth],
                    'live generation diverged from frozen attempts')
            prefix = [x for i,x in enumerate(attempts(raw, mol.GetNumHeavyAtoms())) if i<depth and x is not None]
            require(centers == select(mol,prefix,rmsd), 'live selection drift')
    summary = summarize(rows)
    summary['live_prefix_verified'] = generate
    pd.save(out / 'trials.csv', rows)
    pd.save(out / 'summary.csv', [summary])
    (out / 'seal.json').write_text(json.dumps(dict(pilot_seal=PILOT_SEAL, runner=pd.sha(Path(__file__)),
                                                   outputs={p.name: pd.sha(p) for p in out.iterdir()})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--generate',action='store_true',help='also generate actual prefixes and verify every attempt')
    args = parser.parse_args()
    run(args.root, args.out, args.generate)
