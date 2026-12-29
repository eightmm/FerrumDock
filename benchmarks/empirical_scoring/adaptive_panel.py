"""CH34 live adaptive prefixes on the fixed Panel v2 development or held-out split.

ROOT is the coop-csa-20261228 directory. Use a fresh OUT for each command.
Generation prints the SHA-256 of seal.json. Retain that digest independently
and supply one --seal per source in the same order for replay. Replay checks
the saved decisions and selection against the actual prefixes without embedding.
Savings count skipped attempts relative to 512 per target, including failures
in the spent budget. No suffix, coverage, accuracy or wall-time comparison.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import functools
import io
from itertools import islice
import json
from pathlib import Path

import adaptive_depth as ad


PANEL = Path(__file__).resolve().parents[1] / 'panel_v2/manifest.json'
PANEL_SHA = '1e3efe273d3f11529335f95a720cebcac003a24024434ccb36332d29017624cb'
# Pin the actual prepared plans, including the separate retained stereo-H cohorts.
SOURCES = {
    'dev': {
        'expand1/gpu2': 'c963729b1f103be1daa46b57cfb37ce8a0c20ba34fa1c83b2ec0c3e11c649ad3',
        'expand1/hgpu1': '6fec08d0bd3d85112f429d014d8d1a7f064eae7334387f2dec2d77b1aa36d877',
    },
    'held_out': {
        'expand-held1/gpu1': '160318204027709b50950b50920cd2eb407777cf019bee136ae6eaa1a18cd204',
        'expand-held1/hgpu1': '5da27d1a9a177d650f0a35af744ff10d115b3792cccbbb6dac43fe2877e139fe',
    },
}
SIZES = {'dev': 82, 'held_out': 39}
CAP = ad.DEPTHS[-1]
MAX_WORKERS = 8
require = ad.require


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def sha(path):
    return ad.sha256(path.read_bytes())


def roster(root, split):
    require(split in SOURCES and sha(PANEL) == PANEL_SHA, 'invalid split or panel drift')
    meta = json.loads(PANEL.read_bytes())['targets']
    expected = {t for t, v in meta.items() if v['split'] == split}
    prepared = {}
    for name, digest in SOURCES[split].items():
        folder = root / name
        raw = (folder / 'plan.json').read_bytes()
        seal = json.loads((folder / 'all.seal.json').read_bytes())
        require(ad.sha256(raw) == digest == seal['plan'], f'changed source plan: {name}')
        plan = json.loads(raw)
        # The original dev primary predates the explicit split field.
        require(plan['panel'] == PANEL_SHA and plan.get('split', split) == split
                and not prepared.keys() & plan['prepared'].keys(), f'invalid source: {name}')
        prepared.update(plan['prepared'])
    require(len(expected) == SIZES[split] and prepared.keys() == expected, 'incomplete split roster')
    return {t: prepared[t]['smiles'] for t in sorted(expected)}


def protocol(root, split):
    import ensemble64
    import pool_depth as pd
    import strain33

    targets = roster(root, split)
    pd.lib.pi.load_backend()
    modules = (ad, pd, pd.lib, pd.lib.pi, pd.states, pd.relax, pd.hy, strain33, ensemble64)
    common = dict(schema='adaptive-panel-v1', runner=sha(Path(__file__)), split=split,
                  panel=PANEL_SHA, inputs=SOURCES[split], roster=list(targets),
                  roster_sha256=ad.sha256(encode(targets)), depths=list(ad.DEPTHS),
                  versions=pd.lib.pi.PINNED,
                  modules={Path(m.__file__).name: sha(Path(m.__file__)) for m in modules})
    return common, targets


def subset(ids, targets=None, shard=None):
    require(targets is None or shard is None, 'choose targets or a shard')
    if shard is not None:
        require(len(shard) == 2 and all(type(n) is int for n in shard), 'invalid shard')
        index, count = shard
        require(0 <= index < count <= len(ids), 'invalid shard')
        return ids[index::count]
    if targets is None:
        return ids
    require(targets and len(set(targets)) == len(targets) and set(targets) <= set(ids),
            'empty, duplicate or unknown targets')
    return [t for t in ids if t in targets]


def samples(rows, heavy_atoms):
    """Apply the pilot's attempt checks to a prefix without inventing suffix failures."""
    require(isinstance(rows, list) and len(rows) in ad.DEPTHS, 'invalid prefix length')
    fields = {'seed', 'random_coords', 'small_ring', 'relaxation'}
    for row in rows:
        require(isinstance(row, dict), 'invalid attempt')
        failed = 'error' in row
        require(row.keys() == fields | ({'error'} if failed else {'coords', 'sdf_sha256'}),
                'invalid attempt fields')
        report = row['relaxation']
        require(isinstance(report, dict) and report.keys() == ad.relax.attempt().keys()
                and report['error'] is None,
                'invalid relaxation report')
        if failed:
            require(isinstance(row['error'], str) and row['error'].strip(), 'missing failure reason')
            before, after, status = (report[k] for k in ('energy_before', 'energy_after', 'status'))
            require((before is None or ad.finite(before)) and (after is None or ad.finite(after))
                    and (status is None or type(status) is int and before is not None)
                    and (after is None or status is not None)
                    and report['converged'] is (None if status is None else status == 0),
                    'invalid failed relaxation')
        else:
            require(isinstance(row['coords'], list) and all(isinstance(p, list) for p in row['coords']),
                    'invalid coordinates')
    # attempts() checks the length of its input before yielding. Never yield padding.
    padded = rows + [None] * (CAP - len(rows))
    return list(islice(ad.attempts(padded, heavy_atoms), len(rows)))


def trial(job):
    import pool_depth as pd

    target, smiles, folder, generate = job
    path = folder / f'{target}.json'
    if generate:
        depth, centers = ad.generate_prefix((target, smiles, folder))
    else:
        pd.lib.pi.load_backend()
    mol, perms = pd.symmetry(smiles)
    raw = path.read_bytes()
    stream = samples(json.loads(raw), mol.GetNumHeavyAtoms())
    if not generate:
        rmsd = functools.partial(pd.lib.symmetry_rmsd, automorphisms=perms)
        try:
            depth, _, prefix = ad.stop(iter(stream), rmsd)
        except StopIteration as exc:
            raise ValueError(f'{target}: premature end of prefix') from exc
        centers = ad.select(mol, prefix, rmsd)
    require(depth == len(stream), f'{target}: attempts beyond stop')
    failed = stream.count(None)
    require(bool(centers) == (failed < depth) and len(centers) <= 8, f'{target}: invalid selection')
    return dict(target=target, attempts=depth, failed=failed, succeeded=depth-failed,
                saved=CAP-depth, selected=len(centers), centers_sha256=ad.sha256(encode(centers)),
                attempts_sha256=ad.sha256(raw))


def run_trials(targets, folder, generate, workers):
    jobs = [(t, smiles, folder, generate) for t, smiles in targets.items()]
    if workers == 1:
        return list(map(trial, jobs))
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return list(pool.map(trial, jobs))


def table(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def reports(common, rows):
    count = len(rows)
    budget = count * CAP
    attempts = sum(r['attempts'] for r in rows)
    failed = sum(r['failed'] for r in rows)
    summary = dict(split=common['split'], targets=count, split_targets=len(common['roster']),
                   complete=count == len(common['roster']), early_stops=sum(r['saved'] > 0 for r in rows),
                   all_failed=sum(r['succeeded'] == 0 for r in rows), budget=budget,
                   attempts=attempts, failed=failed, succeeded=attempts-failed,
                   saved=budget-attempts, saved_fraction=(budget-attempts)/budget)
    return {'trials.csv': table(rows), 'summary.csv': table([summary])}


def publish(out, plan, rows):
    for name, data in reports(plan, rows).items():
        (out / name).write_bytes(data)
    files = {p.name: sha(p) for p in out.iterdir()}
    seal = encode(files)
    (out / 'seal.json').write_bytes(seal)
    return ad.sha256(seal)


def generate(root, out, split, workers=1, targets=None, shard=None):
    require(type(workers) is int and 1 <= workers <= MAX_WORKERS, 'invalid worker count')
    common, roster = protocol(root, split)
    ids = subset(common['roster'], targets, shard)
    plan = dict(common, targets=ids, workers=workers, shard=list(shard) if shard else None)
    out.mkdir(mode=0o700)
    (out / 'plan.json').write_bytes(encode(plan))
    rows = run_trials({t: roster[t] for t in ids}, out, True, workers)
    return publish(out, plan, rows)


def verify(source, digest, common):
    raw = (source / 'seal.json').read_bytes()
    require(ad.sha256(raw) == digest, f'unexpected seal: {source}')
    files = json.loads(raw)
    plan = json.loads((source / 'plan.json').read_bytes())
    ids, shard, workers = plan['targets'], plan['shard'], plan['workers']
    require(type(workers) is int and 1 <= workers <= MAX_WORKERS
            and ids == subset(common['roster'], None if shard is not None else ids, shard)
            and encode(dict(common, targets=ids, shard=shard, workers=workers)) == encode(plan),
            f'invalid plan: {source}')
    names = {'plan.json', 'trials.csv', 'summary.csv'} | {f'{t}.json' for t in ids}
    require(files.keys() == names and {p.name for p in source.iterdir()} == names | {'seal.json'},
            f'incomplete or unexpected files: {source}')
    for name in names:
        path = source / name
        require(not path.is_symlink() and sha(path) == files[name], f'changed file: {path}')
    return ids


def replay(root, out, split, sources, seals, workers=1, partial=False):
    require(type(workers) is int and 1 <= workers <= MAX_WORKERS, 'invalid worker count')
    require(sources and len(sources) == len(seals), 'one seal required per source')
    common, roster = protocol(root, split)
    groups, seen = [], set()
    for source, digest in zip(sources, seals, strict=True):
        ids = verify(source, digest, common)
        require(not seen.intersection(ids), 'overlapping targets')
        seen.update(ids)
        groups.append((source, ids))
    require(partial or seen == roster.keys(), 'incomplete split. Use --partial for subsets')
    trials = {}
    for source, ids in groups:
        rows = run_trials({t: roster[t] for t in ids}, source, False, workers)
        for name, data in reports(common, rows).items():
            require((source / name).read_bytes() == data, f'replay mismatch: {source / name}')
        trials.update({row['target']: row for row in rows})
    ids = [t for t in roster if t in seen]
    plan = dict(common, targets=ids, sources=sorted(seals), workers=workers)
    out.mkdir(mode=0o700)
    (out / 'plan.json').write_bytes(encode(plan))
    return publish(out, plan, [trials[t] for t in ids])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    gen = commands.add_parser('generate')
    audit = commands.add_parser('replay')
    for cmd in (gen, audit):
        cmd.add_argument('root', type=Path)
        cmd.add_argument('out', type=Path)
        cmd.add_argument('--split', choices=SOURCES, required=True)
        cmd.add_argument('--workers', type=int, default=1, choices=range(1, MAX_WORKERS + 1))
    selection = gen.add_mutually_exclusive_group()
    selection.add_argument('--targets', nargs='+')
    selection.add_argument('--shard', nargs=2, type=int, metavar=('INDEX', 'COUNT'),
                           help='zero-based strided shard of the sorted split')
    audit.add_argument('sources', nargs='+', type=Path)
    audit.add_argument('--seal', dest='seals', action='append', required=True)
    audit.add_argument('--partial', action='store_true', help='allow an incomplete split')
    args = vars(parser.parse_args())
    mode = args.pop('mode')
    print(generate(**args) if mode == 'generate' else replay(**args))


if __name__ == '__main__':
    main()
