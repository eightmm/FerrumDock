"""Post-stop CH35 audit. Regenerate full banks only for sealed early stops."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import json
from pathlib import Path
import adaptive_panel as ap


def measure(job):
    import pool_depth as pd
    target, smiles, source, bank, generate = job
    pd.lib.pi.load_backend()
    prefix = json.loads((source/f'{target}.json').read_bytes())
    if len(prefix) < ap.CAP:
        if generate:
            pd.generate((target, smiles, bank))
        rows = json.loads((bank/f'{target}.json').read_bytes())
        ap.require(len(rows) == ap.CAP and ap.encode(prefix) == ap.encode(rows[:len(prefix)]),
                   f'{target}: regenerated prefix drift')
    else:
        rows = prefix
    mol, perms = pd.symmetry(smiles)
    stream = ap.samples(rows, mol.GetNumHeavyAtoms())
    rmsd = functools.partial(pd.lib.symmetry_rmsd, automorphisms=perms)
    result = ap.ad.replay(target, mol, iter(stream), rmsd)
    ap.require(result['attempts'] == len(prefix), f'{target}: prefix stop drift')
    return result


def audit(root, source, digest, split, out, workers, replay=None, seal=None):
    ap.require(1 <= workers <= ap.MAX_WORKERS and bool(replay)==bool(seal), 'invalid replay or workers')
    common, roster = ap.protocol(root, split)
    ids = ap.verify(source, digest, common)
    ap.require(ids == list(roster), 'full split required')
    plan = dict(common, source=digest, audit=ap.sha(Path(__file__)))
    bank = replay or out
    if replay:
        ap.require(ap.sha(bank/'seal.json') == seal and json.loads((bank/'plan.json').read_bytes()) == plan,
                   'suffix seal or plan drift')
        hashes = json.loads((bank/'seal.json').read_bytes())
        ap.require(hashes == {p.name:ap.sha(p) for p in bank.iterdir() if p.name != 'seal.json'},
                   'suffix content drift')
    out.mkdir(mode=0o700)
    (out/'plan.json').write_bytes(ap.encode(plan))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(measure, [(t, roster[t], source, bank, not replay) for t in ids]))
    summary = dict(split=split, **ap.ad.summarize(rows))
    for name, values in [('trials.csv',rows), ('summary.csv',[summary])]:
        data = ap.table(values)
        if replay:
            ap.require(data == (bank/name).read_bytes(), 'suffix report drift')
        (out/name).write_bytes(data)
    (out/'seal.json').write_bytes(ap.encode({p.name:ap.sha(p) for p in out.iterdir()}))
    return ap.sha(out/'seal.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','source','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--split', choices=ap.SIZES, required=True)
    parser.add_argument('--digest', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--seal')
    print(audit(**vars(parser.parse_args())))
