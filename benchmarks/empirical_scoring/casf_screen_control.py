"""CASF bundled AutoDock Vina scores, NOT a FerrumDock screen or official CASF endpoint."""
import argparse
import math
from collections import Counter
from pathlib import Path
import re
from statistics import mean

from casf_native import atomic_json, digest, require, roster
from screening_metrics import summarize

TARGETS = '7e279ad25e24cc17f4a0fc715aa3ab927f48884829e43acb02bfdd2df53306d9'


def best_scores(lines, codes, poses=100):
    counts, best, seen = Counter(), {}, set()
    for line in lines:
        name, value = line.split()
        match = re.fullmatch(r'([a-z0-9]{4})_ligand_([0-9]+)', name)
        require(match and match[1] in codes, 'unknown pose')
        code = match[1]
        key = code, int(match[2])
        score = float(value)
        require(key not in seen and math.isfinite(score), 'duplicate or nonfinite pose')
        seen.add(key)
        counts[code] += 1
        best[code] = min(score, best.get(code,score))
    require(counts==Counter({c:poses for c in codes}), 'incomplete pose panel')
    return best


def metrics(best, binders):
    require(binders <= best.keys(), 'unknown binder')
    result = summarize(list(best.values()),[c in binders for c in best])
    return {k:result[k] for k in ('roc_auc','average_precision','bedroc','active_fraction')} | result['ef']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    codes = set(roster(args.root))
    root = args.root/'power_screening'
    index = root/'TargetInfo.dat'
    require(digest(index)==TARGETS, 'unknown target list')
    folder = root/'examples/AutodockVina'
    rows, sources = [], {}
    for line in index.read_text().splitlines():
        if line.startswith('#'):
            continue
        target,*ids = line.split()
        binders = set(ids)
        require(target not in sources and target in binders and len(binders)==len(ids), 'target drift')
        path = folder/f'{target}_score.dat'
        sources[target] = digest(path)
        with path.open() as f:
            require(next(f).split()==['#code_ligand_num','score'], 'unexpected header')
            best = best_scores(f,codes)
        require(digest(path)==sources[target], 'input drift')
        rows.append(metrics(best,binders))
    require(len(rows)==57,'wrong target count')
    args.out.mkdir()
    atomic_json(args.out/'inputs.private.json',sources)
    atomic_json(args.out/'summary.json',dict(source='CASF-2016 bundled AutodockVina example only',
        targets=len(rows),ligands=len(codes),poses_per_pair=100,script=digest(__file__),
        inputs=digest(args.out/'inputs.private.json'),target_info=TARGETS,
        metrics_script=digest(Path(__file__).with_name('screening_metrics.py')),
        macro_mean={k:mean(row[k] for row in rows) for k in rows[0]}))


if __name__=='__main__':
    main()
