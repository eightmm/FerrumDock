"""Compare starting geometry on sealed Ensemble64 inputs; no receptor or pose labels."""
import argparse
import functools
import itertools
import json
import statistics as stats
from pathlib import Path

from ensemble64 import ROOT, symmetry, require
from conf33 import sha, save
import fdprep_state_library as lib
import fdprep_diversity as hy


def pareto8(energies, rmsd):
    """Epsilon constraint: buy lower strain with at most 10% local separation loss."""
    import math
    require(energies and all(map(math.isfinite, energies)) and energies==sorted(energies), 'invalid energies')
    chosen = [0]
    nearest = {i:math.inf for i in range(1,len(energies)) if energies[i]<=energies[0]+10}
    while nearest and len(chosen)<8:
        for i in nearest:
            d = rmsd(i,chosen[-1])
            require(math.isfinite(d) and d>=0.5, 'expected a deduplicated library')
            nearest[i] = min(nearest[i], d)
        floor = 0.9*max(nearest.values())
        pick = min((i for i in nearest if nearest[i]>=floor),key=lambda i:(energies[i],-nearest[i],i))
        chosen.append(pick)
        del nearest[pick]
    return chosen


def measure(v):
    from rdkit.Chem import TorsionFingerprints as tf
    mol, perms = symmetry(v['smiles'])
    choices = v['selected']
    xyz = [c['coords'] for c in choices]
    energies = [c['energy'] for c in choices]
    require(energies == sorted(energies), 'unsorted pool')
    encode = hy.descriptor(mol)
    features = [encode(x) for x in xyz]
    rmsd = functools.partial(lib.symmetry_rmsd, automorphisms=perms)
    hybrid = list(hy.select(mol, energies, xyz, rmsd, 8, 0.5))
    eligible = [i for i, e in enumerate(energies) if e <= energies[0]+10]
    arms = dict(first8=sorted(eligible, key=lambda i: choices[i]['seed'])[:8],
                energy8=list(dict.fromkeys(v['arms']['energy8'])),
                diverse8=list(dict.fromkeys(v['arms']['diverse8'])), hybrid8=hybrid,
                pareto8=pareto8(energies,lambda i,j:rmsd(xyz[i],xyz[j])))
    for name, ids in arms.items():
        require(len(set(ids)) == min(8, len(eligible)) and set(ids) <= set(eligible), 'eligibility drift')
        pairs = list(itertools.combinations(ids, 2))
        ds = [rmsd(xyz[a], xyz[b]) for a, b in pairs]
        row = dict(policy=name, distinct=len(ids), indices=';'.join(map(str, ids)),
                   mean_energy_above_min=stats.mean(energies[i]-energies[0] for i in ids),
                   min_rmsd=min(ds, default=None), mean_rmsd=stats.mean(ds) if ds else None)
        for k, key in enumerate(('mean_chain_tfd', 'mean_ring_tfd')):
            row[key] = (stats.mean(tf.CalculateTFD(features[a][k], features[b][k]) for a,b in pairs)
                        if pairs and features[0][k] else None)
        yield row


def run(root, out):
    lib.pi.load_backend()
    out.mkdir()
    rows, hashes = [], {}
    manifest = ROOT/'benchmarks/panel_v2/manifest.json'
    roster = json.loads(manifest.read_text())['targets']
    for folder, primary, split, count in [('expand1','gpu2','dev',82), ('expand-held1','gpu1','held_out',39)]:
        seen = set()
        for part in (primary, 'hgpu1'):
            src = root/folder/part
            digest = sha(src/'plan.json')
            require(digest == json.loads((src/'all.seal.json').read_text())['plan'], 'plan changed')
            hashes[f'{folder}/{part}'] = digest
            plan = json.loads((src/'plan.json').read_text())
            require(plan.get('split', 'dev') == split and plan['panel'] == sha(manifest)
                    and all(roster[t]['split']==split for t in plan['prepared'])
                    and not seen.intersection(plan['prepared']), 'split drift')
            seen.update(plan['prepared'])
            for target, v in plan['prepared'].items():
                rows.extend(dict(target=target, split=split, **r) for r in measure(v))
        require(len(seen)==count, 'incomplete split')
    save(out/'targets.csv', rows)
    summary = []
    for split in ('dev','held_out','all'):
        for name in dict.fromkeys(r['policy'] for r in rows):
            sub = [r for r in rows if r['policy']==name and (split=='all' or r['split']==split)]
            full = [r for r in sub if r['distinct']==8]
            result = dict(split=split, policy=name, targets=len(sub), full8=len(full))
            for metric in ('min_rmsd','mean_rmsd','mean_energy_above_min','mean_chain_tfd','mean_ring_tfd'):
                vals = [r[metric] for r in full if r[metric] is not None]
                result[metric+'_n'] = len(vals)
                result['median_'+metric] = stats.median(vals) if vals else None
            summary.append(result)
    save(out/'summary.csv', summary)
    (out/'receipt.json').write_text(json.dumps(dict(inputs=hashes, policy=hy.POLICY,
        selector=sha(Path(hy.__file__)), analysis=sha(Path(__file__)), targets=sha(out/'targets.csv'), summary=sha(out/'summary.csv'))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    opts = parser.parse_args()
    run(opts.root, opts.out)
