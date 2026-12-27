"""Compare preparation policies on paired complexes, with a separate exposure audit."""
import argparse
from collections import Counter
import json
from pathlib import Path

from affinity_stats import paired_pearson, summarize
from casf_native import PROFILES, atomic_json, digest, require
from casf_report import collect


def contrast(a,b,profile):
    def arm(rows):
        return [dict(code=r['code'],target=r['target'],logKa=r['logKa'],score=r[profile]) for r in rows]
    x,y = arm(a),arm(b)
    result = paired_pearson(x,y)
    left = {r['code']:r['score'] for r in x if r['score'] is not None}
    right = {r['code']:r['score'] for r in y if r['score'] is not None}
    both = left.keys() & right.keys()
    require(result['matched']==len(both),'wrong paired count')
    result.update(lost=len(left.keys()-both),gained=len(right.keys()-both),
                  changed=sum(left[k]!=right[k] for k in both))
    for key,series in [('left',x),('right',y)]:
        for r in series:
            if r['code'] not in both:
                r['score'] = None
        result[key] = summarize(series)['global']
    return result


def strict_ids(folder,rows,root):
    plan = json.loads((folder/'summary.json').read_text())
    require(plan['inputs']==digest(folder/'inputs.private.json') and plan['audit']==digest(folder/'pairs.private.json'),
            'overlap proof changed')
    inputs = json.loads((folder/'inputs.private.json').read_text())
    data = json.loads((folder/'pairs.private.json').read_text())
    codes = {r['code'] for r in rows}
    require(len(inputs['casf'])==len(codes) and {t['pdb'] for t in inputs['casf']}==codes,'roster drift')
    for t in inputs['casf']:
        code = t['pdb']
        for key,suffix in [('protein_sha','protein.pdb'),('ligand_sha','ligand.mol2')]:
            require(t[key]==digest(root/'coreset'/code/f'{code}_{suffix}'),'overlap structure drift')
    require(not data['missing_train'] and not data['missing_test'],'incomplete evidence')
    excluded = set(data['exact_pdb_overlap']+data['exact_smiles_overlap']+data['same_murcko_scaffold'])
    excluded.update(t['target_id'] for t in data['seq_ratio_ge_0_30'])
    clean = codes-excluded
    require(clean==set(data['clean_strict_ids']) and len(clean)==plan['strict'],'strict split drift')
    dirty_targets = {r['target'] for r in rows if r['code'] not in clean}
    whole = {r['code'] for r in rows if r['target'] not in dirty_targets}
    require(len(whole)==5*plan['strict_whole_groups'],'incomplete groups')
    return {'strict':clean,'whole_groups':whole}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','left','right','overlap','out'):
        parser.add_argument(name,type=lambda s:Path(s).resolve())
    args = parser.parse_args()
    a, left = collect(args.root,args.left)
    b, right = collect(args.root,args.right)
    require(all(left[k]==right[k] for k in ('binary','prep','inputs','profiles','index','rdkit','meeko')),
            'unpaired chemistry or binary')
    splits = strict_ids(args.overlap,a,args.root)
    results = dict(binary=left['binary'],left=digest(args.left/'summary.json'),right=digest(args.right/'summary.json'),
                   overlap=digest(args.overlap/'summary.json'),script=digest(__file__),
                   paired={p:contrast(a,b,p) for p in PROFILES})
    for key,rows,run in [('first',a,args.left),('second',b,args.right)]:
        counts = Counter(json.loads((run/r['code']/'receptor/receipt.json').read_text())['modeled_heavy_atoms']
                         for r in rows if r['vina'] is not None)
        arm = dict(modeled_complexes=sum(v for k,v in counts.items() if k),
                   modeled_atoms=sum(k*v for k,v in counts.items()))
        for split,codes in splits.items():
            arm[split] = {p:summarize([dict(code=r['code'],target=r['target'],logKa=r['logKa'],score=r[p])
                                       for r in rows if r['code'] in codes]) for p in PROFILES}
        results[key] = arm
    args.out.mkdir()
    atomic_json(args.out/'summary.json',results)


if __name__=='__main__':
    main()
