"""Replay fixed-pose screening with Vina score-only torsion normalization, no fitting."""
import argparse
import json
from pathlib import Path
import numpy as np

from casf_native import atomic_json, digest, require
from casf_report import collect
from casf_screen_control import TARGETS, metrics
from casf_docking import score_rows


def contrast(scores, divisors, active):
    require(scores.keys()<=divisors.keys() and all(np.isfinite(divisors[c]) and divisors[c]>=1 for c in scores),
            'invalid divisor')
    labels = active & scores.keys()
    if not 0<len(labels)<len(scores):
        return None
    return metrics(scores,labels),metrics({k:v/divisors[k] for k,v in scores.items()},labels)


def aggregate(pairs):
    require(len(pairs)>=2,'insufficient paired targets')
    draws = np.random.default_rng(20261226).integers(len(pairs),size=(10000,len(pairs)))
    out = {}
    for key in pairs[0][0]:
        a,b = np.array([[left[key],right[key]] for left,right in pairs]).T
        ci = np.percentile((b-a)[draws].mean(axis=1),[2.5,97.5])
        out[key] = dict(inter=float(a.mean()),score_only=float(b.mean()),delta=float((b-a).mean()),ci95=ci.tolist())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','native','screen','out'):
        p.add_argument(k,type=lambda v:Path(v).resolve())
    args = p.parse_args()
    rows,_ = collect(args.root,args.native)
    native = digest(args.native/'summary.json')
    index = args.root/'power_screening/TargetInfo.dat'
    require(digest(index)==TARGETS,'target drift')
    targets = [s.split() for s in index.read_text().splitlines() if not s.startswith('#')]
    summary = json.loads((args.screen/'summary.json').read_text())
    divisors = {}
    for row in rows:
        if row['vina'] is not None:
            c = row['code']
            fields = json.loads((args.native/c/'result.json').read_text())['scores']['vina']
            d = fields['conformational_divisor']
            require(abs(d-1-.05846*fields['vina_effective_torsions'])<1e-10 and
                    abs(fields['intermolecular']/d-row['vina'])<1e-10,'native reporting drift')
            divisors[c] = d
    pairs = []
    total = scored = known = retained = 0
    binary = None
    for (target,*ids),sha in zip(targets,summary['reports'],strict=True):
        folder = args.screen/target
        require(sha==digest(folder/'summary.json'),'target receipt drift')
        sub = json.loads((folder/'summary.json').read_text())
        require(sub['plan']==digest(folder/'plan.json') and sub['attempts']==digest(folder/'attempts.jsonl'),
                'attempt drift')
        plan = json.loads((folder/'plan.json').read_text())
        if binary is None:
            binary = plan['binary']
        require(plan['binary']==binary and plan['native']==native and plan['target']==target and
                plan['index']==TARGETS,'incompatible panel')
        scores = {}
        for row,line in zip(rows,(folder/'attempts.jsonl').read_text().splitlines(),strict=True):
            total += 1
            rec = json.loads(line)
            code = row['code']
            require(rec['code']==code,'ligand drift')
            if rec['status']!='scored':
                require(rec['status']=='failed','invalid status')
                continue
            path = folder/f'{code}.stdout'
            require(rec['returncode']==0 and digest(path)==rec['stdout'] and
                    digest(args.root/'decoys_screening'/target/f'{target}_{code}.mol2')==rec['input'],
                    'score or input drift')
            raw = score_rows(path.read_text(),range(100),None)['vina_inter']
            scores[code] = min(raw.values())
            require(scores[code]==rec['best']['vina_inter'],'minimum drift')
        known += len(ids)
        retained += len(set(ids)&scores.keys())
        scored += len(scores)
        pair = contrast(scores,divisors,set(ids))
        if pair:
            require(pair[0]==sub['available_only']['vina_inter'],'raw metrics drift')
            pairs.append(pair)
    counts = dict(total=total,scored=scored,binders=known,scored_binders=retained,defined=len(pairs))
    require(all(summary[k]==v for k,v in counts.items()),'coverage drift')
    args.out.mkdir()
    atomic_json(args.out/'summary.json',dict(**counts,metrics=aggregate(pairs),native=native,
        screen=digest(args.screen/'summary.json'),binary=binary,script=digest(__file__)))
    return 3 if total!=scored else 0


if __name__=='__main__':
    raise SystemExit(main())
