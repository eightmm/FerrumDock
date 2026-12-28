"""Fixed, untuned Vina H-bond site competition vs unmodified score-only Vina."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess

from affinity_stats import paired_pearson, summarize
from casf_native import atomic_json, digest, require
from casf_report import collect


def parse(text, reference):
    first,inter,intra,rotors = text.splitlines()
    v,alternative,divisor,n,total,excess,correction = map(float,first.split())
    require(all(map(math.isfinite,(v,alternative,divisor,n,total,excess,correction))) and
            abs(v-reference)<=1e-10 and divisor>=1 and n.is_integer() and
            0<=excess<=total<=n and correction>=0 and
            abs(alternative-v-correction/divisor)<=1e-10, 'invalid Vina competition decomposition')
    names = ('gauss1','gauss2','repulsion','hydrophobic','hydrogen_bond')
    weights = (-.035579,-.005156,.840245,-.035069,-.587439)
    terms = {}
    for expected,line in [('inter',inter),('intra',intra)]:
        key,*fields = line.split()
        energy,oracle,*raw = map(float,fields)
        require(key==expected and len(raw)==5 and all(math.isfinite(x) and x>=0 for x in raw),
                'invalid pair terms')
        reconstructed = math.fsum(w*x for w,x in zip(weights,raw,strict=True))
        require(abs(energy-oracle)<=1e-10 and abs(energy-reconstructed)<=1e-10,'oracle or term drift')
        if key=='inter':
            require(abs(v-energy/divisor)<=1e-10 and total<=raw[-1]+1e-10,'inter score drift')
        terms[key] = dict(energy=energy,oracle=oracle,reconstructed=reconstructed,raw=dict(zip(names,raw)))
    label,num = rotors.split()
    effective = float(num)
    require(label=='rotors' and effective>=0 and abs(divisor-(1+.05846*effective))<=1e-12 and
            abs(correction+weights[-1]*excess)<=1e-10,'rotor or correction drift')
    return dict(terms=terms,effective_rotors=effective,vina=v,competition=alternative,divisor=divisor,contacts=int(n),
                pair_sum=total,excess=excess,correction=correction)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','run','binary','out'):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    args = p.parse_args()
    rows,_ = collect(args.root,args.run)
    args.out.mkdir()
    plan = dict(binary=digest(args.binary),native=digest(args.run/'summary.json'),script=digest(__file__))
    atomic_json(args.out/'plan.json',plan)
    series = {'vina':[], 'competition':[]}
    counts = Counter()
    attempts = args.out/'attempts.jsonl'
    with attempts.open('x') as log:
        for row in rows:
            code = row['code']
            rec = dict(code=code,status='no_native',returncode=None)
            values = {}
            if row['vina'] is not None:
                cmd = [str(args.binary),*[str(args.run/code/k/f'{k}.fdmol') for k in ('receptor','ligand')],
                       '--vina-competition']
                rec.update(cmd=cmd,status='failed')
                try:
                    stdout = args.out/f'{code}.stdout'
                    with stdout.open('xb') as out,(args.out/f'{code}.stderr').open('xb') as err:
                        rec['returncode'] = subprocess.run(cmd,stdout=out,stderr=err,timeout=120).returncode
                    require(rec['returncode']==0,'score failed')
                    values = parse(stdout.read_text(),row['vina'])
                    rec.update(status='scored',values=values,stdout=digest(stdout))
                    counts['changed'] += values['excess']>0
                except (OSError,ValueError,subprocess.TimeoutExpired) as error:
                    rec['reason'] = str(error)
            counts[rec['status']] += 1
            for k,data in series.items():
                data.append(dict(code=code,target=row['target'],logKa=row['logKa'],score=values.get(k)))
            print(json.dumps(rec,allow_nan=False),file=log,flush=True)
    require(plan['binary']==digest(args.binary),'binary drift')
    result = {k:summarize(data) for k,data in series.items()}
    result.update(counts=counts,plan=digest(args.out/'plan.json'),attempts=digest(attempts),
                  delta=paired_pearson(series['vina'],series['competition']))
    atomic_json(args.out/'summary.json',result)
    return 3 if counts['scored']!=len(rows) else 0


if __name__=='__main__':
    raise SystemExit(main())
