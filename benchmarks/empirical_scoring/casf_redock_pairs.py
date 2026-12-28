"""Paired, target-clustered contrasts for two fully evaluated holo search arms."""
import argparse
import json
from pathlib import Path
from statistics import median

from casf_redock_report import bootstrap_target_cluster_ci, digest, require, search_flags, SEEDS


def load(search, report):
    plan, run, result = [json.loads(p.read_text()) for p in
                         (search/'plan.json', search/'summary.json', report/'summary.json')]
    trials = report/'trials.private.jsonl'
    attempts = search/'attempts.jsonl'
    require(result['search']==digest(search/'summary.json') and run['plan']==digest(search/'plan.json')
            and run['attempts']==digest(attempts) and result['trials']==digest(trials), 'receipt drift')
    rows = list(map(json.loads,trials.read_text().splitlines()))
    jobs = list(map(json.loads,attempts.read_text().splitlines()))
    keys = [(r['code'],r['seed']) for r in rows]
    require(len(rows)==run['completed']==run['attempted']==result['evaluated'] and rows and
            keys==[(j['code'],j['seed']) for j in jobs] and len(set(keys))==len(rows) and
            set(keys)=={(c,s) for c in plan['boxes'] for s in SEEDS} and
            all(r['status']=='evaluated' for r in rows) and all(j['status']=='completed' for j in jobs),
            'incomplete or duplicate trials')
    require(plan['flags']==search_flags(result['chains'],result['local_evals']) and
            plan['seeds']==list(SEEDS) and run['planned']==len(rows)+len(plan['missing'])*len(SEEDS),
            'budget or denominator drift')
    effort = sum(j['effort']['total_evaluations'] for j in jobs)
    require(run['completed_evaluations']==effort, 'effort drift')
    return ({k:plan[k] for k in ('binary','native','boxes','missing','seeds')}, rows,
            dict(chains=result['chains'],local_evals=result['local_evals'],planned=run['planned'],
                 evaluated=len(rows),evaluations=effort,workers=plan['workers'],
                 median_trial_s=median(j['wall_s'] for j in jobs),report=digest(report/'summary.json')))


def paired(a,b,key,endpoint):
    groups = {}
    gains = losses = left = right = 0
    for x,y in zip(a,b,strict=True):
        require(all(x[k]==y[k] for k in ('code','seed','target','dof','automorphisms')), 'pair drift')
        u,v = x[key][endpoint],y[key][endpoint]
        require(type(u) is bool and type(v) is bool,'invalid hit')
        gains += v and not u
        losses += u and not v
        left += u
        right += v
        delta,n = groups.get(x['target'],(0,0))
        groups[x['target']] = (delta+v-u,n+1)
    require(len(groups)>1,'insufficient target groups')
    return dict(left=left,right=right,gains=gains,losses=losses,targets=len(groups),
                delta_pp=100*(right-left)/len(a),ci95_pp=bootstrap_target_cluster_ci(
                    [groups[t] for t in sorted(groups)],seed=20261226))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','base_report','candidate','candidate_report','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    p,a,left = load(args.base,args.base_report)
    q,b,right = load(args.candidate,args.candidate_report)
    require(p==q,'input or binary drift')
    result = dict(base=left,candidate=right)
    for key in ('sym','direct'):
        result[key] = {k:paired(a,b,key,k) for k in ('input1','top1','top3','top9','pool')}
    with args.out.open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)
    print(result['sym']['top1'])


if __name__=='__main__':
    main()
