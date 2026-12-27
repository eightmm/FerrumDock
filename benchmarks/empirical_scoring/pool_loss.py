"""Post-hoc Q24 selection diagnostics. No fitting, sampling or promotion."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from diversity31 import roster, write_csv
from frozen24 import CORE, TERMS, EXCLUDED, features, require, read, sha
from run_frozen_ablation import bootstrap_ci_pp


PIN = {20:'1f147b6255ad30c96e90e3797bc2d02acaa9e690ee987b9bd7bbc50a43a84421',
       32:'a5946e412f93939bc660732136724043004e3a1cb4cbf2ed85fbe587d343503b',
       50:'61e50bf6da7fe0ab5e0e5a3945b693c748026aba13ff29f95952c947b9f32770'}


def load(q):
    previous = None
    for width, expected in PIN.items():
        path = q/f'x{width}.npz'
        require(sha(path) == expected, 'unrecognized frozen bundle')
        with np.load(path, allow_pickle=False) as f:
            z = dict(f)
        require(sha(q/f'pool{width}/sealed.json') == str(z['seal_sha']), 'seal drift')
        require(z['terms'].tolist() == TERMS and z['ids'].shape == z['rmsd'].shape == (1540,width)
                and (z['ids'] >= 0).all() and (np.diff(np.sort(z['ids'],axis=1),axis=1)>0).all(), 'incomplete pool')
        excluded = np.isin(z['targets'], list(EXCLUDED))
        require(np.isposinf(z['rmsd'][excluded]).all() and np.isfinite(z['rmsd'][~excluded]).all()
                and (z['rmsd'] >= 0).all(), 'RMSD mask drift')
        if previous is None:
            rows = roster(q/'pool20', z)
        else:
            n = previous['ids'].shape[1]
            require(all(np.array_equal(z[k],previous[k]) for k in ('targets','seeds','charge_domain'))
                    and all(np.array_equal(z[k][:,:n],previous[k]) for k in ('ids','rmsd','x')), 'not nested')
        previous = z
    return rows, z


def classify(rms, order, excluded):
    if excluded:
        return 'identity_unresolved', None
    first = next((rank for rank,j in enumerate(order,1) if rms[j]<=2),None)
    if first is None:
        return 'absent20', None
    return ('top1_hit' if first==1 else 'ranking_loss'), first


def audit(q):
    rows,z = load(q)
    trials, gaps = [], []
    for i,r in enumerate(rows):
        root = q/'pool20'/str(r['part'])/'tasks'/r['task']
        require(not r['effort_mismatch'] and sha(root/'manifest.json')==r['manifest_sha']
                and sha(root/'empirical_pool.json')==r['pool_sha'], 'raw pool drift')
        m = read(root/'manifest.json')
        pool = read(root/'empirical_pool.json')
        cs = pool['candidates']
        x, order = features(cs)
        ids = z['ids'][i,:20]
        cfg = m['configuration']
        require(cfg['seed']==r['seed'] and cfg['cuda_mapping']=='ordered-pair-warp4-per-chain'
                and cfg['optimizer']=='opt00' and cfg['exhaustiveness']==1024 and cfg['mc_steps_per_chain']==30
                and cfg['local_max_evaluations']==128 and pool['pose_ranking']=='empirical-core-v1'
                and not pool['pb_clash_polish'] and np.array_equal(x,z['x'][i,:20])
                and [c['candidate_id'] for c in cs]==ids.tolist()
                and [p['candidate_id'] for p in m['poses']]==ids[order[:9]].tolist(), 'configuration or candidate drift')
        rms = z['rmsd'][i]
        label, first = classify(rms,order,r['target'] in EXCLUDED)
        a = order[0]
        effort = m['effort']
        trial = dict(target=r['target'],seed=r['seed'],category=label,first_hit_rank=first,
                     heavy=len(pool['heavy_serials']),dof=m['inputs']['ligand']['active_torsion_count'],
                     input1_id=int(ids[0]),g1_id=int(ids[a]),input1_hit=int(rms[0]<=2),g1_hit=int(rms[a]<=2),
                     first_hit_input=next((j+1 for j,v in enumerate(rms) if v<=2),None),
                     total_evaluations=effort['total_evaluations'],local_solves=effort['total_local_solves'],
                     failed=effort['failed_local_solves'],truncated=effort['truncated_local_solves'],
                     converged=effort['converged_local_solves'])
        trials.append(trial)
        if label!='ranking_loss':
            continue
        scores = np.add.accumulate(x*CORE,axis=1)[:,-1]
        for kind,b in [('first_hit',order[first-1]),('closest',int(rms[:20].argmin()))]:
            gaps.append(dict(target=r['target'],seed=r['seed'],choice=kind,rank=int(np.where(order==b)[0][0])+1,
                             selected_id=int(ids[a]),hit_id=int(ids[b]),selected_rmsd=rms[a],hit_rmsd=rms[b],
                             g1_gap=scores[b]-scores[a],rho_min_delta=cs[b]['rho_min']-cs[a]['rho_min'],
                             grid_delta=cs[b]['grid_energy']-cs[a]['grid_energy'],
                             **dict(zip(TERMS,x[b]-x[a],strict=True))))
    return trials, gaps


def summarize(trials,gaps):
    counts = Counter(t['category'] for t in trials)
    require(counts == dict(identity_unresolved=25,top1_hit=851,ranking_loss=472,absent20=192), 'classification drift')
    delta = [t['g1_hit']-t['input1_hit'] for t in trials]
    groups = [(sum(delta[i:i+5]),5) for i in range(0,len(delta),5)]
    wider = Counter('21-32' if t['first_hit_input'] and t['first_hit_input']<=32 else
                    '33-50' if t['first_hit_input'] else 'absent50' for t in trials if t['category']=='absent20')
    metrics = ['g1_gap','rho_min_delta','grid_delta',*TERMS]
    medians = {k:{metric:float(np.median([g[metric] for g in gaps if g['choice']==k])) for metric in metrics}
               for k in ('first_hit','closest')}
    strata = {}
    for key in ('heavy','dof'):
        for lo,hi in ([(0,20),(21,30),(31,10**6)] if key=='heavy' else [(0,3),(4,7),(8,10**6)]):
            subset = [t for t in trials if lo<=t[key]<=hi]
            strata[f'{key}_{lo}_{hi}'] = dict(counts=Counter(t['category'] for t in subset),
                **{k:sum(t[k] for t in subset) for k in ('local_solves','failed','truncated','converged','total_evaluations')})
    return dict(pinned_bundles=PIN, counts=counts, wider=wider, first_hits=Counter(t['first_hit_rank'] for t in trials
                if t['first_hit_rank']),medians_hit_minus_selected=medians,strata=strata,
                input_rank1=sum(t['input1_hit'] for t in trials),gains=delta.count(1),losses=delta.count(-1),
                delta_pp=100*sum(delta)/len(delta),ci95_pp=bootstrap_ci_pp(groups,seed=20261226),
                top1_given_coverage=counts['top1_hit']/(counts['top1_hit']+counts['ranking_loss']),
                total_evaluations=sum(t['total_evaluations'] for t in trials))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quality24',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    trials, gaps = audit(args.quality24)
    report = summarize(trials,gaps)
    args.out.mkdir()
    write_csv(args.out/'trials.csv',trials)
    write_csv(args.out/'contrasts.csv',gaps)
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['counts'],report['wider'],report['ci95_pp'])
