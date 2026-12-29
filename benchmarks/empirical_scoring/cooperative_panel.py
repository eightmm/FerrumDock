"""Audit Panel v2 search-policy shards; paired common-output statistics only."""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from search_policy_comparison import (ADAPTIVE_BFGS, LEGACY_PROPOSALS, ARMS, COMPLETE_STATUSES, COOPERATIVE, CROSSOVER_RE,
    CSA_VARIANTS, FRAGMENT_RE, HEAVY_FRAGMENT_RE, PARTIAL_RE, FEEDBACK_RE, E4_ANNEAL, FACTORIAL_ARMS, ISLANDS, ISLAND_CONTROLS, MULTI_EPOCH_ARMS, PROPOSALS,
    load_records, require, validate_records)
from run_frozen_ablation import bootstrap_ci_pp

BASE = (FACTORIAL_ARMS[3], COOPERATIVE, 'coop_re8', CROSSOVER_RE)
EPOCHS = (ARMS[0], *MULTI_EPOCH_ARMS, E4_ANNEAL)
ISLAND_PANEL = (FACTORIAL_ARMS[3], *ISLANDS)
SEEDS = list(range(42,47))


def read_panel(root, fixtures, ids, local=128):
    require({p.stem for p in root.glob('*.jsonl')} == set(ids), 'incomplete panel or unexpected shards')
    protocol = None
    panel = {}
    for code in ids:
        audit = validate_records(load_records(root / (code+'.jsonl'))[0])
        p = dict(audit['protocol'])
        require(p.pop('complexes') == [code] and p['seeds'] == SEEDS and p['repeats'] == 1 and
                audit['mode']=='evaluations' and audit['budgets']==[32768] and p['starts']==16 and
                p['local_evaluations']==p['local_max_iterations']==local and p['top_k']==9 and
                p['backend']=='single_thread_cpu_fp64_vina_grid' and
                p['optimizer']=='opt00_bfgs_armijo_frozen_exploratory_baseline', code+': protocol drift')
        if protocol is None:
            protocol = p
            allowed = (BASE, BASE[:3]+(FEEDBACK_RE,), BASE+CSA_VARIANTS[:2], BASE+CSA_VARIANTS[:3], BASE+CSA_VARIANTS,
                       BASE+(FRAGMENT_RE,HEAVY_FRAGMENT_RE), BASE+(FRAGMENT_RE,PARTIAL_RE),
                       EPOCHS, ISLAND_PANEL, ISLAND_PANEL[:-1], ISLAND_PANEL[:4], (*ISLAND_PANEL[:3],ISLANDS[6]),
                       (ARMS[0],*LEGACY_PROPOSALS), (ARMS[0],ADAPTIVE_BFGS),
                       (ARMS[0],'mc-stale-depth-v1',ADAPTIVE_BFGS), (ARMS[0],*PROPOSALS)) if local==128 else ((ARMS[0],MULTI_EPOCH_ARMS[1]),BASE)
            require(audit['arms'] in allowed, 'unrecognized contrast')
            panel = {arm:{} for arm in audit['arms']}
        require(p==protocol, code+': mixed protocols')
        for name,digest in audit['fixtures'][code]['input_sha256'].items():
            require(hashlib.sha256((fixtures/code/name).read_bytes()).hexdigest()==digest, code+': input drift')
        for r in audit['runs'].values():
            rows = panel[r['strategy']]
            key = code,r['seed']
            require(key not in rows and r['controller_matches_measured'], code+': duplicate or unverified effort')
            rows[key] = dict(r,fixture_torsions=audit['fixtures'][code]['active_torsions'])
    expected = {(c,s) for c in ids for s in SEEDS}
    require(all(set(rows)==expected for rows in panel.values()), 'incomplete target/seed denominator')
    return panel


def contrast(control, treatment, ids, metric):
    def hit(row):
        return int(row['status'] in COMPLETE_STATUSES and row['common_output'][metric])
    changes = [[hit(treatment[c,s])-hit(control[c,s]) for s in SEEDS] for c in ids]
    groups = [(sum(d),len(d)) for d in changes]
    low,high = bootstrap_ci_pp(groups,seed=20261226)
    return dict(gains=sum(d.count(1) for d in changes),losses=sum(d.count(-1) for d in changes),
                delta_pp=100*sum(d for d,_ in groups)/len(treatment),low_pp=low,high_pp=high)


def summarize(panel, ids, baseline=None):
    for arm, rows in panel.items():
        control = (CROSSOVER_RE if arm in CSA_VARIANTS else MULTI_EPOCH_ARMS[1] if arm==E4_ANNEAL
                   else ARMS[0] if arm in EPOCHS or arm in PROPOSALS else 'coop_re8')
        if arm in (HEAVY_FRAGMENT_RE,PARTIAL_RE):
            control = FRAGMENT_RE
        if ISLANDS[0] in panel:
            control = ISLAND_CONTROLS[ISLANDS.index(arm)] if arm in ISLANDS else arm
        if baseline is not None:
            control = arm
            reference = baseline[arm]
            require(all(row['cohort_sha256']==reference[k]['cohort_sha256'] for k,row in rows.items()),
                    'depth comparison start mismatch')
        else:
            reference = panel[control]
        output = dict(arm=arm,control=control,planned=len(rows),
                      noncomplete=sum(r['status'] not in COMPLETE_STATUSES for r in rows.values()),
                      joint_evals=sum(r['measured_joint_evaluations'] for r in rows.values()),
                      differing_effort_pairs=sum(r['measured_joint_evaluations']!=reference[k]['measured_joint_evaluations'] for k,r in rows.items()),
                      local_solves=sum(r['local_solves'] for r in rows.values()),
                      maximum_evaluations=sum(r['local_terminations'].get('MaximumEvaluations',0) for r in rows.values()),
                      local_errors=sum(r['local_errors'] for r in rows.values()),
                      median_search_ms=statistics.median(r['search_ms'] for r in rows.values()))
        if baseline is not None and tuple(panel)==BASE:
            for prefix,source in (('',rows),('control_',reference)):
                for field in ('search_joint_evaluations','reference_joint_evaluations','reference_evaluation_reserve'):
                    output[prefix+field] = sum(r['reference_stage'][field] for r in source.values())
                for field in ('proposals_attempted','unused_evaluation_cap'):
                    output[prefix+field] = sum(r[field] for r in source.values())
            output['control_joint_evals'] = sum(r['measured_joint_evaluations'] for r in reference.values())
        if ISLANDS[0] in panel:
            if ISLANDS[6] in panel:
                output['redistributed'] = sum(len(set((r.get('factorial_bank') or {}).get('hard_suffix',[])))>1
                                              for r in rows.values())
            output['nonsecond_donors'] = sum((r.get('factorial_bank') or {}).get('island_second_rank',0)>2 for r in rows.values())
        if FEEDBACK_RE in panel:
            for j,gap in enumerate((4,8,16)):
                output[f'sweeps_{gap}'] = sum((r.get('factorial_bank') or {}).get('feedback_sweeps',[0]*3)[j]
                                             for r in rows.values())
            for k in ('exchange_attempts','exchange_accepts','cross_joint_evaluations'):
                output[k] = sum((r.get('factorial_bank') or {}).get(k,0) for r in rows.values())
        if HEAVY_FRAGMENT_RE in panel:
            output['changed_cut'] = sum((r.get('factorial_bank') or {}).get('fragment_mask') !=
                                        (reference[k].get('factorial_bank') or {}).get('fragment_mask')
                                        for k,r in rows.items()) if arm==HEAVY_FRAGMENT_RE else 0
        if set(panel).intersection(PROPOSALS):
            fields = PROPOSALS if ADAPTIVE_BFGS in panel else LEGACY_PROPOSALS
            for field in fields.values():
                output[field] = sum((r.get('proposal_work') or {}).get(field,0) for r in rows.values())
        for key in ('crossover_attempted','crossover_installed','crossover_evaluations','restart_skips',
                    'bank_restarts_applied','bank_underfill','fresh_restarts_applied','progress_skips'):
            output[key] = sum((r.get('factorial_bank') or {}).get(key,0) for r in rows.values())
        for label,metric in [('top1','top1_success_2a'),('top9','topk_success_2a'),('joint1','top1_valid_success_2a')]:
            output[label] = sum(r['status'] in COMPLETE_STATUSES and r['common_output'][metric] for r in rows.values())
            if baseline is not None and tuple(panel)==BASE:
                output['control_'+label] = sum(r['status'] in COMPLETE_STATUSES and r['common_output'][metric]
                                               for r in reference.values())
            effect = contrast(reference,rows,ids,metric)
            output.update({label+'_'+k:v for k,v in effect.items()})
        yield output


def by_flexibility(panel, ids, baseline=None):
    """Exploratory strata only, with the entire split kept as the primary result."""
    first = next(iter(panel.values()))
    for code in ids:
        require(len({first[code,s]['fixture_torsions'] for s in SEEDS})==1, 'inconsistent flexibility')
    for label in ('all','0-7','8+'):
        selected = [c for c in ids if label=='all' or (first[c,SEEDS[0]]['fixture_torsions']>=8)==(label=='8+')]
        if not selected:
            continue
        def subset(group):
            return {arm:{(c,s):rows[c,s] for c in selected for s in SEEDS} for arm,rows in group.items()}
        for row in summarize(subset(panel),selected,subset(baseline) if baseline else None):
            yield dict(row,torsion_group=label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('shards','fixtures','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--split',choices=['dev','held_out'],default='dev')
    parser.add_argument('--by-flexibility',action='store_true',help='also report 0–7 and ≥8 active torsion strata')
    parser.add_argument('--depth',type=int,choices=(64,128,192),default=128)
    parser.add_argument('--baseline128',type=Path,help='fixed 128 epoch panel; required for local depth contrasts')
    args = parser.parse_args()
    if (args.depth!=128) != bool(args.baseline128):
        parser.error('depth 64 or 192 requires --baseline128, standalone 128 forbids it')
    targets = json.loads((Path(__file__).resolve().parents[1]/'panel_v2/manifest.json').read_text())['targets']
    ids = sorted(k for k,v in targets.items() if v['split']==args.split)
    require(len(ids)=={'dev':82,'held_out':39}[args.split], 'unexpected panel roster')
    baseline = None
    if args.baseline128:
        require((args.shards/'binary.sha256').read_bytes()==(args.baseline128/'binary.sha256').read_bytes() and
                hashlib.sha256((args.baseline128/'bench').read_bytes()).hexdigest()==(args.shards/'binary.sha256').read_text().strip(),
                'depth comparison binary mismatch')
        baseline = read_panel(args.baseline128,args.fixtures,ids)
        require(tuple(baseline)==EPOCHS, 'depth comparison requires the complete epoch panel')
    report = by_flexibility if args.by_flexibility else summarize
    panel = read_panel(args.shards,args.fixtures,ids,args.depth)
    require(not baseline or tuple(panel)==(ARMS[0],MULTI_EPOCH_ARMS[1]), 'expected epoch depth controls')
    rows = list(report(panel,ids,baseline))
    for r in rows:
        r.update(split=args.split,local_cap=args.depth,control_local_cap=128)
    with args.output.open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r['arm'],r['noncomplete'],r['joint_evals'],r['top1'],r['top9'],r['top1_delta_pp'],r['top1_low_pp'],r['top1_high_pp'])


if __name__=='__main__':
    main()
