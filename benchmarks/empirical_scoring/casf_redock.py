"""CPU holo redocking diagnostic. Preserve crystal internal geometry; random MC starts.
No pose labels are supplied to search. Use private paths for all outputs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from casf_compare import box_for
from casf_native import atomic_json, digest, require
from casf_report import collect

SEEDS = (42,43,44,45,46)
FLAGS = ['--backend','cpu','--cpu-threads','1','--num-modes','9','--scoring','vina',
         '--optimizer','opt00','--search-strategy','mc','--exhaustiveness','8',
         '--mc-steps','30','--local-evals','128','--pose-ranking','empirical-core-v1',
         '--dump-empirical-pool']
ARTIFACTS = ('manifest.json','empirical_pool.json','poses.pdbqt','poses.sdf','scores.tsv')


def search_flags(chains,local_evals=128):
    require(type(chains) is int and type(local_evals) is int and
            (chains,local_evals) in ((8,128),(32,128),(32,32)), 'invalid redock budget')
    flags = FLAGS.copy()
    flags[flags.index('--local-evals')+1] = str(local_evals)
    flags[flags.index('--exhaustiveness')+1] = str(chains)
    return flags


def validate(m,pool,seed,chains=8,local_evals=128):
    cfg,e = m['configuration'],m['effort']
    expected = dict(seed=seed,backend='cpu',cpu_threads=1,optimizer='opt00',exhaustiveness=chains,
                    mc_steps_per_chain=30,local_max_evaluations=local_evals,num_modes=9,search_execution='host-mc')
    require(m['objective']['scoring_profile']=='vina' and m['objective']['reporting_mode']=='Docking'
            and cfg['empirical_policy'].startswith('empirical-core-v1;report=final-rank1-intra-v1;pool=20;'),
            'scoring or ranking policy drift')
    require(m['status']=='completed' and m['exit_code']==0 and not m['cuda_execution'] and
            all(cfg[k]==v for k,v in expected.items()), 'unexpected execution')
    require(e['chains_requested']==chains and e['mc_proposals_requested']==30*chains and e['total_evaluations']>0
            and 0<len(m['poses'])==e['num_modes_written']<=9,'missing modes or work')
    require(pool['pose_ranking']=='empirical-core-v1' and pool['pb_clash_polish'] is False and
            pool['pre_rmsd_cutoff']==2 and 0<len(pool['candidates'])<=20,'pool policy drift')
    ids = {(c['candidate_id'],c['chain_id'],c['proposal_index']) for c in pool['candidates']}
    seen = set()
    for rank,pose in enumerate(m['poses'],1):
        key = (pose['candidate_id'],pose['chain_id'],pose['proposal_index'])
        require(key in ids and key not in seen and pose['rank']==rank,'rank identity drift')
        seen.add(key)
    require(len(ids)==len(pool['candidates']),'duplicate pool candidates')
    return e


def launch(args,task):
    code,seed = task
    source = args.run/code
    dest = args.out/code/str(seed)
    dest.mkdir()
    output = dest/'out'
    cmd = [str(args.binary),'dock',*search_flags(args.chains,args.local_evals),'--seed',str(seed),'--box-json',str(dest.parent/'box.json'),
           '--receptor',str(source/'receptor/receptor.fdmol'),'--ligand',str(source/'ligand/ligand.fdmol'),
           '--out-dir',str(output)]
    row = dict(code=code,seed=seed,cmd=cmd,returncode=None,status='failed',stage='search')
    start = time.monotonic()
    try:
        with (dest/'stdout').open('xb') as out,(dest/'stderr').open('xb') as err:
            row['returncode'] = subprocess.run(cmd,stdout=out,stderr=err,timeout=300).returncode
        require(row['returncode']==0,'dock failed')
        row['stage'] = 'validate'
        values = [json.loads((output/f).read_text()) for f in ARTIFACTS[:2]]
        row['effort'] = validate(*values,seed,args.chains,args.local_evals)
        row['hashes'] = {f:digest(output/f) for f in ARTIFACTS}
        row['status'] = 'completed'
    except (OSError,ValueError,KeyError,subprocess.TimeoutExpired) as exc:
        row['error'] = str(exc)
    row['wall_s'] = time.monotonic()-start
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','run','binary','out'):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    p.add_argument('--workers',type=int,choices=range(1,9),default=4)
    p.add_argument('--chains',type=int,choices=(8,32),default=8)
    p.add_argument('--local-evals',type=int,choices=(32,128),default=128)
    args = p.parse_args()
    flags = search_flags(args.chains,args.local_evals)
    panel,_ = collect(args.root,args.run)
    args.out.mkdir()
    tasks,missing,boxes = [],[],{}
    for row in panel:
        code = row['code']
        if row['vina'] is None:
            missing.append(code)
            continue
        box = box_for((args.run/code/'ligand/ligand.pdbqt').read_text())
        box['size'] = [max(20.,v) for v in box['size']]
        folder = args.out/code
        folder.mkdir()
        atomic_json(folder/'box.json',box)
        boxes[code] = digest(folder/'box.json')
        tasks.extend((code,s) for s in SEEDS)
    plan = dict(binary=digest(args.binary),native=digest(args.run/'summary.json'),script=digest(__file__),
                seeds=SEEDS,flags=flags,chains=args.chains,local_evals=args.local_evals,missing=missing,boxes=boxes,workers=args.workers)
    atomic_json(args.out/'plan.json',plan)
    completed = calls = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool,(args.out/'attempts.jsonl').open('x') as stream:
        for row in pool.map(lambda task:launch(args,task),tasks):
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            if row['status']=='completed':
                completed += 1
                calls += row['effort']['total_evaluations']
    require(plan['binary']==digest(args.binary),'binary drift')
    summary = dict(planned=len(panel)*len(SEEDS),unprepared=len(missing)*len(SEEDS),attempted=len(tasks),
                   completed=completed,failed=len(tasks)-completed,completed_evaluations=calls,
                   plan=digest(args.out/'plan.json'),attempts=digest(args.out/'attempts.jsonl'))
    atomic_json(args.out/'summary.json',summary)
    print(summary)
    return 0 if completed==summary['planned'] else 3


if __name__=='__main__':
    raise SystemExit(main())
