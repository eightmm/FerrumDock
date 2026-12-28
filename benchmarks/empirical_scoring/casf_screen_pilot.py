"""CASF fixed-pose screen. First listed target by default; --all includes missing targets."""
import argparse
from copy import copy
from statistics import mean
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from casf_docking import METHODS, atomic_json, collect, digest, pose_rows, require, score_rows
from casf_screen_control import TARGETS, metrics


def score(args,target,row):
    code = row['code']
    rec = dict(code=code,status='failed',stage='native',returncode=None)
    try:
        require(row['vina'] is not None and row['vinardo'] is not None,'unavailable native preparation')
        rec['stage'] = 'identity'
        path = args.root/'decoys_screening'/target/f'{target}_{code}.mol2'
        rec['input'] = digest(path)
        names,data,rec['normalized'] = pose_rows(args.root,args.run,code,True,screen_target=target)
        require(rec['input']==digest(path),'input drift')
        rec['stage'] = 'score'
        cmd = [str(args.binary),str(args.run/target/'receptor/receptor.fdmol'),str(args.run/code/'ligand/ligand.fdmol')]
        rec['cmd'] = cmd
        stdout = args.out/f'{code}.stdout'
        with stdout.open('xb') as out,(args.out/f'{code}.stderr').open('xb') as err:
            rec['returncode'] = subprocess.run(cmd,input=data.encode('ascii'),stdout=out,stderr=err,timeout=120).returncode
        require(rec['returncode']==0,'score failed')
        rec['stdout'] = digest(stdout)
        scores = score_rows(stdout.read_text(),names,None)
        rec['best'] = {k:min(v.values()) for k,v in scores.items()}
        rec.update(status='scored',stage='complete')
    except (ValueError,KeyError,OSError,subprocess.TimeoutExpired) as err:
        rec['reason'] = str(err)
    return rec


def report(records,binders):
    good = {r['code']:r['best'] for r in records if r['status']=='scored'}
    require(len({r['code'] for r in records})==len(records),'duplicate ligand')
    known = binders & good.keys()
    result = dict(total=len(records),scored=len(good),binders=len(binders),scored_binders=len(known),
                  stages=Counter(r['stage'] for r in records),available_only={})
    if not 0<len(known)<len(good):
        result['reason'] = 'missing class'
        return result
    for k in METHODS:
        result['available_only'][k] = metrics({c:v[k] for c,v in good.items()},known)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('root','run','binary','out'):
        parser.add_argument(k,type=lambda s:Path(s).resolve())
    parser.add_argument('--all',action='store_true')
    args = parser.parse_args()
    rows,_ = collect(args.root,args.run)
    index = args.root/'power_screening/TargetInfo.dat'
    require(digest(index)==TARGETS,'target drift')
    targets = [line.split() for line in index.read_text().splitlines() if not line.startswith('#')]
    if not args.all:
        return run_target(args,rows,*targets[0])
    args.out.mkdir()
    summaries = []
    for target,*ids in targets:
        task = copy(args)
        task.out = args.out/target
        run_target(task,rows,target,*ids)
        summaries.append(json.loads((task.out/'summary.json').read_text()))
    valid = [r['available_only'] for r in summaries if r['available_only']]
    aggregate = {k:{m:mean(r[k][m] for r in valid) for m in valid[0][k]} for k in METHODS} if valid else {}
    totals = {k:sum(r[k] for r in summaries) for k in ('total','scored','binders','scored_binders')}
    atomic_json(args.out/'summary.json',dict(**totals,targets=len(targets),defined=len(valid),
        macro_available_only=aggregate,reports=[digest(args.out/t[0]/'summary.json') for t in targets]))
    return 3 if totals['scored']!=totals['total'] else 0


def run_target(args,rows,target,*ids):
    available = any(r['code']==target and r['vina'] is not None for r in rows)
    args.out.mkdir()
    plan = dict(target=target,binary=digest(args.binary),native=digest(args.run/'summary.json'),
                scripts={k:digest(Path(__file__).with_name(k+'.py')) for k in
                         ('casf_screen_pilot','casf_docking','casf_screen_control','screening_metrics')},index=TARGETS)
    atomic_json(args.out/'plan.json',plan)
    attempts = args.out/'attempts.jsonl'
    records = []
    with attempts.open('x') as f,ThreadPoolExecutor(max_workers=4) as pool:
        for rec in pool.map(lambda row:score(args,target,row) if available else
                            dict(code=row['code'],status='failed',stage='target',returncode=None),rows):
            records.append(rec)
            print(json.dumps(rec,allow_nan=False),file=f,flush=True)
    require(plan['binary']==digest(args.binary),'binary changed')
    result = report(records,set(ids))
    result.update(plan=digest(args.out/'plan.json'),attempts=digest(attempts))
    atomic_json(args.out/'summary.json',result)
    return 3 if result['scored']!=len(rows) else 0


if __name__=='__main__':
    raise SystemExit(main())
