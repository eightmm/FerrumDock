"""Rescore the same successful CASF native PDBQTs in Vina 1.2.7, without optimization."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from casf_report import collect
from casf_native import PROFILES, atomic_json, digest, require
from vina_parity_check import run_vina_score


def box_for(text):
    xyz = [tuple(float(line[i:i+8]) for i in (30,38,46)) for line in text.splitlines()
           if line.startswith(('ATOM  ','HETATM'))]
    require(xyz and all(math.isfinite(v) for p in xyz for v in p), 'invalid coordinates')
    low, high = ([op(axis) for axis in zip(*xyz)] for op in (min,max))
    return dict(center=[(l+h)/2 for l,h in zip(low,high)],size=[h-l+8 for l,h in zip(low,high)])


def run_one(run, out, row):
    code = row['code']
    work = out/code
    work.mkdir()
    record = dict(code=code,hashes={},results={},attempts=[])
    if all(row[p] is None for p in PROFILES):
        record['skipped'] = 'no FerrumDock score'
        return record
    for role in ('ligand','receptor'):
        src = run/code/role/f'{role}.pdbqt'
        dest = work/src.name
        dest.write_bytes(src.read_bytes())
        record['hashes'][role] = digest(dest)
        require(digest(dest)==json.loads((src.parent/'receipt.json').read_text())['pdbqt_sha256'], 'PDBQT drift')
    atomic_json(work/'box.json',box_for((work/'ligand.pdbqt').read_text()))
    for profile in PROFILES:
        if row[profile] is None:
            continue
        cmd = [sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(work),profile]
        log = dict(cmd=cmd,profile=profile,returncode=None)
        record['attempts'].append(log)
        started = time.monotonic()
        try:
            with (work/f'{profile}.stdout').open('xb') as stdout, (work/f'{profile}.stderr').open('xb') as stderr:
                log['returncode'] = subprocess.run(cmd,stdout=stdout,stderr=stderr,timeout=120).returncode
            require(log['returncode']==0,'upstream score failed')
            values = json.loads((work/f'{profile}.json').read_text())
            require(values['operation']=='score' and math.isfinite(values['total']), 'invalid upstream output')
            record['results'][profile] = values
        except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
            log['error'] = str(exc)
        finally:
            log['wall_s'] = time.monotonic()-started
    return record


def main():
    if len(sys.argv)==4 and sys.argv[1]=='--worker':
        work, profile = Path(sys.argv[2]), sys.argv[3]
        atomic_json(work/f'{profile}.json',run_vina_score(work,profile))
        return 0
    from affinity_stats import summarize
    import vina
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','run','out'):
        p.add_argument(name,type=lambda s:Path(s).resolve())
    p.add_argument('--workers',type=int,choices=range(1,9),default=3)
    args = p.parse_args()
    require(vina.__version__=='1.2.7', 'wrong upstream version')
    rows, plan = collect(args.root,args.run)
    args.out.mkdir()
    atomic_json(args.out/'plan.json',dict(source=digest(args.run/'summary.json'),binary=plan['binary'],
        vina=vina.__version__,python=sys.version,script=digest(__file__),argv=sys.argv,
        parity=digest(Path(__file__).with_name('vina_parity_check.py')),affinity=sorted(os.sched_getaffinity(0))))
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (args.out/'attempts.jsonl').open('x') as stream:
        for rec in pool.map(lambda row:run_one(args.run,args.out,row),rows):
            print(json.dumps(rec,allow_nan=False),file=stream,flush=True)
            results[rec['code']] = rec['results']
    report = {}
    for profile in PROFILES:
        fd, upstream, gaps = [],[],[]
        for row in rows:
            code = row['code']
            pair = {k:row[k] for k in ('code','target','logKa')}
            score = results[code].get(profile,{}).get('total')
            fd.append(dict(**pair,score=row[profile] if score is not None else None))
            upstream.append(dict(**pair,score=score))
            if score is not None:
                gaps.append(abs(score-row[profile]))
        report[profile] = dict(fd=summarize(fd),upstream=summarize(upstream),
            mean_abs_gap=sum(gaps)/len(gaps) if gaps else None,max_abs_gap=max(gaps,default=None),
            failed_upstream=sum(row[profile] is not None for row in rows)-len(gaps))
    atomic_json(args.out/'summary.json',report)
    return 3 if any(v['failed_upstream'] or v['fd']['coverage']['missing'] for v in report.values()) else 0


if __name__=='__main__':
    sys.exit(main())
