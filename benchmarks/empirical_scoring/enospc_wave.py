"""Actual ENOSPC in a private, size-limited tmpfs. Require a clean CPU control."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from recovery_wave import atomic_json, by_task, digest, journal, require, validate_drain, validate_execution

LIMIT = 32 * 1024**2
SCRATCH = Path('/tmp/fd-private-enospc')


def capacity(path):
    info = os.statvfs(path)
    return info.f_blocks * info.f_frsize, info.f_bavail * info.f_frsize


def exercise(binary, reader, control, out, remaining):
    # Refuse to fill a host directory even if this helper is called directly.
    require(os.path.ismount('/tmp') and capacity('/tmp') == (LIMIT,LIMIT) and
            any(line.split()[4]=='/tmp' and ' - tmpfs ' in line for line in Path('/proc/self/mountinfo').read_text().splitlines()),
            'not an empty isolated 32 MiB tmpfs')
    SCRATCH.mkdir()
    config = json.loads((control/'plan.json').read_text())
    manifest = control/'manifest.json'
    require(digest(binary)==config['binary'] and digest(reader)==config['reader'] and
            digest(manifest)==config['manifest'], 'reference identity drift')
    flags = config['flags']
    require(flags[0]=='screen' and flags[flags.index('--backend')+1]=='cpu' and '--resume' in flags and
            '--profile-stages' in flags and '--result-db' in flags and '--out-dir' not in flags, 'wrong control')
    ids = [row['task_id'] for row in json.loads(manifest.read_text())['tasks']]
    dest = SCRATCH/'screen'
    cmd = [str(binary), *flags, '--manifest', str(manifest), '--out-dir', str(dest)]
    atomic_json(out/'plan.json',dict(cmd=cmd, script=digest(__file__), control=digest(control/'plan.json'),
                capacity=LIMIT, remaining=remaining, binary=digest(binary), reader=digest(reader)))

    def run(name):
        log = out/f'{name}.log'
        start = time.monotonic()
        with log.open('xb') as stream:
            rc = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,timeout=300).returncode
        with (out/'attempts.jsonl').open('a') as stream:
            print(json.dumps(dict(name=name,returncode=rc,free=capacity(SCRATCH)[1],log=digest(log),
                                  elapsed=time.monotonic()-start)),file=stream)
        return rc,log.read_text()

    ballast = SCRATCH/'ballast'
    with ballast.open('xb') as f:
        os.posix_fallocate(f.fileno(),0,LIMIT-remaining)
    require(capacity(SCRATCH)[1]==remaining, 'inexact ballast')
    rc,text = run('full')
    shutil.copytree(dest,out/'interrupted')
    require(rc==1 and 'os error 28' in text and capacity(SCRATCH)[1]==0
            and not (dest/'batch_manifest.json').exists(), 'expected ENOSPC')
    previous = journal(dest,partial=True)
    committed = [event['task_id'] for event in previous if event['kind']=='db_commit']
    require(0 < len(committed) < len(ids) and len(set(committed))==len(committed), 'need partial progress')
    ballast.unlink()
    if run('resume')[0]!=0:
        shutil.copytree(dest,out/'resume-failed')
        raise ValueError('resume failed')
    events = journal(dest)
    require(events[:len(previous)]==previous, 'durable prefix drift')
    require(not any(e['kind']=='intent' and e['task_id'] in committed for e in events[len(previous):]),
            'committed task retried')
    require(sorted(e['task_id'] for e in events if e['kind']=='db_commit')==sorted(ids), 'commit roster drift')
    m = json.loads((dest/'batch_manifest.json').read_text())
    validate_execution(m,events,'cpu',len(ids))
    drain = validate_drain(m,len(ids))
    require(m['verified_tasks_reused']==len(committed) and [t['task_id'] for t in m['tasks']]==ids,
            'reuse or ordering drift')
    def readback(folder):
        batch = json.loads((folder/'batch_manifest.json').read_text())
        require(digest(folder/'results.parquet')==batch['result_db_sha256'],'database drift')
        return by_task(subprocess.check_output([reader,str(len(ids))],cwd=folder),ids)
    require(readback(dest)==readback(control/'clean'),'per-task drift')
    shutil.copytree(dest,out/'restored')
    def public_files(path):
        return {f.name:digest(f) for f in path.iterdir() if f.is_file()}
    require(run('finalized')[0]==0 and public_files(dest)==public_files(out/'restored'),
            'finalized resume drift')
    atomic_json(out/'summary.json',dict(tasks=len(ids),reused=len(committed),drain=drain,identical_per_id=True,
                total_evaluations=m['stage_timing_ms']['total_evaluations']))
    print((out/'summary.json').read_text())


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('binary','reader','control','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--remaining-kib',type=int,default=768)
    p.add_argument('--inside',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    paths=[path.resolve() for path in (args.binary,args.reader,args.control,args.out)]
    require(0 < args.remaining_kib < LIMIT//1024, 'invalid remaining size')
    if args.inside:
        exercise(*paths,args.remaining_kib*1024)
    else:
        dest=paths[-1]
        dest.mkdir()
        raise SystemExit(subprocess.run(['bwrap','--ro-bind','/','/','--dev','/dev','--proc','/proc',
            '--unshare-net','--size',str(LIMIT),'--tmpfs','/tmp','--bind',str(dest),str(dest),
            '--die-with-parent','--',sys.executable,'-B',str(Path(__file__).resolve()),*map(str,paths),
            '--remaining-kib',str(args.remaining_kib),'--inside']).returncode)
