"""Cold-process, distinct ligand qualification using the existing P9 runner and Speed55 reader."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import threading
import time

from recovery_wave import by_task
from run_throughput_bench import REPO, Runner, require
from speed55 import sha, signature

FLAGS = ('--backend cuda --scoring vina --optimizer opt00 --search-strategy mc --seed 42 --num-modes 9 '
         '--profile-stages --output-worker --max-inflight 32 --result-db --store-modes 3 --resume '
         '--device-ordinal 0 --resident-mc --ordered-pair-gradients --mc-steps 15 --exhaustiveness 1024 '
         '--local-evals 128 --resident-streams 32 --device-budget-mib 8192 --verify-overlap 16').split()


def journal_check(path, ids):
    pending = {}
    finished = set()
    peak = 0
    finalized = False
    with path.open() as stream:
        for seq,line in enumerate(stream):
            obj = json.loads(line)
            require(obj['sequence']==seq,'journal gap')
            event = obj['event']
            kind = event['kind']
            if seq==0:
                require(kind=='header','missing header')
                continue
            require(not finalized,'events after finalization')
            if kind=='finalized':
                require(not pending and finished==ids and event['failed']==0,'invalid finalization')
                finalized = True
                continue
            key = event['task_id']
            require(key in ids and key not in finished and event['attempt']==1,'unexpected task or attempt')
            expect = {None:'intent','intent':'observed','observed':'db_commit'}[pending.get(key)]
            require(kind==expect,'invalid task transition')
            if kind=='db_commit':
                del pending[key]
                finished.add(key)
            else:
                pending[key] = kind
            peak = max(peak,len(pending))
            require(peak<=32,'credit cap exceeded')
    require(finalized and not pending and finished==ids,'incomplete journal')
    return peak


def summarize(m, tasks):
    keys = [t['task_id'] for t in tasks]
    require(len(keys)==len(set(keys))==len({t['ligand_row'] for t in tasks}),'duplicate ligand task')
    a,cfg = m['accounting'],m['configuration']
    require(a['pipeline_drained'] and a['credits_released'] and a['tasks_total']==a['completed']==len(tasks)
            and not a['failed'] and not a['cancelled'] and not m['verified_tasks_reused'],'incomplete or reused')
    require(cfg['backend']=='cuda' and cfg['ptx_source']=='rust-bundled' and cfg['ordered_pair_gradients'] and
            cfg['resident_mc'] and cfg['store_modes']==3,'invalid execution')
    require([r['task_id'] for r in m['tasks']]==keys,'task loss or order drift')
    require(m['recovery_profile']['verify_inputs']['count'] == 2 * len(keys), 'verification count drift')
    for r,t in zip(m['tasks'],tasks,strict=True):
        require(r['receptor']==t['receptor'] and r['ligand'].endswith(f"#row={t['ligand_row']}"), 'input drift')
        require(r['seed']==t['seed'] and r['status']=='completed' and r['evaluations_complete'] and
                r['device_ordinal']==0 and r['total_evaluations']>0 and r['modes_written']==3,'invalid task result')
    groups = {}
    for r in m['tasks']:
        for label in ('all','small' if r['ligand_atoms']<=24 else 'large',
                      'low_torsion' if r['torsions']<=5 else 'high_torsion'):
            groups.setdefault(label,[]).append(r['total_ms'])
    return {k:dict(n=len(v),p50_task_ms=statistics.median(v),
                   p95_task_ms=sorted(v)[math.ceil(.95*len(v))-1] if len(v)>=100 else None) for k,v in groups.items()}


def assign_receptors(tasks):
    # Alternate four physical receptor/box pairs in bounded windows. A task
    # retains its ligand row, identity and seed, not a reference to its old box.
    names = ('3ptb', '10gs', '1stp', '1hsg')
    for i, task in enumerate(tasks):
        root = REPO/'fixtures/pdb_complexes'/names[(i//32) % len(names)]
        task.update(receptor=str(root/'receptor.fdmol'), box_json=str(root/'box.json'))


def verify_readback(lines, manifest):
    tasks = manifest['tasks']
    parsed = by_task(('\n'.join(lines)+'\n').encode(), [r['task_id'] for r in tasks])
    for r in tasks:
        bits, modes, calls, *hashes, effort = parsed[r['task_id']].split('\t')
        require(len(bits)==16 and all(len(s)==64 for s in hashes), 'result digest shape')
        metrics = json.loads(effort)
        require(int(calls)==r['total_evaluations']==metrics['total_evaluations'] and
                int(modes)==r['modes_written']==metrics['num_modes_written'] and
                metrics['num_modes_requested']==9 and metrics['chains_requested']==1024,
                'wrong stored effort or modes')


def main(fd,local,reader,out,*sizes,multi=False):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    runner = Runner(out,timeout_s=14400)
    library = local/'speed22'
    pack = library/'pack'
    require(sha(pack/'prepared-library.pack')=='1bf5dc03f14f8482b6e670905c3bea236cdb0e387a106db1825e6ee39a6841e5','library drift')
    require(sha(library/'screen.json')==json.loads((library/'run-1797812175159366343.json').read_text())['manifest'],'manifest drift')
    source = json.loads((library/'screen.json').read_text())
    with (library/'ledger.csv').open() as f:
        molecules = {v['id']:v['connectivity'] for v in csv.DictReader(f) if v['atoms']}
    flags = list(FLAGS)
    if multi:
        assign_receptors(source['tasks'])
        # The overlapped verifier is intentionally restricted to one receptor.
        del flags[flags.index('--verify-overlap'):]
    binary,read_sha = sha(fd),sha(reader)
    write = lambda v:json.dumps(v,allow_nan=False)+'\n'
    (out/'plan.json').write_text(write(dict(binary=binary,script=sha(Path(__file__)),reader=read_sha,
        library=sha(pack/'prepared-library.manifest'),source=sha(library/'screen.json'),flags=flags,sizes=sizes,
        multi=multi,inputs={p:sha(Path(p)) for p in sorted({t[k] for t in source['tasks'][:max(sizes)]
                                               for k in ('receptor','box_json')})})))
    for name,n in [('warm',32),*[(str(s),s) for s in sizes]]:
        tasks = source['tasks'][:n]
        ids = {t['task_id'] for t in tasks}
        require(len({molecules[t] for t in ids})==len(ids)==n and n>0,'not distinct input molecules')
        require(sha(fd)==binary and sha(reader)==read_sha,'binary drift')
        manifest = out/(name+'.json')
        manifest.write_text(write(dict(source,tasks=tasks)))
        dest = out/name
        cmd = [str(fd),'screen','--manifest',str(manifest),'--ligand-library',str(pack),'--out-dir',str(dest),*flags]
        start = time.monotonic()
        done = threading.Event()
        first = []
        def observe():
            journal = dest/'journal.jsonl'
            while not done.wait(.01):
                if journal.exists():
                    with journal.open('rb') as f:
                        if b'"kind":"db_commit"' in f.read(1048576):
                            first.append(time.monotonic()-start)
                            return
        monitor = threading.Thread(target=observe)
        monitor.start()
        with (out/(name+'.gpu.csv')).open('x') as log:
            watch = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used','--format=csv,nounits','-lms','500'],stdout=log)
            try:
                record = runner.attempt(name,cmd,vram=True)
            finally:
                done.set()
                monitor.join()
                watch.terminate()
                watch.wait()
        m = json.loads((dest/'batch_manifest.json').read_text())
        groups = summarize(m,tasks)
        require(sha(dest/'results.parquet')==m['result_db_sha256'],'DB hash mismatch')
        peak = journal_check(dest/'journal.jsonl',ids)
        actual = subprocess.check_output([reader,str(n)],cwd=dest,text=True).splitlines()
        verify_readback(actual,m)
        if not multi:
            with (local/'speed33/current.tsv').open() as f:
                require(signature(f,ids)==signature(actual,ids),'stored pose or effort regression')
        header = json.loads(next(iter((dest/'journal.jsonl').open())))['event']
        require(header['kernel_sha256']==sha(REPO/'kernels/rust-ptx/fd_cuda_kernels.ptx'), 'unexpected PTX')
        row = dict(name=name,count=n,unique=n,manifest_sha256=sha(manifest),result_sha256=m['result_db_sha256'],
                   throughput=n*1000/record['wall_ms'],wall_ms=record['wall_ms'],first_visible_journal_commit_s=first[0] if first else None,
                   peak_open=peak,cache=m['grid_cache'],stages=m['stage_timing_ms'],groups=groups,
                   batches=m['batches'], kernel=header['kernel_sha256'], reference_checked=not multi,
                   peak_rss_mib=record['peak_rss_mib'],peak_process_vram_mib=record['peak_process_vram_mib'])
        with (out/'verified.jsonl').open('a') as f:
            f.write(write(row))
        print(name,row['throughput'],peak,record['peak_process_vram_mib'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('fd','local','reader','out'):
        p.add_argument(field, type=Path)
    p.add_argument('sizes',nargs='+',type=int)
    p.add_argument('--multi',action='store_true')
    args = p.parse_args()
    main(*(v.resolve() for v in (args.fd,args.local,args.reader,args.out)), *args.sizes, multi=args.multi)
