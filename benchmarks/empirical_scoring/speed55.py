"""Bounded 32-task bucket sensitivity. External ordering, not a runtime change."""
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def signature(lines, ids):
    out = {}
    for line in lines:
        k, *v, e = line.rstrip().split('\t')
        if k in ids:
            if k in out or len(v) != 6:
                raise ValueError(f'duplicate or malformed signature: {k}')
            out[k] = [*v, json.loads(e)]
    if out.keys() != ids:
        raise ValueError('incomplete signature roster')
    return out


def check_clean_batches(m):
    if not isinstance(m, dict) or not isinstance(m.get('batches'), dict):
        raise ValueError('missing or invalid batches summary')
    batches = m['batches']
    if 'workspace_oom_splits' not in batches:
        raise ValueError('missing workspace_oom_splits')
    splits = batches['workspace_oom_splits']
    if type(splits) is not int or splits != 0:
        raise ValueError(f'unclean workspace_oom_splits: {splits!r}')
    for key in ('workspace_oom_exact_retries', 'grid_oom_exact_retries'):
        if key in batches:
            value = batches[key]
            if type(value) is not int or value != 0:
                raise ValueError(f'unclean {key}: {value!r}')


def main(fd, local, reader, dest, size=256):
    expected = {256:523194362, 1024:2090955893, 10000:20423123657, 100000:204230590901}[size]
    if not __debug__:
        raise RuntimeError('assertions required')
    dest.mkdir()
    lib = local/'speed22'
    assert sha(lib/'pack/prepared-library.pack') == '1bf5dc03f14f8482b6e670905c3bea236cdb0e387a106db1825e6ee39a6841e5'
    assert sha(lib/'screen.json') == json.loads((lib/'run-1797812175159366343.json').read_text())['manifest']
    source = json.loads((lib/'screen.json').read_text())
    with (lib/'ledger.csv').open() as stream:
        costs = {r['id']:(int(r['branches']),int(r['atoms'])) for r in csv.DictReader(stream) if r['atoms']}
    flags = ('--backend cuda --scoring vina --optimizer opt00 --search-strategy mc --seed 42 --num-modes 9 '
             '--profile-stages --output-worker --max-inflight 32 --result-db --store-modes 3 --resume '
             '--device-ordinal 0 --resident-mc --ordered-pair-gradients --mc-steps 15 --exhaustiveness 1024 '
             '--local-evals 128 --resident-streams 32 --device-budget-mib 8192 --verify-overlap 16').split()
    binary = sha(fd)
    (dest/'plan.json').write_text(json.dumps(dict(binary=binary,reader=sha(reader),script=sha(Path(__file__)),flags=flags,size=size)))
    for i, arm in enumerate('ABABBA'):
        count = 32 if i < 2 else size
        original = source['tasks'][:count]
        ids = {t['task_id'] for t in original}
        assert len(ids) == count and sha(fd) == binary
        tasks = original if arm=='A' else [t for lo in range(0,count,32) for t in sorted(original[lo:lo+32],key=lambda t:costs[t['task_id']])]
        key = f'{i}-{arm}'
        path = dest/(key+'.json')
        path.write_text(json.dumps(dict(source,tasks=tasks)))
        d = dest/key
        cmd = [fd,'screen','--manifest',path,'--ligand-library',lib/'pack','--out-dir',d,*flags]
        with (dest/(key+'.log')).open('x') as log, (dest/(key+'.gpu.csv')).open('x') as gpu:
            watch = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,uuid,driver_version,clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used','--format=csv,nounits','-lms','500'],stdout=gpu)
            try:
                start = time.monotonic()
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(300,count//5))
                wall = time.monotonic()-start
            finally:
                watch.terminate()
                watch.wait()
        m = json.loads((d/'batch_manifest.json').read_text())
        a, p = m['accounting'], m['recovery_profile']
        assert a['pipeline_drained'] and a['credits_released'] and a['completed']==count and m['verified_tasks_reused']==0
        assert [t['task_id'] for t in m['tasks']] == [t['task_id'] for t in tasks]
        assert sha(d/'results.parquet') == m['result_db_sha256']
        check_clean_batches(m)
        assert p['verify_inputs']['count']==count*2
        outstanding = peak = 0
        with (d/'journal.jsonl').open() as stream:
            events = [json.loads(line)['event']['kind'] for line in stream]
        for event in events:
            outstanding += (event=='intent')-(event=='db_commit')
            peak = max(peak,outstanding)
            assert 0 <= outstanding <= 32
        assert not outstanding and events.count('intent')==events.count('observed')==events.count('db_commit')==count
        readback = subprocess.check_output([reader,str(count)],cwd=d,text=True).splitlines()
        with (local/'speed33/current.tsv').open() as stream:
            assert signature(stream,ids)==signature(readback,ids), key
        st = m['stage_timing_ms']
        if i >= 2:
            assert st['total_evaluations']==expected
        row = dict(key=key, count=count,wall=wall,peak=peak,timing=st)
        with (dest/'times.jsonl').open('a') as stream:
            print(json.dumps(row),file=stream)
        print(key,wall,st['search_ms_total'],peak,flush=True)


if __name__ == '__main__':
    main(*(Path(s).resolve() for s in sys.argv[1:5]), size=int(sys.argv[5]) if len(sys.argv)>5 else 256)
