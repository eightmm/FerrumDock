"""Interrupt a verified mixed CUDA workload halfway; compare restart to its clean DB."""
import argparse
import collections
import json
from pathlib import Path
import shutil
import signal
import subprocess
import time

from recovery_wave import atomic_json, by_task, digest, interrupt, journal, require, validate_execution
from scale_wave import execution_flags, verify_readback


def prefix(events, ids):
    intents = [e['task_id'] for e in events if e['kind'] == 'intent']
    committed = [e['task_id'] for e in events if e['kind'] == 'db_commit']
    require(len(set(intents)) == len(intents) and set(intents) <= set(ids), 'wrong intents')
    require(len(set(committed)) == len(committed) and set(committed) <= set(intents), 'bad commits')
    pending = set(intents) - set(committed)
    require(len(pending) <= 32, 'credit overrun')
    return len(committed), pending


def recover(binary, library, reader, clean, proof, out):
    plan = json.loads((clean/'plan.json').read_text())
    receipt = json.loads(proof.read_text())
    report, = receipt['reports']
    n = report['n']
    manifest = clean/f'{n}.json'
    reference = clean/str(n)
    require(n >= 256 and receipt['source_verified'] and receipt['multi'] and
            plan['flags'] == execution_flags(True, False, True) and
            digest(clean/'plan.json') == receipt['plan_sha256'] and
            digest(binary) == receipt['binary'] == plan['binary'] and digest(reader) == plan['reader'] and
            digest(library/'prepared-library.manifest') == plan['library'] == receipt['library'] and
            digest(manifest) == report['roster'] and digest(reference/'results.parquet') == report['sha256'],
            'unverified control')
    tasks = json.loads(manifest.read_text())['tasks']
    ids = [t['task_id'] for t in tasks]
    require(len(set(ids)) == len(ids) == n, 'bad roster')
    out.mkdir()
    dest = out/'resumed'
    cmd = [str(binary), 'screen', '--manifest', str(manifest), '--ligand-library', str(library),
           '--out-dir', str(dest), *plan['flags'], '--progress']
    atomic_json(out/'plan.json', dict(command=cmd, minimum=n//2, proof=digest(proof),
                binary=plan['binary'], roster=report['roster'], script=digest(__file__)))
    start = time.monotonic()
    rc, progress = interrupt(cmd, out/'kill.log', 7200, minimum=n//2)
    require(rc == -signal.SIGKILL, 'kill failed')
    shutil.copyfile(dest/'journal.jsonl', out/'interrupted.jsonl')
    committed, pending = prefix(journal(dest, partial=True), ids)
    require(progress <= committed < n, 'invalid interruption point')
    atomic_json(out/'interrupted.json', dict(progress=progress, committed=committed, pending=sorted(pending),
                wall_s=time.monotonic()-start, returncode=rc, journal=digest(out/'interrupted.jsonl')))
    start = time.monotonic()
    with (out/'resume.log').open('xb') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=7200)
    elapsed = time.monotonic()-start
    batch = json.loads((dest/'batch_manifest.json').read_text())
    events = journal(dest)
    validate_execution(batch, events, 'cuda', n)
    retries = collections.Counter(e['task_id'] for e in events if e['kind'] == 'intent' and e['attempt'] != 1)
    require(retries == collections.Counter(pending) and events[-1]['kind'] == 'finalized' and
            collections.Counter(e['task_id'] for e in events if e['kind'] == 'db_commit') == collections.Counter(ids),
            'retry or terminal roster drift')
    require(batch['verified_tasks_reused'] == committed and batch['configuration']['verify_overlap_receptors'] == 4
            and batch['recovery_profile']['verify_inputs']['count'] == 2*(n-committed) and
            digest(dest/'results.parquet') == batch['result_db_sha256'], 'resume accounting drift')
    require([(t['task_id'], t['seed'], t['receptor']) for t in batch['tasks']] ==
            [(t['task_id'], t['seed'], t['receptor']) for t in tasks], 'identity or logical order drift')
    del events
    def signatures(folder):
        data = subprocess.check_output([reader, str(n)], cwd=folder)
        verify_readback(data.decode().splitlines(), batch)
        return by_task(data, ids)
    require(signatures(reference) == signatures(dest), 'scientific drift after restart')
    atomic_json(out/'summary.json', dict(count=n, progress=progress, reused=committed, retries=len(pending),
                identical_per_id=True, resume_wall_s=elapsed, result_sha256=batch['result_db_sha256'],
                total_evaluations=batch['stage_timing_ms']['total_evaluations']))
    print((out/'summary.json').read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'library', 'reader', 'clean', 'proof', 'out'):
        parser.add_argument(name, type=Path)
    recover(**{k: v.resolve() for k, v in vars(parser.parse_args()).items()})
