"""Launch a fixed CUDA control with a separately built NVIDIA CUPTI activity collector."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

from activity_report import atomic_json, digest, require, reduce_activity
from scale_wave import FLAGS, signature, summarize, verify_readback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'collector', 'local', 'reader', 'out'):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    local, out = args.local.resolve(), args.out.resolve()
    library = local/'speed22'
    out.mkdir()
    tasks = json.loads((library/'screen.json').read_text())['tasks'][:256]
    ids = {t['task_id'] for t in tasks}
    require(__debug__ and len(ids) == 256, 'requires assertions and 256 tasks')
    manifest = out/'manifest.json'
    atomic_json(manifest, dict(schema_version='fd-screen-manifest-v1', tasks=tasks))
    cmd = [str(args.binary.resolve()), 'screen', '--manifest', str(manifest), '--ligand-library',
           str(library/'pack'), '--out-dir', str(out/'run'), *FLAGS]
    trace = out/'trace.tsv'
    atomic_json(out/'plan.json', dict(cmd=cmd, binary=digest(args.binary), collector=digest(args.collector),
                manifest=digest(manifest), reader=digest(args.reader), script=digest(__file__)))
    start = time.monotonic()
    with (out/'stdout').open('xb') as stdout, (out/'stderr').open('xb') as stderr:
        proc = subprocess.run(cmd, env=dict(os.environ, CUDA_INJECTION64_PATH=str(args.collector.resolve()),
                              FD_ACTIVITY_OUT=str(trace)), stdout=stdout, stderr=stderr, timeout=600)
    elapsed = time.monotonic() - start
    atomic_json(out/'process.json', dict(returncode=proc.returncode, wall_s=elapsed))
    proc.check_returncode()
    require('CUPTI flush complete' in (out/'stderr').read_text(), 'missing successful CUPTI flush')
    m = json.loads((out/'run/batch_manifest.json').read_text())
    summarize(m, tasks)
    actual = subprocess.check_output([args.reader.resolve(),'256'], cwd=out/'run', text=True).splitlines()
    verify_readback(actual, m)
    with (local/'speed33/current.tsv').open() as f:
        require(signature(actual, ids) == signature(f, ids), 'scientific output changed')
    with trace.open() as stream:
        report = reduce_activity(csv.DictReader(stream, delimiter='\t'))
    require(any('mc_chunk' in k for k in report['by_name']), 'missing MC kernel')
    atomic_json(out/'activity.json', report)
    print({k:v for k,v in report.items() if k != 'by_name'})
    print(sorted(((k,v['sum_ns']) for k,v in report['by_name'].items()),key=lambda x:-x[1])[:5])


if __name__ == '__main__':
    main()
