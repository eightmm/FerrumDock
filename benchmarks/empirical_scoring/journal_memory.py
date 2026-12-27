"""Measure read-only journal load and verification before expected DB merge rejection.

This is NOT a merge success, a restart, or a docking benchmark. Both executables
must reject the same intact, finalized DB journal without creating output.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

from cpu_cache_pairs import paired
from run_throughput_bench import require, timer_command
from speed55 import sha


def attempt(binary, source, root, name):
    dest = root/f'{name}.unexpected'
    metrics = root/f'{name}.time'
    cmd = [timer_command(), '-f', '%M', '-o', str(metrics), str(binary), 'screen',
           '--merge-shards', str(source), '--out-dir', str(dest)]
    start = time.monotonic()
    with (root/f'{name}.log').open('xb') as log:
        child = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    wall = time.monotonic()-start
    require(child.returncode == 1 and not dest.exists() and
            'canonical result journals do not support shard merge' in (root/f'{name}.log').read_text(),
            'unexpected outcome; require rejection after journal verification')
    rss = int(metrics.read_text().splitlines()[-1]) / 1024
    require(rss > 0, 'no RSS measurement')
    return dict(rss_mib=rss, wall_s=wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'candidate', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('sources', type=Path, nargs='+')
    args = parser.parse_args()
    binaries = dict(A=args.base.resolve(), B=args.candidate.resolve())
    builds = {k: sha(p) for k, p in binaries.items()}
    require(builds['A'] != builds['B'], 'expected two builds')
    args.out.mkdir()
    reports = []
    for index, source in enumerate(args.sources):
        source = source.resolve()
        log = source/'journal.jsonl'
        db = source/'results.parquet'
        manifest = json.loads((source/'batch_manifest.json').read_text())
        count = manifest['accounting']['tasks_total']
        require(sha(db) == manifest['result_db_sha256'], 'database mismatch')
        del manifest
        before = sha(log)
        folder = args.out/str(index)
        folder.mkdir()
        pairs = []
        with (folder/'pairs.csv').open('x') as stream:
            writer = csv.writer(stream)
            writer.writerow(['pair', 'arm', 'rss_mib', 'wall_s'])
            for i in range(11):
                pair = {}
                for arm in ('AB' if i % 2 else 'BA'):
                    pair[arm] = attempt(binaries[arm], source, folder, f'{i}-{arm}')
                    writer.writerow([i, arm, *pair[arm].values()])
                if i:  # separate warmup pair
                    pairs.append(pair)
        require(sha(log) == before, 'source journal drift')
        report = dict(tasks=count, journal=before, bytes=log.stat().st_size,
                      peak_rss=paired(pairs, 'rss_mib'))
        reports.append(report)
        print(report, flush=True)
    require(builds == {k: sha(p) for k, p in binaries.items()}, 'build drift')
    (args.out/'summary.json').write_text(json.dumps(dict(builds=builds, reports=reports),
                                                   allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
