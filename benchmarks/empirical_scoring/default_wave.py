"""Compare pinned CPU fixture outputs, not elapsed time or entire manifests."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_engines import digest, atomic_json, paired_json
from run_throughput_bench import REPO, require


def science(folder, binary_hash, inputs, scoring):
    m = paired_json((folder/'manifest.json').read_bytes())
    require(m['status'] == 'completed' and m['exit_code'] == 0 and not m.get('cuda_execution') and
            m['build']['executable_sha256'] == binary_hash, 'wrong executable or completion status')
    cfg = m['configuration']
    require(cfg['backend'] == 'cpu' and cfg['seed'] == 42 and cfg['cpu_threads'] == 1 and
            cfg['optimizer'] == 'opt00' and m['objective']['scoring_profile'] == scoring,
            'unexpected policy')
    require(all(m['inputs'][role]['fdmol_sha256'] == inputs[role+'.fdmol']
                for role in ('ligand','receptor')), 'wrong chemistry')
    hashes = {name: digest(folder/name) for name in ('scores.tsv','poses.sdf','poses.pdbqt')}
    require(hashes == {a['path']:a['sha256'] for a in m['artifacts']}, 'unexpected dock artifacts')
    return dict(hashes=hashes, effort=m['effort'], box=m['box'], objective=m['objective'], poses=m['poses'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('baseline','candidate','output'):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir()
    fixtures = REPO/'fixtures/pdb_complexes'
    targets = ('10gs','1hsg','1stp','3ptb')
    inputs = {t: {k: digest(fixtures/t/k) for k in ('receptor.fdmol','ligand.fdmol','box.json')} for t in targets}
    builds = {k:digest(v) for k,v in [('baseline',args.baseline),('candidate',args.candidate)]}
    atomic_json(root/'plan.json', dict(inputs=inputs, builds=builds, script=digest(__file__)))
    failures = []
    with (root/'attempts.jsonl').open('x') as stream:
        for scoring in ('vina','vinardo'):
            for t in targets:
                reference = None
                for tag in ('baseline','candidate','explicit'):
                    build = 'baseline' if tag == 'baseline' else 'candidate'
                    key = f'{t}-{scoring}-{tag}'
                    out = root/key
                    cmd = [str(getattr(args, build).resolve()), 'dock', '--backend','cpu','--cpu-threads','1',
                           '--seed','42','--exhaustiveness','8','--mc-steps','8','--local-evals','64',
                           '--num-modes','9','--scoring',scoring,'--receptor',str(fixtures/t/'receptor.fdmol'),
                           '--ligand',str(fixtures/t/'ligand.fdmol'),'--box-json',str(fixtures/t/'box.json'),
                           '--out-dir',str(out)]
                    if tag == 'explicit':
                        cmd += ['--pose-ranking','default']
                    row = dict(key=key, argv=cmd, status='failed', returncode=None)
                    start = time.monotonic()
                    try:
                        with (root/(key+'.log')).open('xb') as log:
                            child = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=180)
                        row['returncode'] = child.returncode
                        child.check_returncode()
                        result = science(out, builds[build], inputs[t], scoring)
                        row.update(hashes=result['hashes'], effort=result['effort'])
                        if tag == 'baseline':
                            reference = result
                        require(reference is not None, 'baseline failed')
                        drift = [k for k in result if result[k] != reference[k]]
                        require(not drift, 'changed '+','.join(drift))
                        row['status'] = 'completed'
                    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
                        row['reason'] = str(exc)
                        failures.append(key)
                    row['wall_s'] = time.monotonic()-start
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    atomic_json(root/'summary.json', dict(attempts=6*len(targets), failures=failures,
                attempts_sha256=digest(root/'attempts.jsonl')))
    print('24 attempts; failures:', failures)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
