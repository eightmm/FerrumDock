"""Run two CR07 reproducibility controls in counterbalanced order. External GPU lock required."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

TESTS = ['live_blackwell_cr07_resident_mc_and_bench',
         'live_resident_mc_concurrent_multistream_distinct_ligands_matches_solo_bit_for_bit']


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main(stock, candidate, ordered, workspace, out):
    out.mkdir()
    tests = {'stock':(Path.cwd(),stock),'candidate':(workspace,candidate),'ordered':(workspace,ordered)}
    digests = {name:sha(exe) for name,(_,exe) in tests.items()}
    with (out/'repeat.jsonl').open('x') as stream:
        for i in range(8):
            for name in (list(tests) if i%2==0 else list(reversed(tests))):
                cwd,exe = tests[name]
                log = out/f'{i}-{name}.log'
                with log.open('x') as dest:
                    result = subprocess.run([exe,'--ignored','--test-threads=1','--nocapture',*TESTS],cwd=cwd,
                                            stdout=dest,stderr=subprocess.STDOUT,timeout=150)
                text = log.read_text()
                if 'running 2 tests' not in text or sha(exe)!=digests[name]:
                    raise RuntimeError('unexpected test roster or changed binary')
                print(json.dumps(dict(i=i,arm=name,binary=digests[name],rc=result.returncode,
                                      passed=result.returncode==0 and '2 passed' in text,
                                      failures=[l[:200] for l in text.splitlines() if 'assertion' in l])),file=stream,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('stock','candidate','ordered','workspace','out'):
        parser.add_argument(key,type=lambda x:Path(x).resolve())
    main(**vars(parser.parse_args()))
