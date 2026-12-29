"""CH59: change concurrency, not the diverse2 starts, ranking or scientific budget."""
import argparse
import json
from pathlib import Path
import subprocess
import diversity_timing as timing
from conf33 import launch,read,sha
from ensemble64 import require,tasks


def plans(root,binary):
    base = timing.prepare(root,binary)['B']
    flags = list(base['flags'])
    position = flags.index('--max-inflight')+1
    require(flags[position]=='5' and '--resident-streams' not in flags,'unexpected preset')
    flags[position] = '32'
    return {'A':base,'B':dict(base,flags=flags)}


def run(root,binary,out):
    options = plans(root,binary)
    out.mkdir(mode=0o700)
    meta = dict(source=sha(Path(__file__)),parent=sha(Path(timing.__file__)),binary=sha(binary),order=timing.ORDER,
                revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (out/'run.json').write_text(json.dumps(meta))
    with (out/'attempts.jsonl').open('x') as log:
        for i,arm in enumerate(timing.ORDER):
            d = out/f'{i:02}-{arm}'
            d.mkdir()
            plan = options[arm]
            (d/'plan.json').write_text(json.dumps(plan))
            receipt = dict(index=i,arm=arm,plan=sha(d/'plan.json'))
            try:
                launch(binary,d,plan,list(tasks(plan)))
                receipt.update(status='complete',seal=sha(d/'all.seal.json'),warm=sha(d/'warm.seal.json'),
                               batch=sha(d/'all/batch_manifest.json'))
            except Exception as exc:
                receipt.update(status='failed',reason=str(exc))
                raise
            finally:
                print(json.dumps(receipt),file=log,flush=True)
    print(sha(out/'attempts.jsonl'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','binary','out'):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    run(**vars(p.parse_args()))
