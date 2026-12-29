"""CH57: paired process-wall pilot on the first eight primary dev targets. Prepared inputs only."""
import argparse
import json
from pathlib import Path
import subprocess
import ensemble64 as en
from conf33 import read, sha, launch

SOURCE = 'c963729b1f103be1daa46b57cfb37ce8a0c20ba34fa1c83b2ec0c3e11c649ad3'
ARMS = {'A':'single','B':'diverse2'}
ORDER = 'ABBABAABABBABAABABBA'


def prepare(root,binary):
    src = root/'expand1/gpu2/plan.json'
    en.require(sha(src)==SOURCE,'dev plan changed')
    plan = read(src)
    ids = sorted(plan['prepared'])[:8]
    plans = {}
    for label,arm in ARMS.items():
        prepared = {}
        for t in ids:
            v = plan['prepared'][t]
            indices = v['arms'][arm]
            en.require(len(indices)==8 and len(set(indices))==(1 if label=='A' else 2),'wrong width')
            for key in ('box','receptor'):
                en.require(sha(Path(v[key]))==v[key+'_sha'],'input drift')
            for c in set(indices):
                conf = v['selected'][c]
                path = Path(conf['path'])
                en.require(sha(path)==conf['receipt']['fdmol_sha256'] and
                           sha(path.with_suffix('.pdbqt'))==conf['receipt']['pdbqt_sha256'],'ligand drift')
            prepared[t] = dict(v,arms={arm:indices})
        plans[label] = dict(binary=sha(binary),flags=plan['flags'],prepared=prepared,seeds=[42],
                            panel=plan['panel'],source=SOURCE,arm=arm)
    return plans


def main(root,binary,out):
    plans = prepare(root,binary)
    out.mkdir(mode=0o700)
    (out/'run.json').write_text(json.dumps(dict(order=ORDER,source=sha(Path(__file__)),binary=sha(binary),
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())))
    with (out/'attempts.jsonl').open('x') as stream:
        for i,label in enumerate(ORDER):
            plan = plans[label]
            directory = out/f'{i:02}-{label}'
            directory.mkdir()
            (directory/'plan.json').write_text(json.dumps(plan))
            receipt = dict(index=i,label=label,plan=sha(directory/'plan.json'))
            try:
                launch(binary,directory,plan,list(en.tasks(plan)))
                receipt.update(status='complete',seal=sha(directory/'all.seal.json'),warm=sha(directory/'warm.seal.json'))
            except Exception as exc:
                receipt.update(status='failed',reason=str(exc))
                raise
            finally:
                print(json.dumps(receipt),file=stream,flush=True)
    print(sha(out/'attempts.jsonl'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','binary','out'):
        p.add_argument(key,type=lambda s:Path(s).resolve())
    main(**vars(p.parse_args()))
