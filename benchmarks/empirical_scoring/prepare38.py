"""Q38 parallel preparation on the SHA suffix; never select by outcome."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

from conf33 import prepare
from frozen24 import read, require, sha
from pbconf33 import inputs
from screen32 import load, save


def main(binary,local,out,strict=False):
    if not __debug__:
        raise RuntimeError('assertions required')
    out.mkdir()
    roster = inputs(local,True)
    count = 8
    dirs = [out/f'part{i}' for i in range(count)]
    with ProcessPoolExecutor(count) as pool:
        jobs = [pool.submit(prepare,binary,local,p,True,True,(i,count),strict) for i,p in enumerate(dirs)]
        for job in jobs:
            job.result()
    prepared,rows,attempts = {},{},[]
    settings = None
    for i,p in enumerate(dirs):
        part = read(p/'plan.json')
        subset = part.pop('prepared')
        if settings is None:
            settings = part
        require(settings==part and not prepared.keys() & subset.keys(),'part settings or overlap')
        chunk = load(p/'roster.csv')
        require([v['target'] for v in chunk]==roster[i::count],'shard roster')
        require([v['target'] for v in chunk if int(v['eligible'])]==list(subset),'shard eligibility')
        rows.update({v['target']:v for v in chunk})
        attempts.extend(load(p/'attempts.csv'))
        prepared.update(subset)
    require(len(rows)==260 and settings['binary']==sha(binary),'preparation drift')
    save(out/'roster.csv',[rows[t] for t in roster])
    save(out/'attempts.csv',attempts)
    settings['prepared'] = {t:prepared[t] for t in roster if t in prepared}
    if strict:
        settings['atom_state_filter'] = True
    with (out/'plan.json').open('x') as f:
        json.dump(settings,f)
    print('eligible',len(prepared),'of',len(rows),'attempts',len(attempts))


if __name__=='__main__':
    if len(sys.argv) not in (4,5) or (len(sys.argv)==5 and sys.argv[4]!='--strict'):
        raise SystemExit('BINARY LOCAL NEW_OUT [--strict]')
    main(*(Path(a).resolve() for a in sys.argv[1:4]),strict=len(sys.argv)==5)
