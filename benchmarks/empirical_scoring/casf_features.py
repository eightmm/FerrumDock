"""Evaluate the existing dimensionless G1 key without fitting or pK conversion."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from affinity_stats import paired_pearson, summarize
from casf_native import PROFILES, atomic_json, digest, require
from casf_report import collect


def parse_features(text, row):
    fields = {}
    for line in text.splitlines():
        key,value = line.split(' = ',1)
        require(key not in fields,'duplicate feature')
        fields[key] = value
    require(fields.pop('g1_profile')=='empirical-core-v1' and fields.pop('g1_unit')=='empirical-units',
            'wrong scoring key')
    flags = {k:fields.pop(k) for k in ('receptor_unsupported_flags','ligand_unsupported_flags')}
    features = {k:float(v) for k,v in fields.items()}
    require(all(math.isfinite(x) for x in features.values()),'invalid feature')
    require(all(abs(features[p+'_reported']-row[p])<=1e-10 for p in PROFILES), 'native score drift')
    return features,flags


def stratify(series, flags_by_code, splits, draws=10000):
    """Preserve missing scores in exposure panels; flag strata are scored-only."""
    left, right = series['vina'], series['g1']
    for a,b in zip(left,right,strict=True):
        require(all(a[k]==b[k] for k in ('code','target','logKa')) and
                (a['score'] is None)==(b['score'] is None), 'unpaired feature roster')
    scored = {r['code'] for r in left if r['score'] is not None}
    require(scored==flags_by_code.keys(), 'incomplete descriptor flags')
    flagged = {code for code,flags in flags_by_code.items() if any(v!='[]' for v in flags.values())}
    groups = dict(splits, scored_flagged=flagged, scored_unflagged=scored-flagged)
    output = {}
    for key,codes in groups.items():
        a,b = ([r for r in arm if r['code'] in codes] for arm in (left,right))
        require(len(a)==len(codes), 'stratum identity drift')
        if not codes:
            output[key] = dict(total=0,reason='empty stratum')
            continue
        output[key] = dict(vina=summarize(a,draws=draws),g1=summarize(b,draws=draws,energy=False),
                           delta=paired_pearson(a,b,draws=draws))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','run','binary','out'):
        parser.add_argument(key,type=lambda s:Path(s).resolve())
    parser.add_argument('--overlap', type=Path, help='verify panel-v2 exposure and report paired strata')
    a = parser.parse_args()
    rows, plan = collect(a.root,a.run)
    a.out.mkdir()
    sha = digest(a.binary)
    atomic_json(a.out/'plan.json',dict(script=digest(__file__),argv=sys.argv,binary=sha,fd=plan['binary'],
                                      run=digest(a.run/'summary.json')))
    series = {p:[] for p in ('vina','g1')}
    flags, outcomes = Counter(),Counter()
    flags_by_code = {}
    with (a.out/'attempts.jsonl').open('x') as stream:
        for row in rows:
            code = row['code']
            record = dict(code=code,returncode=None,status='no_native_pair')
            score = None
            if all(row[p] is not None for p in PROFILES):
                cmd = [str(a.binary),*[str(a.run/code/p/f'{p}.fdmol') for p in ('receptor','ligand')]]
                record.update(cmd=cmd,status='failed')
                start = time.monotonic()
                try:
                    stdout = a.out/f'{code}.stdout'
                    with stdout.open('xb') as out,(a.out/f'{code}.stderr').open('xb') as err:
                        record['returncode'] = subprocess.run(cmd,stdout=out,stderr=err,timeout=120).returncode
                    require(record['returncode']==0,'feature execution failed')
                    values,unsupported = parse_features(stdout.read_text(), row)
                    record.update(status='scored',features=values,flags=unsupported,stdout=digest(stdout))
                    score = values['g1_key']
                    flags_by_code[code] = unsupported
                    for k,v in unsupported.items():
                        if v!='[]':
                            flags[k]+=1
                except (KeyError,ValueError,OSError,subprocess.TimeoutExpired) as exc:
                    record.update(reason=str(exc))
                record['wall_s'] = time.monotonic()-start
            outcomes[record['status']] += 1
            for key,value in [('g1',score),('vina',row['vina'] if score is not None else None)]:
                series[key].append(dict(code=code,logKa=row['logKa'],target=row['target'],score=value))
            print(json.dumps(record,allow_nan=False),file=stream,flush=True)
    require(sha==digest(a.binary),'binary drift')
    result = dict(counts=outcomes,flagged=flags,g1=summarize(series['g1'],energy=False),
                  matched_vina=summarize(series['vina']),delta=paired_pearson(series['vina'],series['g1']))
    if a.overlap:
        from casf_contrasts import strict_ids
        result['overlap'] = digest(a.overlap/'summary.json')
        result['strata'] = stratify(series,flags_by_code,strict_ids(a.overlap,rows,a.root))
        require(result['overlap']==digest(a.overlap/'summary.json'),'overlap changed')
    atomic_json(a.out/'summary.json',result)
    print(outcomes,flags,result['delta'])
    return 3 if outcomes['scored']!=len(rows) else 0


if __name__=='__main__':
    sys.exit(main())
