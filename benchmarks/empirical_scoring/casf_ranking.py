"""Evaluate CASF-2016 native-pose ranking on verified local scoring receipts.

Run casf_ranking.py CASF_ROOT RUN NEW_OUTPUT [--overlap PANEL_V2_AUDIT].
Keep the output private. Lower scores predict higher logKa. The distributed
example is a control with its own preparation. Each complete target contributes
equally. Strong success requires a unique, correct ordering of all five.
Weak success requires a unique, correct strongest binder (top_strong_strict).
The top_weak metrics instead test identification of the weakest binder.
"""
import argparse
import json
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np

import affinity_stats as stats
from casf_contrasts import strict_ids
from casf_native import PROFILES, atomic_json, digest, require
from casf_report import collect
from casf_features import parse_features


def predictive_index(group):
    """Signed concordance weighted by absolute experimental logKa gaps.

    A prediction tie contributes zero but retains its weight. An experimental
    tie carries zero weight. See https://doi.org/10.3389/fbinf.2022.885983
    (equations 19 and 20), using logKa and lower-is-better scores.
    """
    signed = weight = 0.0
    for a, b in combinations(group, 2):
        gap = a['logKa'] - b['logKa']
        direction = (a['score'] < b['score']) - (a['score'] > b['score'])
        signed += gap * direction
        weight += abs(gap)
    if not weight:
        return stats._metric(reason='constant logKa')
    return stats._metric(signed / weight)


def rank_target(target, group):
    scored = [r for r in group if r['score'] is not None]
    x = -np.array([r['score'] for r in scored], dtype=float)
    y = np.array([r['logKa'] for r in scored], dtype=float)
    result = stats._target(target, group, x, y)
    result['missing'] = len(group) - len(scored)
    if result['reason'] is None:
        result['predictive_index'] = predictive_index(group)
        if len(set(y)) < 5:
            result['strong_success'] = stats._metric(reason='tied experimental order')
        else:
            correct = len(set(x)) == 5 and np.array_equal(x.argsort(), y.argsort())
            result['strong_success'] = stats._metric(correct)
        result['weak_success'] = result['top_strong_strict']
    return result


def summarize_targets(targets, draws, seed, other=None):
    """Average defined target values or paired right-minus-left differences."""
    complete = [t for t, row in targets.items() if row['reason'] is None
                and (other is None or other[t]['reason'] is None)]
    result = {'complete_five': len(complete), 'metrics': {}}
    if other is None:
        result.update(scored=sum(row['scored'] for row in targets.values()),
                      missing=sum(row['missing'] for row in targets.values()))
    else:
        result['paired_targets'] = complete
    if not complete:
        result['reason'] = 'no complete five-member targets'
        return result

    # Resample whole targets once for every endpoint, preserving paired arms.
    indices = np.random.default_rng(seed).integers(len(complete), size=(draws, len(complete)))
    for key, metric in targets[complete[0]].items():
        if not isinstance(metric, dict):
            continue
        values = np.array([targets[t][key]['value'] for t in complete], dtype=float)
        if other is not None:
            values = np.array([other[t][key]['value'] for t in complete], dtype=float) - values
        valid = np.isfinite(values)
        n = int(valid.sum())
        mean = stats._metric(values[valid].mean()) if n else stats._metric(reason='no defined targets')
        counts = valid[indices].sum(axis=1)
        sums = np.where(valid, values, 0)[indices].sum(axis=1)
        samples = np.divide(sums, counts, out=np.full(draws, np.nan), where=counts > 0)
        result['metrics'][key] = dict(mean, defined_targets=n, undefined_targets=len(complete)-n,
                                      interval=stats._interval(samples, n))
    return result


def report(rows, strict=None, draws=10000, seed=20261226):
    """Rank collected rows, optionally stratified by strict Panel v2 IDs."""
    require(type(draws) is int and draws > 0 and type(seed) is int and seed >= 0,
            'invalid bootstrap parameters')
    arms = {}
    profiles = [*PROFILES, 'example']
    if any('g1' in r for r in rows):
        require(all('g1' in r for r in rows), 'incomplete G1 roster')
        profiles.append('g1')
    for profile in profiles:
        series = [dict(code=r['code'], target=r['target'], logKa=r['logKa'], score=r[profile])
                  for r in rows]
        groups = stats._validate(series)
        arms[profile] = {t: rank_target(t, group) for t, group in groups.items()}

    strata = {'all': list(groups)}
    exposure = None
    if strict is not None:
        codes = {r['code'] for r in rows}
        require(strict <= codes, 'unknown strict ID')
        clean = [t for t, group in groups.items() if all(r['code'] in strict for r in group)]
        strata.update(strict_whole_groups=clean, exposed_groups=[t for t in groups if t not in clean])
        exposure = dict(strict_complexes=len(strict), exposed_complexes=len(codes - strict),
                        strict_targets=len(clean), exposed_targets=len(groups) - len(clean))

    summaries = {}
    for name, ids in strata.items():
        subset = {p: {t: arm[t] for t in ids} for p, arm in arms.items()}
        summaries[name] = dict(
            targets=len(ids), total=sum(len(groups[t]) for t in ids),
            profiles={p: summarize_targets(arm, draws, seed) for p, arm in subset.items()},
            paired={f'{b}_minus_{a}': summarize_targets(subset[a], draws, seed, subset[b])
                    for a, b in combinations(arms, 2)})
    return dict(exposure=exposure, strata=summaries, per_target=arms,
                bootstrap=dict(draws=draws, seed=seed, confidence=0.95))


def replay_g1(rows, run, folder, binary, fd):
    plan = json.loads((folder/'plan.json').read_text())
    attempts = folder/'attempts.jsonl'
    receipt = dict(binary=digest(binary), plan=digest(folder/'plan.json'), attempts=digest(attempts))
    require(plan['binary']==receipt['binary'] and plan['fd']==fd and
            plan['run']==digest(run/'summary.json'), 'feature source drift')
    for row,line in zip(rows,attempts.read_text().splitlines(),strict=True):
        rec = json.loads(line)
        code = row['code']
        require(rec['code']==code, 'feature identity drift')
        row['g1'] = None
        if any(row[p] is None for p in PROFILES):
            require(rec['status']=='no_native_pair', 'unexpected feature score')
            continue
        cmd = [str(binary),*[str(run/code/p/f'{p}.fdmol') for p in ('receptor','ligand')]]
        stdout = folder/f'{code}.stdout'
        require(rec['cmd']==cmd and rec['status']=='scored' and rec['returncode']==0 and
                rec['stdout']==digest(stdout), 'feature receipt drift')
        fresh = subprocess.run(cmd,check=True,capture_output=True,timeout=120).stdout
        require(fresh==stdout.read_bytes(), 'feature replay drift')
        values,flags = parse_features(fresh.decode(),row)
        require(values==rec['features'] and flags==rec['flags'], 'feature values drift')
        row['g1'] = values['g1_key']
    require(receipt['binary']==digest(binary) and receipt['attempts']==digest(attempts), 'feature drift')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'run', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--overlap', type=Path, help='verify Panel v2 audit and stratify whole targets')
    parser.add_argument('--g1', nargs=2, type=Path, metavar=('FEATURE_RUN','FEATURE_BINARY'))
    args = parser.parse_args()
    rows, plan = collect(args.root.resolve(), args.run.resolve())
    strict = overlap = None
    if args.overlap:
        receipt = args.overlap / 'summary.json'
        overlap = digest(receipt)
        strict = strict_ids(args.overlap, rows, args.root.resolve())['strict']
        require(overlap == digest(receipt), 'overlap changed')
    features = None
    if args.g1:
        features = replay_g1(rows,args.run.resolve(),args.g1[0],args.g1[1].resolve(),plan['binary'])
    result = report(rows, strict)
    result['features'] = features
    result.update(binary=plan['binary'], run=digest(args.run / 'summary.json'), overlap=overlap,
                  script=digest(__file__), stats=digest(stats.__file__))
    args.out.mkdir()
    atomic_json(args.out / 'summary.json', result)
    return 3 if any(arm['missing'] for arm in result['strata']['all']['profiles'].values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
