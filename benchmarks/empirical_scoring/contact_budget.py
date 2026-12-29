"""CH52/55 CPU research-only sealed replay: first-half contact archive budget rule.

Uses the pinned CE raw prepared-ladders=2 sets (cooperative_clusters.SOURCES)
to choose each seed's SECOND half between `split` (same conformer) and
`diverse2` (second conformer) using ONLY a persistent typed-contact archive
(pf.Pocket.fp) across first-half proposals and first-half structure count.

Fixed preregistered no-reference rule per seed; compares against both pinned
historical controls (`split` and `diverse2`) while charging search evaluations,
post-search direct calls, and contact fingerprint calls, and keeping no-pose
and incomplete trials in all denominators. CPU research replay only; does not
claim GPU execution, speedup, or production promotion.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import numpy as np

import cooperative_ensemble as ce
import elite_migration as em
import pocket_frames as pf
from cooperative_clusters import SOURCES

POLICY_NAME = 'contact_budget'
MIN_STRUCTURES = 3
MIN_CONTACTS = 6
MIN_UNIQUE_FPS = 2
RULE = dict(
    name='ch52_55_contact_archive_v1',
    min_structures=MIN_STRUCTURES,
    min_contacts=MIN_CONTACTS,
    min_unique_fps=MIN_UNIQUE_FPS,
    fallback_on_incomplete='diverse2',
    fallback_on_no_pose='diverse2',
    cluster_cutoff_angstrom=2.0,
)
CONTROL_SUMMARY_FIELDS = ('evals', 'post', 'errors', 'failed', 'empty', 'top1', 'top3', 'top9', 'pool')


class ContactArchive:
    """Persistent typed-contact archive accumulated across first-half proposals only."""

    def __init__(self):
        self.contacts = set()
        self.fingerprints = set()
        self.evaluated = 0

    def record(self, proposal, fp_fn):
        _, slot, _, xyz = proposal
        ce.require(slot == 0, 'archive accepts first-half proposals only')
        fp = fp_fn(xyz)
        self.contacts.update(fp)
        if fp:
            self.fingerprints.add(frozenset(fp))
        self.evaluated += 1
        return fp

    def ingest(self, proposals, fp_fn):
        for proposal in sorted(proposals, key=lambda x: (x[2], x[0])):
            self.record(proposal, fp_fn)
        return self


def decide(first_run, first_pool, perms, pocket):
    """Fixed preregistered no-reference rule using only first-half contacts and structures."""
    complete = first_run['status'] in ce.COMPLETE_STATUSES
    no_pose = not first_pool
    before = pocket.contacts
    archive = ContactArchive()
    if complete and first_pool:
        archive.ingest(first_pool, lambda xyz: pocket.fp(xyz, pocket.donor))
        structures = len(ce.select(first_pool, perms))
    else:
        structures = 0
    contact_calls = pocket.contacts - before
    ce.require(contact_calls == archive.evaluated, 'contact accounting drift')

    if not complete:
        chosen, reason = 'diverse2', 'incomplete'
    elif no_pose or structures == 0:
        chosen, reason = 'diverse2', 'no_pose'
    elif structures < MIN_STRUCTURES:
        chosen, reason = 'diverse2', 'low_structures'
    elif len(archive.contacts) < MIN_CONTACTS:
        chosen, reason = 'diverse2', 'low_contacts'
    elif len(archive.fingerprints) < MIN_UNIQUE_FPS:
        chosen, reason = 'diverse2', 'low_contact_diversity'
    else:
        chosen, reason = 'split', 'retained_split'

    return dict(
        chosen=chosen,
        reason=reason,
        first_incomplete=int(not complete),
        first_no_pose=int(no_pose),
        first_proposals=archive.evaluated,
        first_structures=structures,
        archive_contacts=len(archive.contacts),
        archive_fingerprints=len(archive.fingerprints),
        contact_calls=contact_calls,
    )


def replay_seed(target, seed, first_part, same_part, div_part, distinct_diverse,
                perms, ref, pocket, pinned_controls, torsions):
    """Verify both pinned controls and evaluate the first-half-only choice for one seed."""
    ce.require(distinct_diverse in (1, 2), 'invalid distinct conformer count')
    controls = {}
    for name, second_part, distinct in (
        ('split', same_part, 1),
        ('diverse2', div_part, distinct_diverse),
    ):
        row = em.outcome(target, seed, name, [first_part, second_part], perms, ref)
        row['distinct'] = distinct
        pinned = pinned_controls[name]
        ce.require(all(str(value) == str(pinned[key]) for key, value in row.items()),
                   f'{name} control drift')
        controls[name] = row

    info = decide(first_part[0], first_part[1], perms, pocket)
    can_diversify = int(distinct_diverse > 1)

    def decorate(base, method, chosen, reason, contact_info):
        return dict(
            base,
            method=method,
            chosen=chosen,
            reason=reason,
            chose_diverse=int(chosen == 'diverse2'),
            can_diversify=can_diversify,
            effective_diverse=int(chosen == 'diverse2' and can_diversify),
            first_incomplete=info['first_incomplete'],
            first_no_pose=info['first_no_pose'],
            first_proposals=contact_info['first_proposals'],
            first_structures=contact_info['first_structures'],
            archive_contacts=contact_info['archive_contacts'],
            archive_fingerprints=contact_info['archive_fingerprints'],
            contact_calls=contact_info['contact_calls'],
            torsions=torsions,
        )

    zero_contact = dict(
        first_proposals=0,
        first_structures=0,
        archive_contacts=0,
        archive_fingerprints=0,
        contact_calls=0,
    )
    split_row = decorate(controls['split'], 'split', 'split', 'control', zero_contact)
    div_row = decorate(controls['diverse2'], 'diverse2', 'diverse2', 'control', zero_contact)
    policy_row = decorate(controls[info['chosen']], POLICY_NAME, info['chosen'], info['reason'], info)
    return split_row, div_row, policy_row


def summarize(triples, seeds, split):
    """Compare policy against both pinned controls overall and by torsion stratum."""
    ce.require(bool(triples), 'no replayed trials')
    split_rows, div_rows, policy_rows = map(list, zip(*triples, strict=True))
    summary = []
    for group in ('all', '0-7', '8+'):
        def keep(rows):
            return [r for r in rows if group == 'all' or (r['torsions'] >= 8) == (group == '8+')]

        p_sub = keep(policy_rows)
        if not p_sub:
            continue
        for ctrl_name, ctrl_all in (('split', split_rows), ('diverse2', div_rows)):
            c_sub = keep(ctrl_all)
            row = ce.contrast(p_sub, c_sub, seeds, split, ce.BASE[-1], POLICY_NAME, ce.BASE[-1], ctrl_name)
            row.update(
                group=group,
                backend='single_thread_cpu_fp64_vina_grid',
                gpu_claimed=False,
                chose_split=sum(r['chosen'] == 'split' for r in p_sub),
                chose_diverse=sum(r['chose_diverse'] for r in p_sub),
                effective_diverse=sum(r['effective_diverse'] for r in p_sub),
                first_incomplete=sum(r['first_incomplete'] for r in p_sub),
                first_no_pose=sum(r['first_no_pose'] for r in p_sub),
                first_proposals=sum(r['first_proposals'] for r in p_sub),
                contact_calls=sum(r['contact_calls'] for r in p_sub),
                **{'control_' + k: sum(r[k] for r in c_sub) for k in CONTROL_SUMMARY_FIELDS},
            )
            summary.append(row)
    return summary


def study(local, root, split, out, workers=4):
    ce.require(split in SOURCES and 1 <= workers <= 12, 'invalid split or worker count')
    import fdprep_state_library as lib
    lib.pi.load_backend()

    raw = root / f'ce-l2-{split}-1'
    prev = root / f'ce-l2-{split}-1-report/trials.csv'
    ce.require((ce.sha(raw / 'seal.json'), ce.sha(prev)) == SOURCES[split], 'historical control changed')
    plan = ce.read(raw / 'plan.json')
    ce.require(not plan['pilot'] and plan['split'] == split and plan['ladders'] == 2, 'invalid baseline')
    source = ce.library(root / ('expand1' if split == 'dev' else 'expand-held1'), split)
    ids = sorted(source)
    hashes = ce.check_jobs(raw, plan, ids, ce.SEEDS, source)
    meta = ce.read(ce.PANEL)['targets']

    with prev.open(newline='') as f:
        controls = {
            (r['target'], int(r['seed']), r['method']): r
            for r in csv.DictReader(f)
            if r['arm'] == ce.BASE[-1] and r['method'] in ('split', 'diverse2')
        }
    expected = {(t, s, m) for t in ids for s in ce.SEEDS for m in ('split', 'diverse2')}
    ce.require(set(controls) == expected, 'incomplete pinned control table')

    out.mkdir()

    def one(t):
        v = source[t]
        mol, perms = ce.symmetry(v['smiles'])
        perms = np.asarray(perms)
        c = ce.recipes(v)['diverse2'][1][0]

        def load(i, j):
            n = ce.TOTAL // 2
            label = f'{t}-{i}-{j}-{n}'
            job = plan['jobs'][label]
            ce.require((t, i, j, n) == (job['target'], job['index'], job['slot'], job['cap']),
                       'incorrect stream')
            for name in ('receptor.fdmol', 'receptor.pdbqt', 'box.json'):
                ce.require(job['hashes'][name] == meta[t]['files'][name]['sha256'],
                           'receptor or box mismatch')
            folder = raw / 'fixtures' / str(i) / t
            return em.checked_stream(raw / (label + '.jsonl'), hashes[label], folder, job,
                                     v['selected'][i], [s + 1000 * j for s in ce.SEEDS])

        first = load(0, 0)
        same = load(0, 1)
        div = same if c == 0 else load(c, 1)
        pocket = pf.Pocket(raw / 'fixtures' / '0' / t, v['selected'][0], v['selected'][c])
        ref = em.references(local, 'panel', t, v, mol, perms)
        torsions = meta[t]['ligand']['active_torsions']

        triples = []
        for seed in ce.SEEDS:
            pinned = {m: controls[t, seed, m] for m in ('split', 'diverse2')}
            triples.append(replay_seed(
                t, seed, first[-1][seed], same[-1][seed + 1000], div[-1][seed + 1000],
                1 + int(c != 0), perms, ref, pocket, pinned, torsions,
            ))
        ce.require(pocket.contacts == sum(p['contact_calls'] for _, _, p in triples),
                   'target contact accounting drift')
        return triples

    with ThreadPoolExecutor(workers) as pool:
        batches = list(pool.map(one, ids))

    triples = [triple for batch in batches for triple in batch]
    summary = summarize(triples, ce.SEEDS, split)
    all_rows = [row for triple in triples for row in triple]
    ce.save(out / 'trials.csv', all_rows)
    ce.save(out / 'summary.csv', summary)
    receipt = dict(
        schema='ch52-55-contact-budget-v1',
        split=split,
        backend='single_thread_cpu_fp64_vina_grid',
        gpu_claimed=False,
        rule=RULE,
        sources=list(SOURCES[split]),
        targets=len(ids),
        seeds=list(ce.SEEDS),
        runner=ce.sha(Path(__file__)),
        modules={
            m.name: ce.sha(m)
            for m in map(Path, (ce.__file__, em.__file__, pf.__file__, Path(pf.__file__).with_name('contacts25.py')))
        },
        trials=ce.sha(out / 'trials.csv'),
        summary=ce.sha(out / 'summary.csv'),
    )
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local', 'root', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--split', choices=SOURCES, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    study(args.local.resolve(), args.root.resolve(), args.split, args.out.resolve(), args.workers)
