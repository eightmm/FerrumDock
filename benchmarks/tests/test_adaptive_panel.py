import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import adaptive_panel as ap


def load(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


class AdaptivePanelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = ['a', 'b', 'c']
        self.roster = {t: t for t in self.ids}
        # Exercise the real prefix generator and stop rule without a chemistry installation.
        self.embed = Mock(side_effect=self.embed_attempt)
        self.pool = SimpleNamespace(
            states=SimpleNamespace(embed=self.embed),
            symmetry=lambda smiles: (SimpleNamespace(name=smiles, GetNumHeavyAtoms=lambda: 1), ()),
            lib=SimpleNamespace(pi=SimpleNamespace(load_backend=lambda: None),
                                symmetry_rmsd=lambda a, b, automorphisms: 0.0,
                                _heavy_coords_from_sdf_block=lambda block: [(0., 0., 0.)]))
        self.enterContext(patch.dict(sys.modules, pool_depth=self.pool))
        self.enterContext(patch.object(ap, 'protocol', return_value=(
            dict(split='dev', roster=self.ids, schema='test'), self.roster)))
        self.enterContext(patch.object(ap.ad.relax, 'relax', side_effect=self.relax_attempt))
        self.enterContext(patch.object(ap.ad.hy, 'descriptor', return_value=lambda xyz: xyz))
        self.enterContext(patch.object(ap.ad.hy, 'distance', return_value=0.0))

    def embed_attempt(self, mol, seed, **flags):
        if mol.name == 'b' or seed == 3330:
            raise ValueError('embedding failed')
        return str(seed).encode()

    def relax_attempt(self, block, mol, report):
        failed = int(block) == 3331
        report.update(status=int(failed), converged=not failed, energy_before=3., energy_after=2.)
        if failed:
            raise RuntimeError('unconverged')
        return block

    def generate(self, name, **kwargs):
        output = self.root / name
        return output, ap.generate(self.root, output, 'dev', **kwargs)

    def replay(self, runs, **kwargs):
        sources, seals = zip(*runs)
        return ap.replay(self.root, self.root / 'report', 'dev', sources, seals, **kwargs)

    def reseal(self, source, name, data):
        (source / name).write_bytes(data)
        seal = load(source / 'seal.json')
        seal[name] = ap.sha(source / name)
        (source / 'seal.json').write_bytes(ap.encode(seal))
        return source, ap.sha(source / 'seal.json')

    def test_suffix_audit_checks_prefix_before_counting_coverage(self):
        import adaptive_suffix as audit
        source, _ = self.generate('raw',targets=['a'])
        prefix = load(source/'a.json')
        self.assertEqual(len(prefix),128)
        full = prefix + [dict(prefix[-1], seed=3330+i, small_ring=bool(i&2), random_coords=bool(i&1))
                         for i in range(len(prefix),512)]
        path = self.root/'a.json'
        path.write_bytes(ap.encode(full))
        job = ('a','a',source,self.root,False)
        row = audit.measure(job)
        self.assertEqual((row['suffix_eligible'],row['suffix_covered']),(384,384))
        full[3]['coords'][0][0] = 0.1
        path.write_bytes(ap.encode(full))
        with self.assertRaisesRegex(ValueError,'prefix drift'):
            audit.measure(job)

    def test_fixed_roster_and_source_anchors(self):
        panel = self.root / 'panel.json'
        panel.write_bytes(ap.encode(dict(targets={t: dict(split='dev') for t in self.ids})))
        sources = {}
        for name, ids in [('primary', ['c', 'a']), ('supplement', ['b'])]:
            folder = self.root / name
            folder.mkdir()
            plan = dict(panel=ap.sha(panel), prepared={t: dict(smiles=t) for t in ids})
            (folder / 'plan.json').write_bytes(ap.encode(plan))
            sources[name] = ap.sha(folder / 'plan.json')
            (folder / 'all.seal.json').write_bytes(ap.encode(dict(plan=sources[name])))
        with (patch.object(ap, 'PANEL', panel), patch.object(ap, 'PANEL_SHA', ap.sha(panel)),
              patch.object(ap, 'SOURCES', {'dev': sources}), patch.object(ap, 'SIZES', {'dev': 3})):
            self.assertEqual(list(ap.roster(self.root, 'dev').items()), list(self.roster.items()))
            plan['prepared']['b']['smiles'] = 'changed'
            (folder / 'plan.json').write_bytes(ap.encode(plan))
            (folder / 'all.seal.json').write_bytes(ap.encode(dict(plan=ap.sha(folder / 'plan.json'))))
            with self.assertRaisesRegex(ValueError, 'changed source'):
                ap.roster(self.root, 'dev')

    def test_sharded_live_stop_and_sealed_aggregate_keep_every_failure(self):
        first = self.generate('even', shard=(0, 2))
        second = self.generate('odd', shard=(1, 2))
        self.assertEqual(self.embed.call_count, 128 + 128 + 512)
        self.assertEqual([call.args[1] for call in self.embed.call_args_list[:128]], list(range(3330, 3458)))
        self.assertEqual(load(first[0] / 'plan.json')['targets'], ['a', 'c'])
        raw = load(first[0] / 'a.json')
        self.assertEqual([r['error'] for r in raw[:2]], ['embedding failed', 'unconverged'])
        self.assertEqual(len(raw), 128)
        self.embed.reset_mock()
        digest = self.replay([second, first])
        self.embed.assert_not_called()
        report = self.root / 'report'
        self.assertEqual(ap.sha(report / 'seal.json'), digest)
        self.assertEqual(load(report / 'plan.json')['sources'], sorted([first[1], second[1]]))
        self.assertEqual([(r['target'], r['attempts'], r['failed'], r['selected'])
                          for r in table(report / 'trials.csv')],
                         [('a', '128', '2', '1'), ('b', '512', '512', '0'), ('c', '128', '2', '1')])
        self.assertEqual(table(report / 'summary.csv'), [
            dict(split='dev', targets='3', split_targets='3', complete='True', early_stops='2',
                 all_failed='1', budget='1536', attempts='768', failed='516', succeeded='252',
                 saved='768', saved_fraction='0.5')])

    def test_subsets_are_explicit_and_never_double_counted(self):
        run = self.generate('part', targets=['c', 'a'])
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            self.replay([run, run], partial=True)
        with self.assertRaisesRegex(ValueError, 'incomplete split'):
            self.replay([run])
        self.replay([run], partial=True)
        summary, = table(self.root / 'report/summary.csv')
        self.assertEqual((summary['complete'], summary['budget'], summary['saved']), ('False', '1024', '768'))
        for kwargs in (dict(targets=[]), dict(targets=['a', 'a']), dict(targets=['d']),
                       dict(shard=(2, 2)), dict(shard=(0, 4)), dict(shard=(-1, 2)),
                       dict(workers=0), dict(workers=9), dict(workers=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.generate('bad', **kwargs)

    def test_workers_are_bounded_by_the_selected_jobs(self):
        with patch.object(ap, 'ProcessPoolExecutor') as executor:
            pool = executor.return_value.__enter__.return_value
            pool.map.side_effect = map
            run = self.generate('part', targets=['a', 'c'], workers=8)
            executor.assert_called_once_with(max_workers=2)
            self.replay([run], workers=2, partial=True)
            self.assertEqual(pool.map.call_count, 2)

    def test_seal_and_replay_reject_tampering(self):
        source, digest = self.generate('part', targets=['a'])
        (source / 'extra').touch()
        with self.assertRaisesRegex(ValueError, 'unexpected files'):
            self.replay([(source, digest)], partial=True)
        (source / 'extra').unlink()
        (source / 'summary.csv').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'changed file'):
            self.replay([(source, digest)], partial=True)
        changed = self.reseal(source, 'summary.csv', b'bad')
        with self.assertRaisesRegex(ValueError, 'unexpected seal'):
            self.replay([(source, digest)], partial=True)
        with self.assertRaisesRegex(ValueError, 'replay mismatch'):
            self.replay([changed], partial=True)

    def test_replay_checks_prefix_boundary_and_failed_attempts_even_after_resealing(self):
        source, _ = self.generate('part', targets=['a'])
        rows = load(source / 'a.json')
        longer = rows + [dict(rows[i], seed=3458+i) for i in range(128)]
        for bad, message in [(rows[:64], 'premature'), (longer, 'beyond stop'),
                             (rows[:-1], 'invalid prefix'), ([dict(rows[0], seed=9)] + rows[1:], 'attempt 1'),
                             ([dict(rows[0], error='')] + rows[1:], 'failure reason'),
                             ([dict(rows[0], coords=[])] + rows[1:], 'attempt fields'),
                             ([dict(rows[0], relaxation=dict(rows[0]['relaxation'], converged=True))]
                              + rows[1:], 'failed relaxation')]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.replay([self.reseal(source, 'a.json', ap.encode(bad))], partial=True)
