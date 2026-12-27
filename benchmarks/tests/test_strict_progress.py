from contextlib import redirect_stdout
from io import StringIO
import json
import os
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import strict_panel
import strict_progress


class StrictProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root/'run'
        self.run.mkdir()
        # same: unchanged and matched; lost: previously matched, now off; gained: the reverse.
        sources = {}
        self.records = {}
        for target, previous_match, score in (('same', 1, -3.002), ('lost', 1, -4.0), ('gained', 0, -3.002)):
            folder = self.root/target
            folder.mkdir()
            for name in strict_panel.INPUTS:
                (folder/name).write_text('fixture')
            ligand = folder/'ligand.pdbqt'
            ligand.write_text(f'ATOM  {1:5d} C{"":17s}{4:8.3f}{1:8.3f}{3:8.3f}{"":23s}C\n')
            ref = folder/'wheel'
            ref.write_text(f'MODEL 1\nREMARK VINA RESULT: {score} 0 0\n{ligand.read_text()}ENDMDL\n')
            raw = ('numerics=cpp-search-audit\ncpu_workers=8\n'
                   'cpu_mc rng=mt19937-boost182-gcc-v1 seed=42 chains=8 probe_steps=None Work { '
                   f'proposals: {8*105*111}, accepted: 3000, extra_solves: 10, search_calls: 400000, '
                   'refinement_calls: 51, score_calls: 1 }\n'
                   'finalization=vina127 margin=0.0001 slope=1000000 energy_range=100 outside=0 total=1 '
                   'best_penalty=0\nrank=1 affinity=-3.002 penalty=0 coords=[[4, 1, 3]]\n')
            (self.run/f'{target}.stdout').write_text(raw)
            (self.run/f'{target}.stderr').write_text('timing setup_s=1 dock_and_output_s=2\n')
            report = strict_panel.compare_files(raw, folder, ref)
            sha = strict_panel.digest(self.run/f'{target}.stdout')
            previous = dict(report, all_match=previous_match, matching_ranks=previous_match,
                            work=dict(report['work'], search_calls=500000))
            sources[target] = dict(
                directory=str(folder), reference=str(ref), wheel_sha=strict_panel.digest(ref),
                inputs={name: strict_panel.digest(folder/name) for name in strict_panel.INPUTS},
                previous=previous, previous_sha=sha if target == 'same' else 'other')
            self.records[target] = dict(report, target=target, cmd=['binary', str(folder), *strict_panel.FLAGS],
                                        returncode=0, status='completed', sha=sha, previous=previous_match,
                                        same_as_previous=target == 'same')
        self.write('plan.json', dict(flags=strict_panel.FLAGS, tolerance=strict_panel.LIMIT,
                                     binary='sha', targets=sources))
        self.save()
        baseline = patch.object(strict_progress, 'BASELINE', (3, 3, 3, 2, 2))
        baseline.start()
        self.addCleanup(baseline.stop)

    def write(self, name, value):
        (self.run/name).write_text(json.dumps(value) + '\n')

    def save(self):
        rows = list(self.records.values())
        (self.run/'attempts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.write('summary.json', dict(
            planned=3, completed=sum(r['status'] == 'completed' for r in rows),
            matched=sum(r.get('all_match', 0) for r in rows),
            same_as_previous=sum(r.get('same_as_previous', False) for r in rows),
            regressions=[r['target'] for r in rows if r['previous'] and not r.get('all_match')]))

    def main(self):
        out = StringIO()
        with patch.object(sys, 'argv', ['strict_progress', str(self.run)]), redirect_stdout(out):
            code = strict_progress.main()
        return code, json.loads(out.getvalue())

    def test_aggregate_losses_effort_and_unchanged_bytes(self):
        code, report = self.main()
        self.assertEqual(code, 3)
        self.assertEqual((report['verified'], report['lost'], report['gained']), (3, ['lost'], ['gained']))
        self.assertEqual((report['unchanged_bytes'], report['changed_bytes'], report['failures']), (1, 2, {}))
        self.assertEqual((report['before']['work']['search_calls'], report['after']['work']['search_calls']),
                         (1500000, 1200000))
        self.assertEqual((report['before']['all_match'], report['after']['all_match']), (2, 2))

    def test_exit_zero_without_losses(self):
        plan = json.loads((self.run/'plan.json').read_text())
        plan['targets']['lost']['previous'].update(all_match=0, matching_ranks=0)
        self.write('plan.json', plan)
        self.records['lost']['previous'] = 0
        self.save()
        with patch.object(strict_progress, 'BASELINE', (3, 3, 3, 1, 1)):
            code, report = self.main()
        self.assertEqual((code, report['lost']), (0, []))

    def test_failed_and_missing_attempts_are_losses_without_effort(self):
        self.records['same'] = dict(target='same', previous=1, status='failed', error='nonzero exit')
        del self.records['gained']
        self.save()
        code, report = self.main()
        self.assertEqual((code, report['attempted'], report['verified']), (1, 2, 1))
        self.assertEqual(set(report['failures']), {'same', 'gained'})
        self.assertEqual(report['lost'], ['lost', 'same'])
        self.assertEqual(report['before']['work']['search_calls'], 500000)
        self.assertEqual(report['unchanged_bytes'], 0)

    def test_tampered_target_evidence_is_not_counted(self):
        for name, path in (('stdout', self.run/'same.stdout'), ('stderr', self.run/'same.stderr'),
                           ('input', self.root/'same'/'receptor.fdmol'), ('wheel', self.root/'same'/'wheel')):
            original = path.read_text()
            path.write_text(original + 'changed\n')
            with self.subTest(name=name):
                code, report = self.main()
                self.assertEqual((code, list(report['failures']), report['verified']), (1, ['same'], 2))
            path.write_text(original)
        for key, value in (('matching_ranks', 0), ('same_as_previous', False), ('returncode', 1),
                           ('cmd', ['binary']), ('work', {})):
            original = self.records['same'][key]
            self.records['same'][key] = value
            self.save()
            with self.subTest(key=key):
                code, report = self.main()
                self.assertEqual((code, list(report['failures'])), (1, ['same']))
            self.records['same'][key] = original

    def test_reject_unusable_run(self):
        attempts = (self.run/'attempts.jsonl').read_text()
        for bad in (attempts[:-1], attempts + attempts.splitlines(keepends=True)[0],
                    attempts.replace('"target": "same"', '"target": "other"'), 'null\n'):
            (self.run/'attempts.jsonl').write_text(bad)
            with self.subTest(bad=bad[-40:]):
                code, report = self.main()
                self.assertEqual((code, list(report)), (1, ['error']))
        self.save()
        self.write('summary.json', {})
        self.assertIn('summary drift', self.main()[1]['error'])
        (self.run/'summary.json').unlink()
        code, report = self.main()
        self.assertEqual((code, report['run_complete']), (1, False))
        with patch.object(strict_progress, 'BASELINE', strict_panel.LIMIT):
            self.assertIn('baseline changed', self.main()[1]['error'])


@unittest.skipUnless(os.environ.get('FD_STRICT_RUN'), 'set FD_STRICT_RUN to a saved strict_panel run')
class SavedStrictRunTests(unittest.TestCase):
    def test_no_failures_or_previously_matched_losses(self):
        report = strict_progress.aggregate(Path(os.environ['FD_STRICT_RUN']))
        self.assertTrue(report['run_complete'])
        self.assertEqual((report['failures'], report['lost']), ({}, []))


if __name__ == '__main__':
    unittest.main()
