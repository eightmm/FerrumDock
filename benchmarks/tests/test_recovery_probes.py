import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from recovery_wave import digest, probe_requests, verify_finalized_resume


class RecoveryProbes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.manifest = root/'manifest.json'
        self.tasks = [dict(task_id=key, seed=seed, ligand_row=i)
                      for i, (key, seed) in enumerate([('a', 2**64-1), ('b', 42), ('c', 0)])]
        self.data = dict(schema_version='fd-screen-manifest-v1', tasks=self.tasks)
        self.manifest.write_text(json.dumps(self.data))
        self.resumed = root/'resumed'
        self.resumed.mkdir()
        self.journal = self.resumed/'journal.jsonl'
        self.journal.write_bytes(b'complete row\ntorn tail')
        self.original_hash = digest(self.journal)
        stage = self.resumed/'.screen-journal'
        stage.mkdir()
        (stage/'checkpoint').write_bytes(b'private state')

    def test_independent_manifest_mutations_on_full_private_copies(self):
        seen = {}

        def reject(name, folder, src, *, expected, diagnostic):
            self.assertIsNone(expected)
            self.assertEqual(diagnostic, 'screen resume request or shard digest mismatch')
            self.assertNotEqual(folder, self.resumed)
            self.assertNotEqual(src, self.manifest)
            self.assertFalse((folder/'journal.jsonl').samefile(self.journal))
            self.assertEqual(digest(folder/'journal.jsonl'), self.original_hash)
            checkpoint = folder/'.screen-journal/checkpoint'
            self.assertEqual(checkpoint.read_bytes(), b'private state')
            checkpoint.write_bytes(b'probe-only change')
            seen[name] = json.loads(src.read_text())

        probe_requests(reject, self.manifest, self.resumed, self.original_hash)
        first, second, third = self.tasks
        self.assertEqual(seen, {
            'reject-changed-seed': dict(self.data, tasks=[dict(first, seed=2**64-2), second, third]),
            'reject-task-order': dict(self.data, tasks=[second, first, third]),
        })
        self.assertEqual(json.loads(self.manifest.read_text()), self.data)
        self.assertEqual(digest(self.journal), self.original_hash)
        self.assertEqual((self.resumed/'.screen-journal/checkpoint').read_bytes(), b'private state')

    def test_rejects_copied_journal_damage(self):
        def damage(name, folder, src, **kwargs):
            (folder/'journal.jsonl').write_bytes(b'complete row\n')

        with self.assertRaisesRegex(ValueError, 'modified copied journal'):
            probe_requests(damage, self.manifest, self.resumed, self.original_hash)
        self.assertEqual(digest(self.journal), self.original_hash)

    def test_rejects_original_journal_damage(self):
        def damage(*args, **kwargs):
            self.journal.write_bytes(b'changed')

        with self.assertRaisesRegex(ValueError, 'modified original journal'):
            probe_requests(damage, self.manifest, self.resumed, self.original_hash)

    def test_rejects_unexpected_publication(self):
        def publish(name, folder, src, **kwargs):
            (folder/'batch_manifest.json').write_text('{}')

        with self.assertRaisesRegex(ValueError, 'unexpectedly finalized'):
            probe_requests(publish, self.manifest, self.resumed, self.original_hash)

    def test_finalized_resume_checks_all_published_bytes(self):
        names = ('journal.jsonl', 'results.parquet', 'batch_manifest.json', 'batch_summary.tsv')
        for name in names:
            (self.resumed/name).write_bytes(b'original')
        run = Mock()
        hashes = verify_finalized_resume(run, self.resumed)
        run.assert_called_once_with('sealed', self.resumed)
        self.assertEqual(hashes, {name: digest(self.resumed/name) for name in names})
        for name in names:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'modified ' + name):
                verify_finalized_resume(lambda *_: (self.resumed/name).write_bytes(b'rewritten'), self.resumed)
