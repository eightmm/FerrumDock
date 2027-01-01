"""Manifest bindings in fresh comparison receipts, including legacy archives."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
from overlap_pairs import validate_receipt
from scale_wave import sha


class BatchReceipt(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        (root/'1000').mkdir()
        for name in ('plan.json', 'verified.jsonl', '1000/results.parquet'):
            (root/name).write_text(name)
        self.warm = root/'warm/batch_manifest.json'
        self.measured = root/'1000/batch_manifest.json'
        self.identity = dict(binary='b', ptx='p', library='l', roster='r')
        self.report = dict(n=1000, roster='r', receptor_count=4, effort={'calls': 2},
                           sha256=sha(root/'1000/results.parquet'))
        self.proof = dict(self.identity, source_verified=True, multi=True, reports=[self.report],
                          plan_sha256=sha(root/'plan.json'), records_sha256=sha(root/'verified.jsonl'))

    def validate(self, **changes):
        return validate_receipt(self.root, 1000, self.identity, dict(self.proof, **changes))

    def test_ordinary_legacy_receipt_without_manifest_digests(self):
        self.assertEqual(self.validate(), self.report['effort'])
        self.assertEqual(self.validate(warm_batch_verified=False, warm_batch_sha256=None), self.report['effort'])

    def test_warm_receipt_cannot_be_downgraded_by_removing_directory(self):
        self.warm.parent.mkdir()
        self.warm.write_text('warm')
        self.proof.update(warm_batch_verified=True, warm_batch_sha256=sha(self.warm))
        self.assertEqual(self.validate(), self.report['effort'])
        self.warm.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'warm batch'):
            self.validate()
        self.warm.unlink()
        self.warm.parent.rmdir()
        with self.assertRaisesRegex(ValueError, 'warm batch'):
            self.validate()

    def test_incomplete_or_contradictory_warm_claims(self):
        for fields in (dict(warm_batch_verified=True), dict(warm_batch_sha256='digest'),
                       dict(warm_batch_verified=0, warm_batch_sha256=None),
                       dict(warm_batch_verified=False, warm_batch_sha256='digest')):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, 'warm batch'):
                self.validate(**fields)
        self.warm.parent.mkdir()
        self.warm.write_text('new')
        with self.assertRaisesRegex(ValueError, 'warm batch'):
            self.validate(warm_batch_verified=False, warm_batch_sha256=None)

    def test_measured_receipt_checks_the_manifest_when_bound(self):
        self.measured.write_text('measured')
        self.report['batch_sha256'] = sha(self.measured)
        self.assertEqual(self.validate(), self.report['effort'])
        self.measured.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'measured batch'):
            self.validate()
        self.measured.unlink()
        with self.assertRaisesRegex(ValueError, 'measured batch'):
            self.validate()
