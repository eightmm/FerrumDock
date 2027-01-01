"""Fresh reports must recheck the local manifests, not just an earlier proof."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import compare_overlap
import soak_report
from scale_wave import execution_flags, sha, soak_steps
from verify_scale import ordered_mapping


class FreshReports(unittest.TestCase):
    def test_reject_late_oom_in_warm_or_measured_manifest(self):
        for soak in (False, True):
            for warm in (False, True):
                for field in ('workspace_oom_splits', 'workspace_oom_exact_retries', 'grid_oom_exact_retries'):
                    for drift in (False, True):
                        with self.subTest(soak=soak, warm=warm, field=field, drift=drift), \
                                tempfile.TemporaryDirectory() as tmp:
                            self.check_manifest(Path(tmp), soak, warm, field, drift)

    def test_soak_rejects_non_oom_telemetry_drift_before_reporting_verified_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.check_manifest(Path(tmp), True, False, 'peak_pending_chunks', True)

    def check_manifest(self, root, soak, warm, field, drift):
        size = 100000 if soak else 1
        flags = execution_flags(True, False, True)
        if soak:
            flags[flags.index('--mc-steps') + 1] = str(soak_steps(1))
            flags.append('--progress')
        reader = root / 'reader'
        reader.write_bytes(b'')
        plan = dict(soak_hours=1, binary='binary', library='library', reader=sha(reader),
                    flags=flags, sizes=[size], multi=True)
        (root / 'plan.json').write_text(json.dumps(plan))
        source = root / f'{size}.json'
        source.write_text(json.dumps(dict(tasks=[dict(task_id='one')])))
        records = []
        for name in ('warm', str(size)):
            directory = root / name
            directory.mkdir()
            counters = dict(workspace_oom_splits=0)
            if (name == 'warm') == warm:
                counters[field] = 1
            records.append(dict(name=name, kernel='kernel', cmd=flags, status='ok', returncode=0,
                                count=size, manifest_sha256=sha(source), wall_ms=3600000,
                                batches=dict(workspace_oom_splits=0) if drift else counters))
            cfg = dict(ordered_pair_gradients=True, cuda_mapping=ordered_mapping(False))
            (directory / 'batch_manifest.json').write_text(json.dumps(dict(configuration=cfg, batches=counters)))
        for filename in ('attempts.jsonl', 'verified.jsonl'):
            (root / filename).write_text(''.join(json.dumps(r) + '\n' for r in records))
        # Stop before general roster validation: only the batch counters are under test.
        reason = 'OOM counters differ' if drift else 'fresh scale qualification forbids OOM'
        if field == 'peak_pending_chunks':
            reason = 'batch telemetry drift'
        with self.assertRaisesRegex(ValueError, reason):
            if soak:
                with patch.object(soak_report, 'validate_receipt', return_value=dict(
                        mc_proposals_requested=size * 1024 * soak_steps(1))):
                    soak_report.audit(root, root / 'plan.json')
            else:
                compare_overlap.inspect(root, reader, size, True)
