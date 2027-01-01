"""Exact journal lineage for clean, interrupted and file-limit recovery."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import recovery_wave as wave


class RecoveryLineageTest(unittest.TestCase):
    def setUp(self):
        self.tasks = [dict(task_id=k, seed=i, receptor='r') for i, k in enumerate('abc')]
        self.batch = dict(
            verified_tasks_reused=1, configuration=dict(backend='cpu', verify_overlap_receptors=4),
            accounting=dict(completed=3, tasks_total=3, pipeline_drained=True,
                            credits_released=True, failed=0, cancelled=0),
            tasks=[dict(t, attempts=1 + (t['task_id'] == 'b'), status='completed',
                        total_evaluations=12, evaluations_complete=True, device_ordinal=None)
                   for t in self.tasks])
        self.before = [dict(kind='header'), dict(kind='intent', task_id='a', attempt=1),
                       dict(kind='intent', task_id='b', attempt=1), dict(kind='db_commit', task_id='a', attempt=1)]
        self.events = copy.deepcopy(self.before) + [
            dict(kind='intent', task_id='b', attempt=2), dict(kind='intent', task_id='c', attempt=1),
            dict(kind='db_commit', task_id='c', attempt=1), dict(kind='db_commit', task_id='b', attempt=2),
            dict(kind='finalized')]

    def check(self):
        wave.validate_lineage(self.batch, self.events, self.before, self.tasks, True)

    def test_cpu_execution_must_be_complete_and_on_cpu(self):
        wave.validate_execution(self.batch, self.events, 'cpu', 3)
        for change in [dict(status='failed'), dict(evaluations_complete=False), dict(total_evaluations=0),
                       dict(device_ordinal=0), dict(total_evaluations=True), dict(evaluations_complete=1)]:
            batch = copy.deepcopy(self.batch)
            batch['tasks'][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                wave.validate_execution(batch, self.events, 'cpu', 3)

    def test_recovery_preserves_prefix_and_retries_only_open_intents(self):
        self.check()
        for i, change in [(1, dict(attempt=2)), (4, dict(task_id='a')), (4, dict(attempt=3)),
                          (5, dict(attempt=2)), (6, dict(task_id='b')), (8, dict(kind='observed'))]:
            original = self.events[i]
            self.events[i] = {**original, **change}
            with self.subTest(index=i, change=change), self.assertRaises(ValueError):
                self.check()
            self.events[i] = original
        self.events[7]['attempt'] = 1
        with self.assertRaises(ValueError):
            self.check()
        self.events[7]['attempt'] = 2
        self.events[5], self.events[6] = self.events[6], self.events[5]
        with self.assertRaises(ValueError):
            self.check()
        self.events[5], self.events[6] = self.events[6], self.events[5]
        self.events.insert(-1, dict(kind='finalized'))
        with self.assertRaises(ValueError):
            self.check()

    def test_recovery_rejects_manifest_drift(self):
        for change in [dict(seed=8), dict(receptor='other'), dict(task_id='a'), dict(attempts=1)]:
            row = self.batch['tasks'][1]
            self.batch['tasks'][1] = {**row, **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check()
            self.batch['tasks'][1] = row
        self.batch['verified_tasks_reused'] = 0
        with self.assertRaises(ValueError):
            self.check()

    def test_clean_run_has_no_reuse_or_retry(self):
        self.before = []
        self.batch['verified_tasks_reused'] = 0
        self.batch['tasks'][1]['attempts'] = 1
        self.events.pop(4)
        self.events[6]['attempt'] = 1
        self.check()
        self.events.insert(4, dict(kind='intent', task_id='b', attempt=2))
        with self.assertRaises(ValueError):
            self.check()
