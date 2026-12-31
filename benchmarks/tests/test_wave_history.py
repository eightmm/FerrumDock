import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
from recovery_wave import (
    DRAIN_KEYS,
    WAVE_EXIT_ZERO_KEYS,
    WAVE_HISTORY_LIMIT,
    WAVE_INT_KEYS,
    validate_drain,
    validate_wave_history,
)


def make_sample(**overrides):
    sample = dict(
        phase='exit',
        device_ordinal=None,
        terminal=512,
        unfinished=0,
        owner_elapsed_ms=250.0,
        ready=0,
        grid_charge_bytes=4096,
        idle_workspace_charge_bytes=0,
        running_batches=0,
        occupied_slots=0,
        grid_pins=0,
        pending_loads=0,
        work_bytes=0,
        host_items=0,
        host_bytes=0,
        staging_bytes=0,
        output_items=0,
        output_bytes=0,
        ready_wait_attempts=512,
        max_ready_wait_ms_so_far=1.250,
    )
    sample.update(overrides)
    return sample


def make_manifest(backend='cpu', count=600, reused=88, interval=256):
    fresh = count - reused
    is_cuda = backend == 'cuda'
    cfg = dict(
        backend=backend,
        routing='single-device' if is_cuda else 'cpu',
        devices=1 if is_cuda else 0,
        device_ordinals=[0] if is_cuda else [],
        max_inflight=32 if is_cuda else 8,
        max_inflight_per_device=32 if is_cuda else 8,
        host_budget_bytes=64 * 1024 * 1024,
        device_budget_bytes=512 * 1024 * 1024,
        grid_cache_entries=4,
        resident_mc=is_cuda,
        ragged_mc=False,
        reuse_workspaces=is_cuda,
        dynamic_slots=is_cuda,
    )
    if is_cuda:
        cfg['resident_stream_limit'] = 16
        cfg['verify_overlap'] = 16
    dev = 0 if is_cuda else None
    live = make_sample(
        phase='live',
        device_ordinal=dev,
        terminal=256,
        unfinished=fresh - 256,
        owner_elapsed_ms=120.5,
        ready=2,
        grid_charge_bytes=8 * 1024 * 1024,
        idle_workspace_charge_bytes=4 * 1024 * 1024 if is_cuda else 0,
        running_batches=1,
        occupied_slots=1,
        grid_pins=1,
        pending_loads=1,
        work_bytes=16 * 1024 * 1024,
        host_items=6,
        host_bytes=12 * 1024 * 1024,
        staging_bytes=2 * 1024 * 1024,
        output_items=3,
        output_bytes=4 * 1024 * 1024,
        ready_wait_attempts=260,
        max_ready_wait_ms_so_far=0.875,
    )
    exit_sample = make_sample(
        phase='exit',
        device_ordinal=dev,
        terminal=fresh,
        unfinished=0,
        owner_elapsed_ms=245.125,
        grid_charge_bytes=8 * 1024 * 1024,
        ready_wait_attempts=fresh,
        max_ready_wait_ms_so_far=1.235,
    )
    manifest = dict(
        configuration=cfg,
        accounting=dict(
            tasks_total=count,
            completed=count,
            failed=0,
            cancelled=0,
            pipeline_drained=True,
            credits_released=True,
        ),
        total_ms=250.0,
        verified_tasks_reused=reused,
        scheduler_wave_interval_tasks=interval,
        scheduler_wave_samples=1,
        scheduler_wave_history=[live, exit_sample],
        scheduler_drain_samples=1,
        scheduler_drain_max={k: 0 for k in DRAIN_KEYS},
        ready_wait_attempts=fresh,
        max_ready_wait_ms=1.23456789,
        managed_host_charge_peak_bytes=16 * 1024 * 1024,
    )
    if is_cuda:
        manifest['resident_workspace_profile'] = dict(
            fresh_attempts=4,
            fresh_failures=0,
            rebind_attempts=2,
            rebind_failures=0,
            idle_discards=1,
            peak_idle_estimated_bytes=8 * 1024 * 1024,
        )
    return manifest


class WaveHistoryValidatorTests(unittest.TestCase):
    def test_accepts_valid_single_owner_cpu_and_cuda_manifests(self):
        cpu = make_manifest('cpu', count=600, reused=88)
        summary = validate_wave_history(cpu, 600, min_live_samples=1)
        self.assertEqual(summary['live_samples'], 1)
        self.assertEqual(summary['retained_samples'], 2)
        self.assertFalse(summary['truncated'])
        self.assertEqual(summary['fresh_tasks'], 512)
        self.assertIsNone(summary['device_ordinal'])
        self.assertEqual(summary['peak_host_items'], 6)
        self.assertEqual(summary['peak_running_batches'], 1)

        cuda = make_manifest('cuda', count=600, reused=88)
        cuda_summary = validate_wave_history(cuda, 600, min_live_samples=1)
        self.assertEqual(cuda_summary['device_ordinal'], 0)
        self.assertEqual(cuda_summary['peak_idle_workspace_charge_bytes'], 4 * 1024 * 1024)
        self.assertEqual(cuda_summary['peak_grid_charge_bytes'], 8 * 1024 * 1024)

    def test_retired_workspace_profile_is_atomic_and_bounded_by_owner_slots(self):
        m = make_manifest('cuda')
        m['configuration']['ordered_pair_gradients'] = True
        profile = m['resident_workspace_profile']
        profile.update(fresh_attempts=48, fresh_failures=1)
        fields = dict(peak_retired_count=16, peak_retired_estimated_bytes=80_000_000, retired_flushes=32)
        profile.update(fields)
        validate_wave_history(m, 600)
        for key in fields:
            del profile[key]
            with self.assertRaisesRegex(ValueError, 'retired'):
                validate_wave_history(m, 600)
            profile.update(fields)
        for patch in (dict(peak_retired_count=17), dict(peak_retired_count=True),
                      dict(peak_retired_estimated_bytes=0), dict(retired_flushes=0),
                      dict(peak_retired_estimated_bytes=2**30), dict(retired_flushes=-1)):
            profile.update(fields | patch)
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, 'retired'):
                validate_wave_history(m, 600)
        profile.update(fields)
        profile['fresh_failures'] = 2
        with self.assertRaisesRegex(ValueError, 'retired'):
            validate_wave_history(m, 600)
        profile['fresh_failures'] = 1
        m['configuration']['ordered_pair_gradients'] = False
        with self.assertRaisesRegex(ValueError, 'retired'):
            validate_wave_history(m, 600)
        m['configuration']['opt01_history'] = 5
        validate_wave_history(m, 600)
        m['configuration']['resident_stream_limit'] = 8
        with self.assertRaisesRegex(ValueError, 'retired'):
            validate_wave_history(m, 600)
        profile.update(dict.fromkeys(fields, 0))
        validate_wave_history(m, 600)
        m['configuration']['verify_overlap'] = 32
        with self.assertRaisesRegex(ValueError, 'verify_overlap'):
            validate_wave_history(m, 600)

    def test_accepts_exit_only_when_fresh_within_interval_and_without_resume_key(self):
        m = make_manifest('cpu', count=256, reused=0)
        del m['verified_tasks_reused']
        exit_sample = make_sample(
            phase='exit',
            device_ordinal=None,
            terminal=256,
            unfinished=0,
            owner_elapsed_ms=50.0,
            ready_wait_attempts=256,
            max_ready_wait_ms_so_far=0.500,
        )
        m['scheduler_wave_samples'] = 0
        m['scheduler_wave_history'] = [exit_sample]
        m['ready_wait_attempts'] = 256
        m['max_ready_wait_ms'] = 0.5
        summary = validate_wave_history(m, 256)
        self.assertEqual(summary['live_samples'], 0)
        self.assertEqual(summary['retained_samples'], 1)
        self.assertEqual(summary['retained_live_samples'], 0)
        with self.assertRaisesRegex(ValueError, 'too few live wave samples'):
            validate_wave_history(m, 256, min_live_samples=1)

    def test_accepts_zero_dispatch_all_failed_preparation_run(self):
        m = make_manifest('cpu', count=300, reused=0)
        m['accounting'].update(completed=0, failed=300)
        m['scheduler_wave_history'][0].update(
            ready=0,
            running_batches=0,
            occupied_slots=0,
            grid_pins=0,
            pending_loads=0,
            work_bytes=0,
            host_items=0,
            host_bytes=0,
            staging_bytes=0,
            output_items=0,
            output_bytes=0,
            ready_wait_attempts=0,
            max_ready_wait_ms_so_far=None,
        )
        m['scheduler_wave_history'][1].update(
            terminal=300,
            ready_wait_attempts=0,
            max_ready_wait_ms_so_far=None,
        )
        m['ready_wait_attempts'] = 0
        m['max_ready_wait_ms'] = None
        m['ready_wait_reason'] = 'no-dispatched-attempts'
        summary = validate_wave_history(m, 300)
        self.assertEqual(summary['ready_wait_attempts'], 0)
        self.assertIsNone(summary['max_ready_wait_ms_so_far'])

    def test_accepts_and_checks_truncated_sliding_window(self):
        interval = 256
        live_total = WAVE_HISTORY_LIMIT + 5  # 517 live -> 6 dropped, 511 retained + 1 exit = 512
        fresh = (live_total + 1) * interval
        m = make_manifest('cpu', count=fresh, reused=0, interval=interval)
        dropped = live_total - (WAVE_HISTORY_LIMIT - 1)
        history = []
        for idx in range(WAVE_HISTORY_LIMIT - 1):
            bucket = dropped + 1 + idx
            terminal = bucket * interval
            history.append(make_sample(
                phase='live',
                terminal=terminal,
                unfinished=fresh - terminal,
                owner_elapsed_ms=float(idx + 1),
                ready_wait_attempts=terminal,
                max_ready_wait_ms_so_far=0.25,
            ))
        history.append(make_sample(
            phase='exit',
            terminal=fresh,
            unfinished=0,
            owner_elapsed_ms=float(WAVE_HISTORY_LIMIT + 1),
            ready_wait_attempts=fresh,
            max_ready_wait_ms_so_far=0.25,
        ))
        m['total_ms'] = float(WAVE_HISTORY_LIMIT + 2)
        m['scheduler_wave_samples'] = live_total
        m['scheduler_wave_history'] = history
        m['ready_wait_attempts'] = fresh
        m['max_ready_wait_ms'] = 0.25
        summary = validate_wave_history(m, fresh)
        self.assertTrue(summary['truncated'])
        self.assertEqual(summary['retained_samples'], WAVE_HISTORY_LIMIT)
        self.assertEqual(summary['retained_live_samples'], WAVE_HISTORY_LIMIT - 1)

        # Violate dropped-threshold lower bound on the first retained live sample.
        bad = copy.deepcopy(m)
        bad['scheduler_wave_history'][0]['terminal'] = dropped * interval
        bad['scheduler_wave_history'][0]['unfinished'] = fresh - dropped * interval
        with self.assertRaisesRegex(ValueError, 'dropped threshold'):
            validate_wave_history(bad, fresh)

    def test_rejects_multi_device_and_device_ordinal_mismatches(self):
        cuda = make_manifest('cuda')
        for patch in (
            dict(routing='static-estimated-work-shards', devices=2, device_ordinals=[0, 1]),
            dict(routing='dynamic-work-queue', devices=2, device_ordinals=[0, 1]),
            dict(devices=0, device_ordinals=[]),
            dict(device_ordinals=[True]),
        ):
            bad = copy.deepcopy(cuda)
            bad['configuration'].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_wave_history(bad, 600)

        for idx in (0, 1):
            for bad_dev in (None, 1, True):
                bad = copy.deepcopy(cuda)
                bad['scheduler_wave_history'][idx]['device_ordinal'] = bad_dev
                with self.subTest(idx=idx, bad_dev=bad_dev), self.assertRaisesRegex(ValueError, 'device_ordinal'):
                    validate_wave_history(bad, 600)

        bad_drain = copy.deepcopy(cuda)
        bad_drain['scheduler_drain_samples'] = 2
        with self.assertRaisesRegex(ValueError, 'drain'):
            validate_wave_history(bad_drain, 600)

    def test_rejects_phase_envelope_and_threshold_violations(self):
        base = make_manifest('cpu')

        # Missing or wrong length history.
        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'] = []
        with self.assertRaises(ValueError):
            validate_wave_history(bad, 600)

        bad = copy.deepcopy(base)
        bad['scheduler_wave_samples'] = 2
        with self.assertRaisesRegex(ValueError, 'threshold crossings'):
            validate_wave_history(bad, 600)

        # Swapped or duplicate phases.
        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'][0]['phase'] = 'exit'
        with self.assertRaisesRegex(ValueError, 'phase order'):
            validate_wave_history(bad, 600)

        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'][1]['phase'] = 'live'
        with self.assertRaisesRegex(ValueError, 'phase order'):
            validate_wave_history(bad, 600)

        # Two live samples in the same threshold bucket.
        bad = make_manifest('cpu', count=800, reused=0)
        live1 = copy.deepcopy(bad['scheduler_wave_history'][0])
        live1.update(terminal=256, unfinished=544, owner_elapsed_ms=10.0)
        live2 = copy.deepcopy(live1)
        live2.update(terminal=300, unfinished=500, owner_elapsed_ms=20.0)
        bad['scheduler_wave_samples'] = 2
        bad['scheduler_wave_history'] = [live1, live2, bad['scheduler_wave_history'][1]]
        with self.assertRaisesRegex(ValueError, 'new threshold'):
            validate_wave_history(bad, 800)

        # Terminal + unfinished conservation broken.
        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'][0]['unfinished'] += 1
        with self.assertRaisesRegex(ValueError, 'conservation'):
            validate_wave_history(bad, 600)

        # Extra or missing key, or bool masquerading as int.
        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'][0]['unexpected'] = 0
        with self.assertRaisesRegex(ValueError, 'schema'):
            validate_wave_history(bad, 600)

        for key in sorted(WAVE_INT_KEYS):
            bad = copy.deepcopy(base)
            bad['scheduler_wave_history'][0][key] = True
            with self.subTest(bool_key=key), self.assertRaises(ValueError):
                validate_wave_history(bad, 600)

    def test_rejects_bounds_and_credit_violations_on_live_samples(self):
        cuda = make_manifest('cuda')
        cfg = cuda['configuration']
        cases = [
            ('host_items > max_inflight', dict(host_items=cfg['max_inflight'] + 1)),
            ('ready + output_items > host_items', dict(ready=4, output_items=3, host_items=6)),
            ('host_bytes > managed peak', dict(host_bytes=cuda['managed_host_charge_peak_bytes'] + 1)),
            ('staging > host_budget // 4', dict(staging_bytes=cfg['host_budget_bytes'] // 4 + 1,
                                                host_bytes=cfg['host_budget_bytes'] // 4 + 1)),
            ('staging > host_bytes', dict(staging_bytes=12 * 1024 * 1024 + 1)),
            ('verify_overlap budget exceeded', dict(host_bytes=16 * 1024 * 1024,
                                                    output_bytes=cfg['host_budget_bytes'] - 16 * 1024 * 1024 + 1)),
            ('leaked host_bytes with zero host_items', dict(host_items=0, ready=0, output_items=0,
                                                            output_bytes=0, running_batches=0,
                                                            occupied_slots=0, grid_pins=0,
                                                            work_bytes=0, staging_bytes=0, host_bytes=64)),
            ('leaked output_bytes with zero output_items', dict(output_items=0, running_batches=0,
                                                                occupied_slots=0, grid_pins=0,
                                                                work_bytes=0, staging_bytes=0, output_bytes=64)),
            ('occupied_slots != running_batches', dict(occupied_slots=2)),
            ('grid_pins != running_batches', dict(grid_pins=0)),
            ('running_batches > output_items', dict(running_batches=4, occupied_slots=4, grid_pins=4, output_items=3)),
            ('pending_loads > grid_cache_entries', dict(pending_loads=cfg['grid_cache_entries'] + 1)),
            ('grid + work > device_budget', dict(work_bytes=cfg['device_budget_bytes'] - 8 * 1024 * 1024 + 1)),
            ('idle > profile peak', dict(idle_workspace_charge_bytes=8 * 1024 * 1024 + 1)),
            ('work_bytes nonzero with zero batches', dict(running_batches=0, occupied_slots=0,
                                                          grid_pins=0, staging_bytes=0, work_bytes=64)),
            ('staging_bytes nonzero with zero batches', dict(running_batches=0, occupied_slots=0,
                                                             grid_pins=0, work_bytes=0, staging_bytes=64)),
        ]
        for label, patch in cases:
            bad = copy.deepcopy(cuda)
            bad['scheduler_wave_history'][0].update(patch)
            with self.subTest(case=label), self.assertRaises(ValueError):
                validate_wave_history(bad, 600)

        # CPU must never report nonzero idle_workspace_charge_bytes.
        cpu = make_manifest('cpu')
        cpu['scheduler_wave_history'][0]['idle_workspace_charge_bytes'] = 1024
        with self.assertRaisesRegex(ValueError, 'idle_workspace_charge_bytes'):
            validate_wave_history(cpu, 600)

        # Device slot ceiling on CUDA without dynamic_slots (stream_limit=2 -> device_slots=2).
        narrow = make_manifest('cuda')
        narrow['configuration'].update(dynamic_slots=False, resident_stream_limit=2)
        narrow['scheduler_wave_history'][0].update(running_batches=3, occupied_slots=3, grid_pins=3,
                                                   output_items=3, host_items=6)
        with self.assertRaisesRegex(ValueError, 'batch/slot/pin'):
            validate_wave_history(narrow, 600)

    def test_rejects_timing_ready_wait_and_drain_violations(self):
        base = make_manifest('cpu')

        # Non-monotonic owner_elapsed_ms.
        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'][1]['owner_elapsed_ms'] = 100.0
        with self.assertRaisesRegex(ValueError, 'owner_elapsed_ms'):
            validate_wave_history(bad, 600)

        # Exit elapsed exceeds total_ms.
        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'][1]['owner_elapsed_ms'] = bad['total_ms'] + 0.01
        with self.assertRaisesRegex(ValueError, 'total_ms'):
            validate_wave_history(bad, 600)

        # max_ready_wait_ms_so_far exceeds owner_elapsed_ms.
        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'][0]['max_ready_wait_ms_so_far'] = 121.0
        bad['scheduler_wave_history'][1]['max_ready_wait_ms_so_far'] = 121.0
        bad['max_ready_wait_ms'] = 121.0
        with self.assertRaisesRegex(ValueError, 'max_ready_wait_ms_so_far'):
            validate_wave_history(bad, 600)

        # Non-monotonic ready_wait_attempts or wait_ms.
        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'][0]['ready_wait_attempts'] = 600
        with self.assertRaisesRegex(ValueError, 'ready_wait_attempts'):
            validate_wave_history(bad, 600)

        bad = copy.deepcopy(base)
        bad['scheduler_wave_history'][0]['max_ready_wait_ms_so_far'] = 2.0
        with self.assertRaisesRegex(ValueError, 'max_ready_wait_ms_so_far'):
            validate_wave_history(bad, 600)

        # NaN / bool in timing fields.
        for val in (float('nan'), float('inf'), -1.0, True):
            bad = copy.deepcopy(base)
            bad['scheduler_wave_history'][0]['owner_elapsed_ms'] = val
            with self.subTest(elapsed=val), self.assertRaises(ValueError):
                validate_wave_history(bad, 600)

        # Exit wait disagrees with top-level manifest wait beyond formatting rounding.
        bad = copy.deepcopy(base)
        bad['max_ready_wait_ms'] = 1.240
        with self.assertRaisesRegex(ValueError, 'disagrees with manifest'):
            validate_wave_history(bad, 600)

        # Every zero-at-exit drain/credit field must fail if nonzero at exit.
        for key in sorted(WAVE_EXIT_ZERO_KEYS):
            bad = copy.deepcopy(base)
            bad['scheduler_wave_history'][1][key] = 1
            with self.subTest(exit_leak=key), self.assertRaises(ValueError):
                validate_wave_history(bad, 600)

        # Accounting drain flags must be true.
        for flag in ('pipeline_drained', 'credits_released'):
            bad = copy.deepcopy(base)
            bad['accounting'][flag] = False
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, 'accounting'):
                validate_wave_history(bad, 600)

    def test_independent_of_validate_drain_for_historical_replay(self):
        # Historical manifests without scheduler_wave_history still pass validate_drain.
        historical = dict(
            scheduler_drain_samples=1,
            scheduler_drain_max={k: 0 for k in DRAIN_KEYS},
            verified_tasks_reused=2,
            ready_wait_attempts=3,
            max_ready_wait_ms=1.2,
        )
        self.assertEqual(validate_drain(historical, 5)['attempts'], 3)
        with self.assertRaises(ValueError):
            validate_wave_history(historical, 5)


if __name__ == '__main__':
    unittest.main()
