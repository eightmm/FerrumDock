from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'empirical_scoring'))
from scale_wave import FLAGS, check_override_receipt, execution_flags, main

SINGLE, INLINE, MULTI, MULTI_INLINE, MULTI_OVERLAP = MODES = [
    (False, False, False), (False, True, False), (True, False, False),
    (True, True, False), (True, False, True)]


def changed(mode, name, value):
    """Flags whose value differs after one override."""
    def pairs(flags):
        return {f: flags[i+1] if i+1 < len(flags) and not flags[i+1].startswith('--') else True
                for i, f in enumerate(flags) if f.startswith('--')}
    before = pairs(execution_flags(*mode))
    after = pairs(execution_flags(*mode, override={name: value}))
    return {k: after.get(k) for k in before.keys() | after.keys() if before.get(k) != after.get(k)}


class ScaleWaveOverrides(unittest.TestCase):
    def test_no_override_keeps_default_commands(self):
        offset = FLAGS.index('--verify-overlap')
        inline = FLAGS[:offset] + FLAGS[offset+2:]
        expected = [list(FLAGS), inline, inline, inline, FLAGS + ['--verify-overlap-receptors', '4']]
        for mode, flags in zip(MODES, expected, strict=True):
            self.assertEqual(execution_flags(*mode), flags)
            self.assertEqual(execution_flags(*mode, override=None), flags)

    def test_valid_override_changes_only_its_axis(self):
        for mode in MODES:
            for value in (4096, 16384):
                self.assertEqual(changed(mode, 'device_budget_mib', value),
                                 {'--device-budget-mib': str(value)})
            self.assertEqual(changed(mode, 'device_budget_mib', 8192), {})
            self.assertEqual(changed(mode, 'max_inflight', 32), {})
            self.assertEqual(changed(mode, 'streams', 16), {'--resident-streams': '16'})
        for mode in (SINGLE, MULTI_OVERLAP):
            for value in (1, 31):
                self.assertEqual(changed(mode, 'verify_overlap', value),
                                 {'--verify-overlap': str(value)})

    def test_workspace_and_dynamic_are_independent_boolean_axes(self):
        for name in ('reuse_workspaces','dynamic_slots'):
            flag = '--'+name.replace('_','-')
            self.assertEqual(changed(MULTI_OVERLAP,name,True),{flag:True})
            check_override_receipt({name:True},{name:True})
            for invalid in (1,False,None):
                with self.assertRaises(ValueError):
                    execution_flags(*MULTI_OVERLAP,override={name:invalid})
                with self.assertRaises(ValueError):
                    check_override_receipt({name:invalid},{name:True})
        with self.assertRaises(ValueError):
            execution_flags(*MULTI_OVERLAP,override={'reuse_workspaces':True,'dynamic_slots':True})

    def test_staged_workspace_is_a_single_ordered_storage_axis(self):
        name = 'staged_opt00_workspace'
        for mode in MODES:
            self.assertEqual(changed(mode, name, True), {'--staged-opt00-workspace': True})
        cfg = {name: True, 'ordered_pair_gradients': True,
               'cuda_mapping': 'ordered-pair-staged-opt00-warp4-per-chain'}
        check_override_receipt(cfg, {name: True})
        for field, value in [(name, 1), ('ordered_pair_gradients', 1),
                             ('cuda_mapping', 'ordered-pair-warp4-per-chain')]:
            with self.assertRaises(ValueError):
                check_override_receipt({**cfg, field: value}, {name: True})
        with self.assertRaises(ValueError):
            execution_flags(*MULTI_OVERLAP, override={name: True, 'reuse_workspaces': True})

    def test_cli_limits_reject_without_adjusting_other_axes(self):
        bad = [('max_inflight', v) for v in (4, 8, 16, 64)]
        bad += [('streams', v) for v in (8, 64, 128)]
        bad += [('device_budget_mib', 1024)]
        cases = [(mode, name, value) for mode in MODES for name, value in bad]
        cases += [(SINGLE, 'verify_overlap', 0), (SINGLE, 'verify_overlap', 32),
                  (INLINE, 'verify_overlap', 8), (MULTI, 'verify_overlap', 8)]
        for mode, name, value in cases:
            with self.subTest(mode=mode, name=name, value=value), self.assertRaises(ValueError):
                execution_flags(*mode, override={name: value})
        with self.assertRaises(ValueError):
            execution_flags(*SINGLE, override={'streams': 16, 'device_budget_mib': 4096})

    def test_rejection_happens_before_output_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, missing = Path(tmp)/'out', Path(tmp)/'missing'
            soak = dict(multi=True, multi_overlap=True, soak_hours=1, override={'streams': 16})
            for size, options in [(32, dict(override={'max_inflight': 16})), (100000, soak)]:
                with self.assertRaises(ValueError):
                    main(missing, missing, missing, out, size, **options)
                self.assertFalse(out.exists())

    def test_width_series_has_its_own_matched_control(self):
        control = None
        for width in (32,16,8,4):
            flags = execution_flags(*MULTI_OVERLAP,override={'max_inflight':width},width_series=True)
            self.assertNotIn('--resident-streams',flags)
            self.assertEqual(flags[flags.index('--verify-overlap')+1],'2')
            self.assertEqual(flags[flags.index('--max-inflight')+1],str(width))
            flags[flags.index('--max-inflight')+1] = '32'
            if control is None:
                control = flags
            self.assertEqual(flags,control)
        for override in (None,{'streams':16},{'verify_overlap':1}):
            with self.assertRaises(ValueError):
                execution_flags(*MULTI_OVERLAP,override=override,width_series=True)
        with self.assertRaises(ValueError):
            check_override_receipt({'verify_overlap':True},{'verify_overlap':1})

    def test_manifest_must_record_override(self):
        check_override_receipt({'device_budget_bytes': 4096 << 20}, {'device_budget_mib': 4096})
        check_override_receipt({'resident_stream_limit': 16}, {'streams': 16})
        for configuration in ({}, {'resident_stream_limit': 32}):
            with self.assertRaises(ValueError):
                check_override_receipt(configuration, {'streams': 16})


if __name__ == '__main__':
    unittest.main()
