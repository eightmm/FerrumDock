import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import strict_checkpoints as sc


def _make_chain(steps, *, torsions=(0.25, -0.5), save_steps=(0,), step_calls=None,
                suffix_energies=None, suffix_torsions=None, quat=(1.0, 0.0, 0.0, 0.0),
                final_save_delta=0):
    marks = sc.checkpoint_steps(steps)
    step_calls = step_calls or {}
    suffix_energies = suffix_energies or {}
    suffix_torsions = suffix_torsions or {}
    pose = lambda c, e, t=torsions: [float(c), float(e), 0.0, 0.0, 0.0, *quat, *t]

    events, calls = [('init', pose(0, 0.0))], 0
    for step in range(16):
        events.append(('trial', pose(calls, 0.0)))
        calls += step_calls.get(('hunt', step), 2)
        events.append(('hunt', pose(calls, 0.0)))
        if step in save_steps:
            calls += step_calls.get(('save', step), 2)
            events.append(('save', pose(calls, 0.0)))

    prev = 15
    for idx, step in enumerate(marks):
        gap = step - prev
        calls += step_calls.get(('suffix', step), 2 if idx == 0 else 2 * gap)
        events.append(('hunt', pose(calls, suffix_energies.get(step, -1.0 - 0.01 * idx),
                                    suffix_torsions.get(step, torsions))))
        prev = step
    return events, calls + final_save_delta


def _format_trace(chains, footers=None, steps=None):
    lines = []
    for i, events in enumerate(chains):
        for stage, vals in events:
            rest = ' '.join(repr(v) for v in vals[1:])
            tail = '' if footers is not None else f' # chain={i}'
            lines.append(f'{stage} {int(vals[0])} {rest}{tail}\n')
        if footers is not None:
            lines.append(f'calls {footers[i]} {steps}\n')
    if footers is None:
        lines.append('timing setup_s=0.1 dock_and_output_s=1.2\n')
    return ''.join(lines)


class StrictCheckpointTests(unittest.TestCase):
    def _one(self, ref, nat, *, steps, max_calls=20, rf, nf, branches=None):
        return sc.compare_checkpoints(
            [ref], [nat], steps=steps, max_calls=max_calls,
            reference_footers=[rf], native_footers=[nf], branches=branches,
        )['chain_reports'][0]

    def test_checkpoint_steps_dyadic_and_terminal_no_duplicates(self):
        cases = {
            16: (), 17: (16,), 18: (16, 17), 32: (16, 31), 33: (16, 32),
            64: (16, 32, 63), 65: (16, 32, 64), 100: (16, 32, 64, 99),
            105 * 122: (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 12809),
        }
        for steps, expected in cases.items():
            self.assertEqual(sc.checkpoint_steps(steps), expected)

    def test_reject_bool_invalid_counts_and_missing_or_none_footers(self):
        for bad in (True, False, 16.0, '32', None, 0, -5, 15):
            with self.subTest(steps=bad), self.assertRaises(ValueError):
                sc.checkpoint_steps(bad)
        c, f = _make_chain(32)
        for bad_max in (True, False, 1, 0, 20.0):
            with self.assertRaises(ValueError):
                self._one(c, c, steps=32, max_calls=bad_max, rf=f, nf=f)
        for bad_br in (True, False, -1, 2.0):
            with self.assertRaises(ValueError):
                self._one(c, c, steps=32, rf=f, nf=f, branches=bad_br)
        for bad_f in (None, True, False, float(f), f - 1, f + 1, f + 21):
            with self.subTest(footer=bad_f), self.assertRaises(ValueError):
                self._one(c, c, steps=32, rf=f, nf=bad_f)
        with self.assertRaises(ValueError):
            sc.compare_checkpoints([c], [c], steps=32, max_calls=20,
                                   reference_footers=[f], native_footers=None)
        with self.assertRaises(ValueError):
            sc.compare_checkpoints([c], [c], steps=32, max_calls=20,
                                   reference_footers=None, native_footers=[f])
        with self.assertRaises(TypeError):
            sc.compare_checkpoints([c], [c], steps=32, max_calls=20, reference_footers=[f])

    def test_exact_match_periodic_torsions_antipodal_quat_and_legacy_reuse(self):
        steps = 100
        ref0, f0 = _make_chain(steps, save_steps=(0, 3, 15), final_save_delta=0)
        ref1, f1 = _make_chain(steps, save_steps=(0, 5), final_save_delta=4)
        nat0, nf0 = _make_chain(steps, save_steps=(0, 3, 15),
                                torsions=(0.25 + math.tau, -0.5 - 2 * math.tau + 5e-13),
                                quat=(-1.0, 0.0, 0.0, 0.0))
        nat1, nf1 = _make_chain(steps, save_steps=(0, 5),
                                suffix_torsions={64: (0.25 - math.tau, -0.5 + math.tau)},
                                final_save_delta=4)
        with patch.object(sc, 'require_prefix', wraps=sc.require_prefix) as rp_spy, \
                patch.object(sc, 'prefix_calls', wraps=sc.prefix_calls) as pc_spy:
            rep = sc.compare_checkpoints([ref0, ref1], [nat0, nat1], steps=steps, max_calls=20,
                                         branches=2, reference_footers=[f0, f1],
                                         native_footers=[nf0, nf1])
            self.assertEqual((rp_spy.call_count, pc_spy.call_count), (2, 4))
        self.assertTrue(rep['equivalent'])
        self.assertIsNone(rep['first_mismatch'])
        self.assertEqual((rep['reported_marks'], rep['matched_marks']), (8, 8))
        self.assertGreater(rep['max_matched_pose_delta'], 0.0)
        self.assertLessEqual(rep['max_matched_pose_delta'], 1e-12)

    def test_prefix_only_16_and_terminal_17_and_missing_or_extra_marks(self):
        for steps, expected in ((16, 0), (17, 1)):
            c, f = _make_chain(steps)
            rep = self._one(c, c, steps=steps, rf=f, nf=f)
            self.assertTrue(rep['equivalent'])
            self.assertEqual((rep['reported_marks'], rep['matched_marks']), (expected, expected))

        c100, f100 = _make_chain(100)
        extra = c100 + [('hunt', [c100[-1][1][0] + 2.0, *c100[-1][1][1:]])]
        bad_stage = c100[:-1] + [('save', c100[-1][1])]
        for bad in (c100[:-1], extra, bad_stage):
            with self.assertRaises(ValueError):
                self._one(bad, c100, steps=100, rf=f100, nf=f100)
        c17, f17 = _make_chain(17)
        with self.assertRaises(ValueError):
            self._one(c17[:-1], c17, steps=17, rf=f17, nf=f17)
        c16, f16 = _make_chain(16)
        with self.assertRaises(ValueError):
            self._one(c16 + [('hunt', [c16[-1][1][0] + 2.0, *c16[-1][1][1:]])],
                      c16, steps=16, rf=f16, nf=f16)

    def test_reject_nonfinite_bool_and_later_chain_error_after_divergence(self):
        steps = 33
        ref, rf = _make_chain(steps)
        nat, nf = _make_chain(steps, suffix_energies={16: -9.0})
        for pos, bad in ((1, float('nan')), (2, float('inf')), (9, float('-inf')),
                         (0, True), (1, False), (5, True)):
            corrupt = copy.deepcopy(nat)
            corrupt[-1][1][pos] = bad
            with self.subTest(pos=pos, bad=bad), self.assertRaises(ValueError):
                self._one(ref, corrupt, steps=steps, rf=rf, nf=nf)
        with self.assertRaises(ValueError):
            sc.compare_checkpoints([ref, ref], [nat, ref[:-1]], steps=steps, max_calls=20,
                                   reference_footers=[rf, rf], native_footers=[nf, rf])

    def test_suffix_gap_call_bounds(self):
        for d16, d32, df in ((2, 32, 0), (10, 320, 10), (5, 100, 2)):
            c, f = _make_chain(33, step_calls={('suffix', 16): d16, ('suffix', 32): d32},
                               final_save_delta=df)
            self.assertTrue(self._one(c, c, steps=33, max_calls=10, rf=f, nf=f)['equivalent'])
        for d16, d32, df in ((1, 32, 0), (11, 32, 0), (2, 31, 0), (2, 321, 0),
                             (2, 32, -1), (2, 32, 1), (2, 32, 11)):
            c, f = _make_chain(33, step_calls={('suffix', 16): d16, ('suffix', 32): d32},
                               final_save_delta=df)
            with self.subTest(invalid=(d16, d32, df)), self.assertRaises(ValueError):
                self._one(c, c, steps=33, max_calls=10, rf=f, nf=f)

    def test_divergences_report_step_and_count_matches_after_first_mismatch(self):
        steps = 100  # marks: (16, 32, 64, 99)
        ref, rf = _make_chain(steps, save_steps=(0, 3))

        # Energy differs at step 32, while steps 16, 64 (with 6e-13 torsion jitter), and 99 match.
        nat_e, nf_e = _make_chain(steps, save_steps=(0, 3), suffix_energies={32: -1.0100001},
                                  suffix_torsions={64: (0.25 + math.tau + 6e-13, -0.5)})
        rep_e = self._one(ref, nat_e, steps=steps, rf=rf, nf=nf_e)
        self.assertFalse(rep_e['equivalent'])
        self.assertEqual((rep_e['reported_marks'], rep_e['matched_marks']), (4, 3))
        self.assertAlmostEqual(rep_e['max_matched_pose_delta'], 6e-13, delta=1e-15)
        self.assertEqual((rep_e['first_mismatch']['section'], rep_e['first_mismatch']['step'],
                          rep_e['first_mismatch']['reasons']), ('suffix', 32, ('energy',)))

        # Calls differ at step 64 (shifting cumulative calls at 99 too -> 2 matched marks: 16, 32).
        nat_c, nf_c = _make_chain(steps, save_steps=(0, 3), step_calls={('suffix', 64): 66})
        rep_c = self._one(ref, nat_c, steps=steps, rf=rf, nf=nf_c)
        self.assertEqual((rep_c['matched_marks'], rep_c['first_mismatch']['step'],
                          rep_c['first_mismatch']['reasons']), (2, 64, ('calls',)))

        # Periodic torsion beyond 1e-12 at terminal step 99 -> 3 matched marks.
        nat_t, nf_t = _make_chain(steps, save_steps=(0, 3),
                                  suffix_torsions={99: (0.25 + math.tau + 2e-12, -0.5)})
        rep_t = self._one(ref, nat_t, steps=steps, rf=rf, nf=nf_t)
        self.assertEqual((rep_t['matched_marks'], rep_t['first_mismatch']['step'],
                          rep_t['first_mismatch']['reasons']), (3, 99, ('pose',)))

        # Prefix energy divergence at step 0 hunt still counts all 4 matching suffix marks.
        nat_pe = copy.deepcopy(ref)
        nat_pe[2][1][1] = 0.25
        rep_pe = self._one(ref, nat_pe, steps=steps, rf=rf, nf=rf)
        self.assertEqual((rep_pe['first_mismatch']['section'], rep_pe['first_mismatch']['step'],
                          rep_pe['first_mismatch']['reasons'], rep_pe['matched_marks']),
                         ('prefix', 0, ('energy',), 4))

        # Prefix stage divergence at step 3 (both directions) and terminal prefix save at step 15.
        nat_s, nf_s = _make_chain(steps, save_steps=(0,))
        rep_s = self._one(ref, nat_s, steps=steps, rf=rf, nf=nf_s)
        self.assertEqual((rep_s['first_mismatch']['section'], rep_s['first_mismatch']['step'],
                          rep_s['first_mismatch']['reference_stage'],
                          rep_s['first_mismatch']['native_stage']), ('prefix', 3, 'save', 'trial'))
        rep_rev = self._one(nat_s, ref, steps=steps, rf=nf_s, nf=rf)
        self.assertEqual((rep_rev['first_mismatch']['step'],
                          rep_rev['first_mismatch']['reference_stage'],
                          rep_rev['first_mismatch']['native_stage']), (3, 'trial', 'save'))
        ref15, rf15 = _make_chain(steps, save_steps=(0, 15))
        rep15 = self._one(ref15, nat_s, steps=steps, rf=rf15, nf=nf_s)
        self.assertEqual((rep15['first_mismatch']['step'], rep15['first_mismatch']['reference_stage'],
                          rep15['first_mismatch']['native_stage']), (15, 'save', None))

    def test_per_chain_footer_compensation_fails_equivalence(self):
        steps = 64
        ref0, rf0 = _make_chain(steps, final_save_delta=2)
        ref1, rf1 = _make_chain(steps, final_save_delta=0)
        nat0, nf0 = _make_chain(steps, final_save_delta=0)
        nat1, nf1 = _make_chain(steps, final_save_delta=2)
        self.assertEqual(rf0 + rf1, nf0 + nf1)
        rep = sc.compare_checkpoints([ref0, ref1], [nat0, nat1], steps=steps, max_calls=20,
                                     reference_footers=[rf0, rf1], native_footers=[nf0, nf1])
        self.assertFalse(rep['equivalent'])
        self.assertEqual((rep['matched_chains'], rep['divergent_chains']), (0, 2))
        self.assertEqual((rep['reported_marks'], rep['matched_marks']), (6, 6))
        self.assertEqual((rep['first_mismatch']['chain'], rep['first_mismatch']['section'],
                          rep['first_mismatch']['step']), (0, 'footer', 63))

    def test_no_input_mutation_and_trace_files_require_native_footers(self):
        steps = 64
        c0, f0 = _make_chain(steps, save_steps=(0, 2), final_save_delta=0)
        c1, f1 = _make_chain(steps, save_steps=(0,), final_save_delta=3)
        div, fdiv = _make_chain(steps, save_steps=(0, 2), suffix_energies={32: -5.0})
        for nat, nf, raises in ((c0, f0, False), (div, fdiv, False), (c0[:-1], f0, True)):
            args = ([copy.deepcopy(c0)], [copy.deepcopy(nat)], [f0], [nf])
            snap = copy.deepcopy(args)
            if raises:
                with self.assertRaises(ValueError):
                    sc.compare_checkpoints(args[0], args[1], steps=steps, max_calls=20,
                                           reference_footers=args[2], native_footers=args[3])
            else:
                sc.compare_checkpoints(args[0], args[1], steps=steps, max_calls=20,
                                       reference_footers=args[2], native_footers=args[3])
            self.assertEqual(args, snap)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpp, rust = root / 'cpp.stderr', root / 'rust.stderr'
            cpp.write_text(_format_trace([c0, c1], [f0, f1], steps))
            rust.write_text(_format_trace([c0, c1]))
            rep = sc.compare_trace_files(cpp, rust, steps=steps, max_calls=20, branches=2,
                                         native_footers=[f0, f1])
            self.assertTrue(rep['equivalent'])
            self.assertEqual(rep['reported_marks'], 6)
            with self.assertRaises(ValueError):
                sc.compare_trace_files(cpp, rust, steps=steps, max_calls=20, branches=2,
                                       native_footers=None)
            bad_cpp = root / 'bad.stderr'
            bad_cpp.write_text(_format_trace([c0], [f0], steps - 1)
                               + _format_trace([c1], [f1], steps + 1))
            with self.assertRaises(ValueError):
                sc.compare_trace_files(bad_cpp, rust, steps=steps, max_calls=20, branches=2,
                                       native_footers=[f0, f1])


if __name__ == '__main__':
    unittest.main()
