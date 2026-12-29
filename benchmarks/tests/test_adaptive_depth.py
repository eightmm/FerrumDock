import functools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import adaptive_depth as ad
from fdprep_state_library import symmetry_rmsd


class AdaptiveDepthTests(unittest.TestCase):
    def test_stops_without_reading_suffix_and_uses_prior_bank(self):
        # Both shapes must match the previous bank, including its non-minimum.
        prefix = [(0, 0), (2, 4)] * 64
        stream = iter(prefix + [(-20, 9)])
        depth, streak, samples = ad.stop(stream, distance)
        self.assertEqual((depth, streak, samples), (128, 2, prefix))
        self.assertEqual(next(stream), (-20, 9))

    def test_energy_drift_and_novelty_each_reset_streak(self):
        for changes in ({32: (-0.006, 0), 64: (-0.012, 0)}, {64: (0, 1.01)}):
            with self.subTest(changes=changes):
                rows = [(0, 0)] * 512
                for index, sample in changes.items():
                    rows[index] = sample
                self.assertEqual(ad.stop(iter(rows), distance)[:2], (512, 2))

    def test_current_window_and_inclusive_shape_boundary(self):
        rows = [(0, 0)] * 512
        rows[32] = (10.01, 9)
        rows[64] = (10, 1)
        self.assertEqual(ad.stop(iter(rows), distance)[0], 128)
        rows[64] = (10, 9)
        self.assertEqual(ad.stop(iter(rows), distance)[0], 512)
        # The new floor excludes the old shape at energy 10.
        rows[0] = (10, 9)
        rows[32] = (-0.005, 0)
        rows[64] = (0, 9)
        self.assertEqual(ad.stop(iter(rows), distance)[0], 512)

    def test_missing_successes_do_not_count_as_stability(self):
        rows = [(0, 0)] * 512
        rows[32:64] = [None] * 32
        self.assertEqual(ad.stop(iter(rows), distance)[0], 256)
        rows[:128] = [None] * 128
        self.assertEqual(ad.stop(iter(rows), distance)[:2], (512, 1))

    def test_symmetry_can_remove_novelty(self):
        xyz = [[0, 0, 0], [4, 0, 0], [0, 1, 0]]
        swapped = [xyz[1], xyz[0], xyz[2]]
        rows = [(0, xyz)] * 512
        rows[64] = (0, swapped)
        self.assertEqual(ad.stop(iter(rows), symmetry_rmsd)[0], 512)
        rmsd = functools.partial(symmetry_rmsd, automorphisms=[(0, 1, 2), (1, 0, 2)])
        self.assertEqual(ad.stop(iter(rows), rmsd)[0], 128)

    def test_held_counts_use_full_floor_and_exclude_empty_suffix(self):
        # Exercise the hybrid selector with a scalar shape in place of RDKit descriptors.
        rows = [(0, 0)] * 128 + [(-2, 4), (0, 0), (0, 0), (9, 0), None] + [(20, 0)] * 379
        with (patch.object(ad.hy, 'descriptor', return_value=lambda x: x),
              patch.object(ad.hy, 'distance', side_effect=lambda a, b, rmsd: rmsd)):
            early = ad.replay('early', None, iter(rows), distance)
            capped = ad.replay('capped', None, iter([(0, 0)] * 64 + [(0, 4)] * 448), distance)
        self.assertEqual(early['energy_gap_kcal_mol'], 2)
        self.assertEqual(early['suffix_failed'], 1)
        self.assertEqual(early['suffix_eligible'], 3)
        self.assertEqual(early['suffix_covered'], 2)
        self.assertEqual(early['suffix_covered_512'], 3)
        self.assertIsNone(capped['suffix_coverage'])
        self.assertIsNone(ad.summarize([capped])['pooled_suffix_coverage'])
        summary = ad.summarize([early, capped])
        self.assertEqual(summary['saved'], 384)
        self.assertEqual(summary['gap_n'], 2)
        self.assertEqual(summary['suffix_targets'], 1)
        self.assertEqual(summary['mean_target_suffix_coverage'], 2 / 3)

    def test_attempt_validation(self):
        report = dict(method='mmff94s', status=0, converged=True, error=None,
                      energy_before=2, energy_after=1)
        row = dict(seed=3330, small_ring=False, random_coords=False, relaxation=report,
                   coords=[[1, 2, 3]], sdf_sha256='a' * 64)
        self.assertEqual(next(ad.attempts([row] * 512, 1)), (1, row['coords']))
        failed = dict(seed=3330, small_ring=False, random_coords=False,
                      relaxation=ad.relax.attempt(), error='embedding failed')
        self.assertIsNone(next(ad.attempts([failed] * 512, 1)))
        for change in (dict(seed=3331), dict(random_coords=True), dict(small_ring=True),
                       dict(sdf_sha256='invalid'), dict(coords=[[1, 2, float('nan')]]),
                       dict(coords=[]), dict(error='failed'),
                       dict(relaxation=dict(report, energy_after=3)),
                       dict(relaxation=dict(report, converged=False)),
                       dict(relaxation=dict(report, status=1))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                next(ad.attempts([dict(row, **change)] * 512, 1))
        with self.assertRaises(ValueError):
            next(ad.attempts([row] * 511, 1))

    def test_sealed_files_and_manifest_are_both_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            data, seal = source / 'attempts.json', source / 'seal.json'
            data.write_text('[]')
            seal.write_text(json.dumps({data.name: ad.sha256(data.read_bytes())}))
            with patch.object(ad, 'PILOT_SEAL', ad.sha256(seal.read_bytes())):
                ad.verify_seal(source)
                data.write_text('[1]')
                with self.assertRaisesRegex(ValueError, 'changed pilot file'):
                    ad.verify_seal(source)
                seal.write_text(json.dumps({data.name: ad.sha256(data.read_bytes())}))
                with self.assertRaisesRegex(ValueError, 'unexpected depth512-1 seal'):
                    ad.verify_seal(source)


def distance(a, b):
    return abs(a - b)
