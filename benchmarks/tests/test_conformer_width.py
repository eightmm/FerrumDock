import csv
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'empirical_scoring'))
import adaptive_panel as ap
import adaptive_suffix as asuf
import conformer_width as cw


def load(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def euclid_rmsd(a, b, automorphisms=()):
    return math.dist(a[0], b[0])


def make_attempt(i, x=None, energy=2.0, error=None):
    report = ap.ad.relax.attempt()
    row = dict(seed=3330 + i, small_ring=bool(i & 2), random_coords=bool(i & 1), relaxation=report)
    if error is not None:
        row['error'] = error
        return row
    report.update(status=0, converged=True, energy_before=energy + 1.0, energy_after=energy)
    row['coords'] = [[float(x), 0.0, 0.0]]
    row['sdf_sha256'] = f'{i:064x}'
    return row


def seal_dir(folder):
    seal = ap.encode({p.name: ap.sha(p) for p in folder.iterdir() if p.name != 'seal.json'})
    (folder / 'seal.json').write_bytes(seal)
    return ap.ad.sha256(seal)


class ConformerWidthTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mol = SimpleNamespace(GetNumHeavyAtoms=lambda: 1)
        self.enterContext(patch.object(ap.ad.hy, 'descriptor', return_value=lambda xyz: xyz))
        self.enterContext(
            patch.object(ap.ad.hy, 'distance',
                         side_effect=lambda a, b, d: 0.5 * d / (1.0 + d)))

    def test_select_trajectory_matches_hy_select_for_fixed8_16_32(self):
        prefix = [(float(i % 7) * 0.5, [[float(i) * 0.65, 0.0, 0.0]]) for i in range(40)]
        energies = [e for e, _ in prefix]
        coords = [x for _, x in prefix]
        traj = cw.select_trajectory(self.mol, prefix, euclid_rmsd)
        chosen = [step['index'] for step in traj['steps']]
        for limit in (8, 16, 32):
            expected = list(ap.ad.hy.select(self.mol, energies, coords, euclid_rmsd, limit, 0.5))
            self.assertEqual(chosen[:limit], expected)

    def test_adaptive_stops_early_on_rigid_and_converged_and_respects_energy_and_novelty(self):
        # Rigid single cluster -> width 1 (exhausted).
        rigid = [(2.0 + 0.01 * i, [[0.0, 0.0, 0.0]]) for i in range(20)]
        traj_rigid = cw.select_trajectory(self.mol, rigid, euclid_rmsd)
        self.assertEqual(cw.choose_policy(traj_rigid, 'adaptive'), (1, 'exhausted'))

        # Two well-separated clusters (x=0, x=10) plus minor 0.7 A neighbors within 1.0 A radius:
        # at k=2, prefix_cov == 1.0, core_covered == True, next_novelty = 0.5*0.7/1.7 = 0.206 <= 0.25.
        converged = [
            (1.0, [[0.0, 0.0, 0.0]]),
            (1.5, [[10.0, 0.0, 0.0]]),
            (2.0, [[0.7, 0.0, 0.0]]),
            (2.5, [[10.7, 0.0, 0.0]]),
        ]
        traj_conv = cw.select_trajectory(self.mol, converged, euclid_rmsd)
        self.assertEqual(cw.choose_policy(traj_conv, 'adaptive'), (2, 'converged'))
        self.assertEqual(cw.choose_policy(traj_conv, 'fixed8'), (4, 'exhausted'))

        # Novelty guard: if hybrid distance adds torsional/polar novelty > 0.25 even at RMSD 0.7 A,
        # adaptive must not stop at k=2.
        with patch.object(ap.ad.hy, 'distance', return_value=0.35):
            traj_novel = cw.select_trajectory(self.mol, converged, euclid_rmsd)
            self.assertEqual(cw.choose_policy(traj_novel, 'adaptive'), (4, 'exhausted'))

        # Energy-core guard: 19 conformers at x=0 (covered at k=1 -> 95% coverage) plus 1 uncovered
        # conformer at x=5 with low energy (+1.0 <= 3.0 kcal/mol). Even with low novelty threshold,
        # adaptive must cover the low-energy core at k=2 instead of stopping at k=1.
        core_case = [(1.0, [[0.0, 0.0, 0.0]])] * 19 + [(2.0, [[5.0, 0.0, 0.0]])]
        with patch.object(ap.ad.hy, 'distance', return_value=0.10):
            traj_core = cw.select_trajectory(self.mol, core_case, euclid_rmsd)
            self.assertEqual(cw.choose_policy(traj_core, 'adaptive'), (2, 'exhausted'))

        # Flexible > 32 clusters spaced by 3.0 A -> adaptive expands to cap 32, fixed8/16 stop early.
        flex = [(1.0 + 0.05 * i, [[float(i) * 3.0, 0.0, 0.0]]) for i in range(40)]
        traj_flex = cw.select_trajectory(self.mol, flex, euclid_rmsd)
        self.assertEqual(cw.choose_policy(traj_flex, 'fixed8'), (8, 'fixed'))
        self.assertEqual(cw.choose_policy(traj_flex, 'fixed16'), (16, 'fixed'))
        self.assertEqual(cw.choose_policy(traj_flex, 'fixed32'), (32, 'fixed'))
        self.assertEqual(cw.choose_policy(traj_flex, 'adaptive'), (32, 'cap'))

    def test_held_suffix_excluded_from_decisions_on_early_stops(self):
        prefix = [(2.0, [[0.0, 0.0, 0.0]]), (2.5, [[10.0, 0.0, 0.0]]), (3.0, [[0.7, 0.0, 0.0]])]
        bank_a = dict(
            early_stop=True, prefix_attempts=128, prefix_failed=125,
            suffix_attempts=384, suffix_failed=381,
            prefix=prefix,
            suffix=[(2.0, [[0.1, 0.0, 0.0]]), (2.0, [[10.1, 0.0, 0.0]]), (2.0, [[0.2, 0.0, 0.0]])],
        )
        bank_b = dict(
            early_stop=True, prefix_attempts=128, prefix_failed=125,
            suffix_attempts=384, suffix_failed=381,
            prefix=prefix,
            # Lower energy floor AND completely uncovered unseen conformers in suffix:
            suffix=[(0.5, [[50.0, 0.0, 0.0]]), (0.8, [[60.0, 0.0, 0.0]]), (1.0, [[70.0, 0.0, 0.0]])],
        )
        rows_a = {r['policy']: r for r in cw.evaluate_bank('t1', self.mol, bank_a, euclid_rmsd)}
        rows_b = {r['policy']: r for r in cw.evaluate_bank('t1', self.mol, bank_b, euclid_rmsd)}
        for policy in cw.POLICIES:
            for field in ('selected', 'stop_reason', 'centers_sha256', 'prefix_coverage',
                          'prefix_core_coverage', 'last_novelty', 'next_novelty'):
                self.assertEqual(rows_a[policy][field], rows_b[policy][field])
            self.assertEqual(rows_a[policy]['suffix_coverage'], 1.0)
            self.assertEqual(rows_b[policy]['suffix_coverage'], 0.0)
            self.assertAlmostEqual(rows_b[policy]['energy_gap_kcal_mol'], 1.5)

    def _build_sealed_split(self):
        ids = ['early', 'failed', 'full']
        roster = {t: t for t in ids}
        common = dict(split='dev', roster=ids, schema='test')
        source = self.root / 'source'
        source.mkdir()
        suffix_bank = self.root / 'suffix_bank'
        suffix_bank.mkdir()

        # 'early': stops at 128 (constant x=0 -> baseline 32, stable at 64 and 128), with 2 prefix
        # failures and 3 suffix failures + 10 unseen far conformers (x=20) in suffix.
        early_prefix = [make_attempt(0, error='embed fail'), make_attempt(1, error='unconverged')]
        early_prefix += [make_attempt(i, x=0.0, energy=2.0) for i in range(2, 128)]
        early_suffix = [make_attempt(i, error='suffix fail') for i in range(128, 131)]
        early_suffix += [make_attempt(i, x=20.0, energy=2.0) for i in range(131, 141)]
        early_suffix += [make_attempt(i, x=0.2, energy=2.0) for i in range(141, 512)]
        early_full = early_prefix + early_suffix

        # 'failed': all 512 attempts fail -> never stops early, runs to 512.
        failed_full = [make_attempt(i, error='embed fail') for i in range(512)]

        # 'full': distinct conformer every interval so CH34 never stops early -> runs to 512.
        full_rows = [make_attempt(i, x=float(i) * 2.0, energy=2.0) for i in range(512)]

        (source / 'early.json').write_bytes(ap.encode(early_prefix))
        (source / 'failed.json').write_bytes(ap.encode(failed_full))
        (source / 'full.json').write_bytes(ap.encode(full_rows))
        plan = dict(common, targets=ids, shard=None, workers=1)
        (source / 'plan.json').write_bytes(ap.encode(plan))
        (source / 'trials.csv').write_bytes(b't\n')
        (source / 'summary.csv').write_bytes(b's\n')
        source_digest = seal_dir(source)

        # adaptive_suffix writes only early-stop full bank ('early.json').
        (suffix_bank / 'early.json').write_bytes(ap.encode(early_full))
        audit_plan = dict(common, source=source_digest, audit=ap.sha(Path(asuf.__file__)))
        (suffix_bank / 'plan.json').write_bytes(ap.encode(audit_plan))
        (suffix_bank / 'trials.csv').write_bytes(b't\n')
        (suffix_bank / 'summary.csv').write_bytes(b's\n')
        suffix_seal = seal_dir(suffix_bank)
        return common, roster, source, source_digest, suffix_bank, suffix_seal

    def test_end_to_end_sealed_run_separates_prefix_suffix_and_failures(self):
        common, roster, source, source_digest, suffix_bank, suffix_seal = self._build_sealed_split()
        pool = SimpleNamespace(
            symmetry=lambda smiles: (self.mol, ()),
            lib=SimpleNamespace(pi=SimpleNamespace(load_backend=lambda: None),
                                symmetry_rmsd=euclid_rmsd))
        out = self.root / 'out'
        with (patch.dict(sys.modules, pool_depth=pool),
              patch.object(ap, 'protocol', return_value=(common, roster))):
            digest = cw.run(
                self.root, source, suffix_bank, out,
                split='dev', digest=source_digest, suffix_seal=suffix_seal, workers=1)
        self.assertEqual(ap.sha(out / 'seal.json'), digest)
        trials = {(r['target'], r['policy']): r for r in table(out / 'trials.csv')}
        self.assertEqual(len(trials), 12)

        # Early-stop target: 1 center selected, 100% prefix coverage, 371/381 unseen suffix covered.
        early_adapt = trials[('early', 'adaptive')]
        self.assertEqual(early_adapt['early_stop'], 'True')
        self.assertEqual(early_adapt['prefix_failed'], '2')
        self.assertEqual(early_adapt['suffix_failed'], '3')
        self.assertEqual(early_adapt['selected'], '1')
        self.assertEqual(float(early_adapt['prefix_coverage']), 1.0)
        self.assertEqual((early_adapt['suffix_covered'], early_adapt['suffix_eligible']), ('371', '381'))

        # All-failed target preserved with 0 selected and empty coverage rates.
        failed_adapt = trials[('failed', 'adaptive')]
        self.assertEqual(failed_adapt['all_failed'], 'True')
        self.assertEqual(failed_adapt['selected'], '0')
        self.assertEqual(failed_adapt['stop_reason'], 'empty')
        self.assertEqual(failed_adapt['prefix_coverage'], '')
        self.assertEqual(failed_adapt['suffix_coverage'], '')

        # Full-prefix target has no unseen suffix.
        self.assertEqual(trials[('full', 'fixed8')]['selected'], '8')
        self.assertEqual(trials[('full', 'fixed16')]['selected'], '16')
        self.assertEqual(trials[('full', 'fixed32')]['selected'], '32')
        self.assertEqual(trials[('full', 'adaptive')]['selected'], '32')
        self.assertEqual(trials[('full', 'adaptive')]['suffix_eligible'], '0')
        self.assertEqual(trials[('full', 'adaptive')]['suffix_coverage'], '')

        summary = {r['policy']: r for r in table(out / 'summary.csv')}
        self.assertEqual(summary['adaptive']['targets'], '3')
        self.assertEqual(summary['adaptive']['early_stops'], '1')
        self.assertEqual(summary['adaptive']['all_failed'], '1')
        self.assertEqual(summary['adaptive']['prefix_failed'], '514')
        self.assertEqual(summary['adaptive']['suffix_failed'], '3')
        self.assertEqual(summary['adaptive']['prefix_targets'], '2')
        self.assertEqual(summary['adaptive']['suffix_targets'], '1')
        self.assertEqual(summary['adaptive']['suffix_covered'], '371')
        self.assertEqual(summary['adaptive']['suffix_eligible'], '381')
        self.assertGreater(
            float(summary['adaptive']['pooled_prefix_coverage']),
            float(summary['fixed8']['pooled_prefix_coverage']))

    def test_tampering_prefix_drift_and_bad_params_rejected(self):
        common, roster, source, source_digest, suffix_bank, suffix_seal = self._build_sealed_split()
        pool = SimpleNamespace(
            symmetry=lambda smiles: (self.mol, ()),
            lib=SimpleNamespace(pi=SimpleNamespace(load_backend=lambda: None),
                                symmetry_rmsd=euclid_rmsd))
        with (patch.dict(sys.modules, pool_depth=pool),
              patch.object(ap, 'protocol', return_value=(common, roster))):
            # Bad parameter guards.
            for kwargs in (dict(workers=0), dict(workers=9), dict(workers=True),
                           dict(coverage_target=0.0), dict(coverage_target=1.1),
                           dict(core_energy_window=-0.1), dict(core_energy_window=11.0),
                           dict(novelty_threshold=-0.1), dict(novelty_threshold=1.1)):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    cw.run(self.root, source, suffix_bank, self.root / 'bad_param',
                           split='dev', digest=source_digest, suffix_seal=suffix_seal, **kwargs)

            # Wrong suffix seal.
            with self.assertRaisesRegex(ValueError, 'unexpected suffix seal'):
                cw.run(self.root, source, suffix_bank, self.root / 'bad_seal',
                       split='dev', digest=source_digest, suffix_seal='0' * 64)

            # Prefix drift inside sealed suffix bank.
            early_full = load(suffix_bank / 'early.json')
            early_full[5]['coords'][0][0] = 0.05
            (suffix_bank / 'early.json').write_bytes(ap.encode(early_full))
            drifted_seal = seal_dir(suffix_bank)
            with self.assertRaisesRegex(ValueError, 'regenerated prefix drift'):
                cw.run(self.root, source, suffix_bank, self.root / 'bad_drift',
                       split='dev', digest=source_digest, suffix_seal=drifted_seal)

            # Unexpected suffix file for a full-prefix target.
            (suffix_bank / 'full.json').write_bytes(b'[]')
            extra_seal = seal_dir(suffix_bank)
            with self.assertRaisesRegex(ValueError, 'unexpected suffix file for full prefix'):
                # Restore early.json first so we hit the full.json check.
                early_full[5]['coords'][0][0] = 0.0
                (suffix_bank / 'early.json').write_bytes(ap.encode(early_full))
                extra_seal = seal_dir(suffix_bank)
                cw.run(self.root, source, suffix_bank, self.root / 'bad_extra',
                       split='dev', digest=source_digest, suffix_seal=extra_seal)


if __name__ == '__main__':
    unittest.main()
