"""Selection must be reproducible before any crystal-reference labels are used."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import steric_selection as selection  # noqa: E402
import test_steric_lineage as fixtures  # noqa: E402
from test_pose_diversity import atom, model  # noqa: E402


def molecule(x):
    return model(atom(5, "A", x), atom(3, "H", 0, "HD"), atom(1, "B", x + 1))


class HardSelection(unittest.TestCase):
    def setUp(self):
        f = self.fixture = fixtures.Contribution()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.ligand = f.root / "ligand.pdbqt"
        self.ligand.write_text(molecule(0))
        poses = f.root / "dock/poses.pdbqt"
        poses.write_text(molecule(0) + molecule(2))
        sha = selection.bench.digest(self.ligand)
        f.run["inputs"]["ligand"]["pdbqt_sha256"] = sha
        f.run["artifacts"].append(dict(path=poses.name, bytes=poses.stat().st_size,
                                       sha256=selection.bench.digest(poses)))
        f.run["configuration"].update(rmsd_metric="direct", rmsd_cutoff_angstrom=2.)
        # The first two objectives coincide only at the six printed decimals.
        f.donor_child["search_objective"] -= 1e-8
        f.fresh["search_objective"] = -5.
        self.rows = []
        for r, x in ((f.promotion, 2.), (f.fresh, -1.5), (f.donor_child, 0.)):
            r["ligand_identity_hash"] = int(sha[:16], 16)
            pose = {k: r[k] for k in ("version", "seed", "ligand_identity_hash", "candidate_id")}
            pose.update(heavy_serials=[5, 1], heavy_coords=[[x, 0., 0.], [x + 1, 0., 0.]])
            self.rows.extend([(selection.LINEAGE, r), (selection.POSE, pose)])

    def recover(self, rows=None):
        f = self.fixture
        (f.root / "dock/manifest.json").write_text(json.dumps(f.run))
        (f.root / "stderr.log").write_bytes(b"diagnostic\n" + b"".join(
            key + b"\t" + json.dumps(item).encode() + b"\n"
            for key, item in (self.rows if rows is None else rows)))
        return selection.read_selection(f.root, self.ligand, 42, f.cfg, exit_code=0)

    def test_replay_cutoff_is_not_the_label_threshold(self):
        rows = {i: dict(search_objective=i, chain=0, proposal_index=i,
                        heavy_coords=[(x, 0., 0.)]) for i, x in enumerate((0., 1.5, 3.0))}
        self.assertEqual(selection._select(rows, 50)[0], (0, 2))
        self.assertEqual(selection._select(rows, 50, cutoff=1.5)[0], (0, 1, 2))
        self.assertEqual(selection.CUTOFF, 2.0)
        for cutoff in (0., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                selection._select(rows, 50, cutoff=cutoff)

    def test_suppressed_hit_and_unvisited_tail_are_distinct(self):
        replay = self.recover()
        self.assertEqual(replay.serials, (5, 1))
        self.assertNotIn("heavy_coords", repr(replay))
        self.assertEqual(replay.published, (33, 29))
        self.assertEqual(replay.suppressed_by, {30: 33})
        # Exactly 2 A is a hit, but the two output poses at 2 A are distinct.
        ref = {1: (-2.5, 0, 0), 5: (-3.5, 0, 0)}
        self.assertEqual(selection._measure_hits(replay, ref), dict(
            eligible_hits=1, published_hits=0, suppressed_hits=1, unvisited_hits=0, first_hit=0))
        self.assertEqual(selection._measure_hits(
            replay, {1: (5, 0, 0), 5: (4, 0, 0)})["first_hit"], 2)
        self.fixture.cfg.modes = self.fixture.run["configuration"]["num_modes"] = 2
        replay = self.recover()
        self.assertEqual(replay.suppressed_by, {})
        self.assertEqual(replay.after_limit, (30,))
        self.assertEqual(selection._measure_hits(replay, ref)["unvisited_hits"], 1)
        with self.assertRaises(ValueError):
            selection._measure_hits(replay, {1: (0, 0, 0)})

    def test_reference_identity_and_missing_output(self):
        root = self.fixture.root
        replay = self.recover()
        (root / "box.json").write_text(json.dumps(dict(center=[0]*3, size=[12]*3)))
        ref = root / "crystal_ligand_heavy.json"
        atoms = [dict(serial=i, element="C", coords=[x, 0, 0]) for i, x in [(5, 0), (1, 1)]]
        ref.write_text(json.dumps(atoms))
        self.assertEqual(selection.measure_hits(replay, root)["first_hit"], 1)
        atoms[0]["coords"][0] += 1
        ref.write_text(json.dumps(atoms))
        with self.assertRaisesRegex(ValueError, "reference coordinates"):
            selection.measure_hits(replay, root)
        (root / "dock/poses.pdbqt").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete selection evidence"):
            self.recover()
        self.ligand.write_text(molecule(1))
        with self.assertRaisesRegex(ValueError, "reference ligand mismatch"):
            selection.measure_hits(replay, root)

    def test_missing_or_cross_run_pose_and_invalid_coordinates(self):
        for bad in (self.rows[:-1], self.rows + self.rows[-1:], self.rows[1:],
                    self.rows[:1] + [(b"diagnostic", {})] + self.rows[1:]):
            with self.assertRaises(ValueError):
                self.recover(bad)
        prefix, valid = self.rows[3]
        for updates in (dict(version=True), dict(seed=43), dict(candidate_id=33),
                        dict(ligand_identity_hash=4), dict(heavy_serials=[1, 5]),
                        dict(heavy_serials=[5, True]), dict(heavy_coords=[]),
                        dict(heavy_coords=[[0] * 3, [0, 1, float("nan")]])):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.recover(self.rows[:3] + [(prefix, dict(valid, **updates))] + self.rows[4:])

    def test_ties_and_published_geometry(self):
        r = self.fixture.donor_child
        r["search_objective"] = self.fixture.promotion["search_objective"]
        with self.assertRaisesRegex(ValueError, "selection mismatch"):
            self.recover()
        r["search_objective"] -= 1e-8
        point = self.rows[-1][1]["heavy_coords"][0]
        point[0] = -0.0004
        self.assertEqual(self.recover().published, (33, 29))
        point[0] = -0.0006
        with self.assertRaisesRegex(ValueError, "published coordinates"):
            self.recover()
        tied = {i: dict(search_objective=e, chain=0, proposal_index=1, heavy_coords=((i, 0, 0),))
                for i, e in [(8, -0.), (7, 0.)]}
        self.assertEqual(selection._select(tied, 1), ((7,), {}, (8,)))

    def test_rejects_input_policy_and_artifact_drift(self):
        config = self.fixture.run["configuration"]
        for key, value in (("rmsd_metric", "symmetry"), ("refine_direct", "minimize"),
                           ("rmsd_cutoff_angstrom", 1.9), ("energy_window", 3.0)):
            before = config.copy()
            config[key] = value
            with self.assertRaisesRegex(ValueError, "selection policy"):
                self.recover()
            config.clear()
            config.update(before)
        self.ligand.write_text(molecule(1))
        with self.assertRaisesRegex(ValueError, "digest"):
            self.recover()
        self.ligand.write_text(molecule(0))
        self.fixture.run["artifacts"][-1]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest"):
            self.recover()
