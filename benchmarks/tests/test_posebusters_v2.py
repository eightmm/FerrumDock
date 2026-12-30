"""Dependency-free tests for PoseBusters v2 source indexing, prep contracts, and aggregation."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from zipfile import ZipFile

POSEBUSTERS_DIR = Path(__file__).resolve().parents[1] / "posebusters_v2"
TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load("freeze_posebusters", POSEBUSTERS_DIR / "freeze_sources.py")
PREP = _load("prepare_posebusters_v2", POSEBUSTERS_DIR / "prepare_posebusters_v2.py")
RUN = _load("run_posebusters_v2", POSEBUSTERS_DIR / "run_posebusters_v2.py")


def archive_with(members):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in members:
            archive.writestr(name, data)
    stream.seek(0)
    return ZipFile(stream)


class TestPoseBustersSources(unittest.TestCase):
    def test_roster_is_sorted_and_duplicates_rejected(self):
        self.assertEqual(MOD.parse_roster(b"7abc_LIG\n6DEF_ABC\n", 2),
                         ["6DEF_ABC", "7ABC_LIG"])
        with self.assertRaises(ValueError):
            MOD.parse_roster(b"7abc_LIG\n7ABC_LIG\n", 2)
        with self.assertRaises(ValueError):
            MOD.parse_roster(b"unknown\n", 1)

    def test_full_roster_preserved_with_missing_files_and_overlap(self):
        names = [("data/7abc_LIG/7abc_LIG" + suffix, b"source")
                 for suffix in MOD.ROLES.values()]
        with archive_with(names) as archive:
            rows = MOD.index_archive(archive, ["6DEF_ABC", "7ABC_LIG"], {"7ABC"})
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["source_status"], "missing_source")
        self.assertEqual(rows[1]["source_status"], "indexed")
        self.assertTrue(rows[1]["exact_pdb_overlap"])
        self.assertEqual(len(rows[1]["files"]["reference"]["sha256"]), 64)

    def test_duplicate_member_role_rejected(self):
        with archive_with([
            ("a/7ABC_LIG_protein.pdb", b"first"),
            ("b/7ABC_LIG_protein.pdb", b"second"),
        ]) as archive:
            with self.assertRaises(ValueError):
                MOD.index_archive(archive, ["7ABC_LIG"], set())

    def test_archive_paths_not_extracted(self):
        with archive_with([("../7ABC_LIG_protein.pdb", b"data")]) as archive:
            with self.assertRaises(ValueError):
                MOD.index_archive(archive, ["7ABC_LIG"], set())

    def test_reference_box_uses_5a_face_padding_and_20a_minimum(self):
        box = PREP.compute_reference_box([(0.0, 0.0, 0.0), (4.0, 12.0, 2.0)])
        self.assertEqual(box["center"], [2.0, 6.0, 1.0])
        # X span 4 + 10 = 14 -> clamped to 20; Y span 12 + 10 = 22; Z span 2 + 10 = 12 -> 20
        self.assertEqual(box["size"], [20.0, 22.0, 20.0])
        self.assertEqual(box["box_policy"], "known-pocket-holo-redocking")

    def test_untyped_receptor_reports_sodium_without_aliasing_acceptor_nitrogen(self):
        atoms = [mock.Mock(is_ignore=True, atom_type=None, atomic_num=1),
                 mock.Mock(is_ignore=False, atom_type='NA', atomic_num=7)]
        monomer = mock.Mock(input_resname='NA', molsetup=mock.Mock(atoms=atoms))
        PREP._check_receptor_atom_types({'A:609': monomer})
        atoms.append(mock.Mock(is_ignore=False, atom_type=None, atomic_num=11))
        with self.assertRaisesRegex(ValueError, 'A:609:NA setup_index=2 atomic_number=11'):
            PREP._check_receptor_atom_types({'A:609': monomer})
        self.assertIsNone(atoms[-1].atom_type)

    def test_meeko_pocket_omission_is_strictly_outside_box_and_audited(self):
        box = PREP.compute_reference_box([(0., 0., 0.)])
        expected = {'CA', 'N', 'C', 'O', 'CB', 'OG'}

        def atom(x, label='CA', residue='SER', record='ATOM  ', alt=' '):
            return (f'{record}    1 {label:>4}{alt}{residue} A  15    {x:8.3f}{0.:8.3f}{0.:8.3f}'
                    f'{1.:6.2f}{0.:6.2f}          {label[0]:>2}')

        far = atom(18.001)
        result = PREP._audit_distant_residue('A:15', [far], expected, box)
        self.assertAlmostEqual(result['min_box_distance_A'], 8.001)
        self.assertEqual(result['omitted_serials'], [1])
        self.assertEqual(result['missing'], sorted(expected - {'CA'}))
        for lines in ([atom(18.)], [far, atom(0., 'N')], [atom(float('nan'))], [far, far],
                      [atom(30., record='HETATM')], [atom(30., residue='HOH')],
                      [atom(30., alt='A')], [atom(30., label='CX')], [atom(30., k) for k in expected]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                PREP._audit_distant_residue('A:15', lines, expected, box)

    def test_torsion_strata_buckets(self):
        self.assertEqual(PREP.torsion_stratum(0), "0-2")
        self.assertEqual(PREP.torsion_stratum(2), "0-2")
        self.assertEqual(PREP.torsion_stratum(3), "3-6")
        self.assertEqual(PREP.torsion_stratum(6), "3-6")
        self.assertEqual(PREP.torsion_stratum(7), "7-12")
        self.assertEqual(PREP.torsion_stratum(12), "7-12")
        self.assertEqual(PREP.torsion_stratum(13), "13+")

    @staticmethod
    def _summary_rows():
        return [
            {
                "target_id": "5AAA_L1", "status": "completed", "exact_pdb_overlap": False,
                "torsion_stratum": "3-6", "top1_sym_rmsd": 1.2, "top9_sym_rmsd": 1.2,
                "top1_direct_rmsd": 1.4, "top1_pb_valid": True, "top9_joint": True,
                "top1_pb_failed_checks": [], "wall_seconds": 0.9, "search_seconds": 0.4,
            },
            {
                "target_id": "5BBB_L2", "status": "completed", "exact_pdb_overlap": True,
                "torsion_stratum": "3-6", "top1_sym_rmsd": 1.5, "top9_sym_rmsd": 1.5,
                "top1_direct_rmsd": 1.5, "top1_pb_valid": False, "top9_joint": False,
                "top1_pb_failed_checks": ["internal_energy"], "wall_seconds": 1.1, "search_seconds": 0.6,
            },
            {
                "target_id": "5CCC_L3", "status": "prep_failed", "exact_pdb_overlap": False,
                "torsion_stratum": "unknown",
            },
            {
                "target_id": "5DDD_L4", "status": "missing_source", "exact_pdb_overlap": False,
                "torsion_stratum": "unknown",
            },
        ]

    def test_summary_keeps_prep_and_missing_failures_in_planned_denominator(self):
        agg = RUN.aggregate_all(self._summary_rows(), expected_pb=True)
        overall = agg["overall"]
        self.assertEqual(overall["n_planned"], 4)
        self.assertEqual(overall["n_completed"], 2)
        self.assertEqual(overall["n_failed"], 2)
        # 2 RMSD<=2 out of 4 planned = 50.0%; 1 joint out of 4 planned = 25.0%
        self.assertEqual(overall["top1_sym_le_2"]["pct"], 50.0)
        self.assertEqual(overall["top1_pb_valid"]["pct"], 25.0)
        self.assertEqual(overall["top1_joint"]["pct"], 25.0)
        self.assertEqual(overall["top9_joint"]["pct"], 25.0)
        self.assertEqual(overall["top1_pb_failed_checks"], {"internal_energy": 1})
        # Non-overlap excludes 5BBB_L2 (1 joint / 3 planned)
        self.assertEqual(agg["exact_pdb_nonoverlap"]["n_planned"], 3)
        self.assertEqual(agg["exact_pdb_nonoverlap"]["top1_joint"]["hits"], 1)

    def test_aggregate_legacy_unknowns_and_stratum_consistency(self):
        legacy = {"target_id": "legacy", "status": "timeout"}
        agg = RUN.aggregate_all([legacy])
        self.assertEqual(agg["by_torsion_stratum"]["unknown"]["n_planned"], 1)
        self.assertEqual(agg["exact_pdb_nonoverlap"]["n_planned"], 0)
        self.assertNotIn("torsion_stratum", legacy)
        first = self._summary_rows()[0]
        for change in ({"torsion_stratum": "8+"}, {"torsion_stratum": None},
                       {"exact_pdb_overlap": 0}, {"torsion_stratum": "7-12"},
                       {"exact_pdb_overlap": True}, {"prep_status": "prep_failed"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                RUN.aggregate_all([dict(first, seed=42), dict(first, seed=43, **change)])

    def test_runner_does_not_invent_nonoverlap(self):
        def make(**metadata):
            return RUN._new_row(dict(prep_status="missing_source", **metadata), "t", 42,
                                mock.Mock(), {"resolved": False}, {}, {})
        self.assertNotIn("exact_pdb_overlap", make())
        self.assertIs(make(exact_pdb_overlap=False)["exact_pdb_overlap"], False)
        for bad in (0, None, "false"):
            with self.assertRaises(ValueError):
                make(exact_pdb_overlap=bad)

    def test_summary_invalid_values_cannot_be_hits_or_times(self):
        first = self._summary_rows()[0]
        for key in ("top1_sym_rmsd", "top9_sym_rmsd", "top1_direct_rmsd", "wall_seconds", "search_seconds"):
            for bad in (False, -0.1, float("nan"), float("inf"), 10**400, "1"):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    RUN.summarize_records([{**first, key: bad}])
        for key in ("top1_pb_valid", "top9_joint"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                RUN.summarize_records([{**first, key: 1}])

    def test_summary_ci_reuses_exact_bootstrap_only_for_equal_ordered_pairs(self):
        rows = self._summary_rows()
        metrics = ("top1_sym_le_2", "top9_sym_le_2", "top1_direct_le_2", "top1_pb_valid", "top1_joint", "top9_joint")
        RUN._cached_cluster_ci.cache_clear()
        self.addCleanup(RUN._cached_cluster_ci.cache_clear)
        original = RUN.rep.bootstrap_target_cluster_ci
        with mock.patch.object(RUN.rep, "bootstrap_target_cluster_ci", wraps=original) as helper:
            cached = RUN.summarize_records(rows)
            self.assertEqual(helper.call_count, 2)  # six metrics share two ordered pair tuples
            rmsd, pb = [(1, 1), (1, 1), (0, 1), (0, 1)], [(1, 1), (0, 1), (0, 1), (0, 1)]
            for key in metrics:
                self.assertEqual(cached[key]["ci95_pct"], list(original(rmsd if key.endswith("_2") else pb)), key)
            cached["top1_sym_le_2"]["ci95_pct"].append("mutated")
            again = RUN.summarize_records(rows)
            self.assertEqual(helper.call_count, 2)
            self.assertEqual(again["top1_sym_le_2"]["ci95_pct"], list(original(rmsd)))
            with mock.patch.object(RUN, "_CI_CACHE_MAX_PAIRS", 3):  # oversized: every call bypasses the cache
                size = RUN._cached_cluster_ci.cache_info().currsize
                self.assertEqual(RUN.summarize_records(rows), again)
                self.assertEqual(RUN.summarize_records(rows), again)
                self.assertEqual(helper.call_count, 2 + 12)
                self.assertEqual(RUN._cached_cluster_ci.cache_info().currsize, size)
            reordered = RUN.summarize_records(rows[::-1])
            self.assertEqual(helper.call_count, 14 + 2)
            self.assertEqual(reordered["top1_sym_le_2"]["ci95_pct"], list(original(rmsd[::-1])))
            changed = [{**rows[0], "top1_sym_rmsd": 3.0}, *rows[1:]]
            self.assertEqual(RUN.summarize_records(changed)["top1_sym_le_2"]["ci95_pct"],
                             list(original([(0, 1), (1, 1), (0, 1), (0, 1)])))
            self.assertEqual(helper.call_count, 16 + 2)  # top1_sym and top1_joint keys change; the rest hit
            size = RUN._cached_cluster_ci.cache_info().currsize
            empty = RUN.summarize_records([])
            self.assertEqual([empty[key]["ci95_pct"] for key in metrics], [None] * 6)
            self.assertEqual(RUN._cached_cluster_ci.cache_info().currsize, size)

    def test_prepared_only_uses_prep_status_and_keeps_timeout_eval_failed(self):
        def row(status, prep="prepared"):
            return {"target_id": "T_" + status, "status": status, "prep_status": prep}
        rows = [row("completed"), row("dock_failed"), row("timeout"), row("eval_failed"), row("input_failed"),
                row("prep_failed", "prep_failed"), row("missing_source", "missing_source")]
        agg = RUN.aggregate_all(rows, expected_pb=False)
        self.assertEqual(agg["prepared_only"]["n_planned"], 5)
        self.assertEqual(agg["overall"]["n_planned"], 7)
        legacy = RUN.aggregate_all([{"target_id": "a", "status": "timeout"},
                                    {"target_id": "b", "status": "prep_failed"}], expected_pb=False)
        self.assertEqual(legacy["prepared_only"]["n_planned"], 1)

    def _targets(self, n, dup=False):
        ids = [f"{i:04d}_LIG" for i in range(n)]
        if dup:
            ids[-1] = ids[0]
        return [{"target_id": i, "prep_status": "prep_failed"} for i in ids]

    def test_plan_coverage_labels_partial_and_full(self):
        seeds = [1, 2]
        full = RUN.plan_coverage(self._targets(308), seeds)
        self.assertTrue(full["full_size"])
        self.assertEqual(full["planned_rows"], 616)
        RUN.validate_full_cohort(full)
        short = RUN.plan_coverage(self._targets(10), seeds)
        self.assertEqual((short["coverage"], short["selected_targets"]), ("partial", 10))
        trunc = RUN.plan_coverage(self._targets(308), seeds, max_targets=5)
        self.assertTrue(trunc["truncated"])
        self.assertFalse(RUN.plan_coverage(self._targets(308), seeds, max_targets=400)["truncated"])

    def test_full_cohort_enforcement_rejects_bad_plans(self):
        good = self._targets(308)
        bad = [
            RUN.plan_coverage(self._targets(10), [1]),
            RUN.plan_coverage(good, [1], max_targets=5),
            RUN.plan_coverage(self._targets(308, dup=True), [1]),
            RUN.plan_coverage(good[:-1] + [{"target_id": " "}], [1]),
            RUN.plan_coverage(good[:-1] + [{"target_id": 1234}], [1]),
            RUN.plan_coverage(good[:-1] + [{"target_id": "../x"}], [1]),
            RUN.plan_coverage(good[:-1] + [{"target_id": "0307_lig"}], [1]),
            RUN.plan_coverage(good[:-1] + [{"target_id": "0307_LIG "}], [1]),
            RUN.plan_coverage(good, []),
            RUN.plan_coverage(good, [1, 1]),
        ]
        for cov in bad:
            self.assertFalse(cov["full_size"])
            with self.assertRaises(ValueError):
                RUN.validate_full_cohort(cov)

    def test_run_benchmark_validates_before_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            args = self._prepared_args(tmp, self._targets(3), [1])
            args.smoke, args.require_full_cohort = False, True
            with self.assertRaises(ValueError):
                RUN.run_benchmark(args)
            self.assertFalse(out.exists())

    def test_path_shaped_target_id_rejected_before_side_effects(self):
        import argparse
        with tempfile.TemporaryDirectory() as tmp:
            man = Path(tmp) / "m.json"
            targets = [{"target_id": "../evil", "prep_status": "prepared", "target_dir": tmp}]
            man.write_text(json.dumps({"schema": "fd-posebusters-v2-prepared-v1", "targets": targets}),
                           encoding="utf-8")
            out = Path(tmp) / "out"
            args = argparse.Namespace(manifest=man, out_dir=out, max_targets=0, seeds=[1], skip_pb=True)
            with self.assertRaises(ValueError):
                RUN.run_benchmark(args)
            self.assertFalse(out.exists())

    def _prepared_target(self, tmp, tid):
        tdir = Path(tmp) / tid
        tdir.mkdir()
        for name in ("receptor.pdbqt", "receptor.fdmol", "ligand.pdbqt", "ligand.fdmol", "box.json",
                     "crystal_ligand_heavy.json", "ligand_graph_map.json", "ref.sdf", "rec.pdb"):
            (tdir / name).write_text("synthetic " + name, encoding="utf-8")
        return {"target_id": tid, "pdb_id": "1", "ccd_id": "A", "prep_status": "prepared",
                "target_dir": str(tdir), "prepared_sha256": {
                    name: RUN._sha256(tdir / name) for name in
                    ("receptor.pdbqt", "receptor.fdmol", "ligand.pdbqt", "ligand.fdmol", "box.json")}}

    def _fake_geometry(self, tdir):
        return {}, [1], {1: (0, 0, 0)}, {"ref_sdf": str(tdir / "ref.sdf"), "rec_pdb": str(tdir / "rec.pdb")}

    def _prepared_args(self, tmp, targets, seeds, backend="cpu", scoring="vina", resident_mc=False):
        import argparse
        man = Path(tmp) / "m.json"
        binary = Path(tmp) / "fd"
        binary.write_bytes(b"synthetic executable")
        man.write_text(json.dumps({"schema": "fd-posebusters-v2-prepared-v1", "targets": targets}),
                       encoding="utf-8")
        return argparse.Namespace(manifest=man, out_dir=Path(tmp) / "out", max_targets=0, seeds=seeds,
                                  smoke=True, skip_pb=True, backend=backend, scoring=scoring, optimizer="opt00",
                                  ferrumdock=binary, resident_mc=resident_mc, num_modes=9,
                                  exhaustiveness=0, mc_steps=0, local_evals=0, timeout_s=5, gpu_lock=None)

    def test_bad_target_artifacts_keep_all_planned_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            targets = [
                {"target_id": "0001_AAA", "pdb_id": "1", "ccd_id": "A", "prep_status": "prepared",
                 "target_dir": str(Path(tmp) / "missing")},
                self._prepared_target(tmp, "0002_BBB"),
                {"target_id": "0003_CCC", "pdb_id": "3", "ccd_id": "C", "prep_status": "prep_failed",
                 "rejection_reason": "r"},
            ]
            args = self._prepared_args(tmp, targets, [1, 2])

            def fake_run(cmd, **kw):
                run_dir = Path(cmd[cmd.index("--out-dir") + 1])
                run_dir.mkdir(parents=True)
                (run_dir / "poses.pdbqt").write_text("", encoding="utf-8")
                (run_dir / "manifest.json").write_text("[1]", encoding="utf-8")  # malformed engine metrics
                return mock.Mock(returncode=0, stderr="", stdout="")

            with mock.patch.object(RUN, "_load_target_geometry", self._fake_geometry), \
                    mock.patch.object(RUN.rep, "rdkit_symmetry_permutations", lambda *a: ([], None)), \
                    mock.patch.object(RUN, "_evaluate_run_result",
                                      lambda *a, **k: {"symmetry_method": k["symmetry_method"]}), \
                    mock.patch.object(RUN.subprocess, "run", fake_run):
                summary = RUN.run_benchmark(args)
            self.assertEqual(summary["plan_coverage"]["records"], 6)
            self.assertEqual(summary["aggregates"]["overall"]["symmetry_methods"], {})
            rows = [json.loads(line) for line in
                    RUN.lzma.open(Path(tmp) / "out" / "runs.jsonl.xz", "rt", encoding="utf-8")]
            by = {(r["target_id"], r["seed"]): r for r in rows}
            self.assertEqual(len(by), 6)
            for seed in (1, 2):
                bad = by[("0001_AAA", seed)]
                self.assertEqual((bad["status"], bad["prep_status"]), ("input_failed", "prepared"))
                self.assertIn("FileNotFoundError", bad["failure_reason"])
                self.assertEqual(by[("0002_BBB", seed)]["status"], "eval_failed")
                self.assertIn("ValueError", by[("0002_BBB", seed)]["failure_reason"])
                self.assertEqual(by[("0003_CCC", seed)]["status"], "prep_failed")
            self.assertEqual(summary["aggregates"]["prepared_only"]["n_planned"], 4)
            self.assertEqual(summary["aggregates"]["overall"]["n_planned"], 6)

    def test_smoke_run_records_partial_coverage_and_failure_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            targets = [{"target_id": f"T{i}", "pdb_id": "x", "ccd_id": "y", "prep_status": "prep_failed",
                        "rejection_reason": "r"} for i in range(3)]
            args = self._prepared_args(tmp, targets, [1, 2])
            args.max_targets = 2
            summary = RUN.run_benchmark(args)
            cov = summary["plan_coverage"]
            self.assertEqual(summary["schema"], "fd-posebusters-v2-summary-v1")
            self.assertEqual((cov["coverage"], cov["truncated"], cov["selected_targets"],
                              cov["manifest_targets"], cov["records"]), ("partial", True, 2, 3, 4))
            self.assertEqual(summary["aggregates"]["overall"]["n_planned"], 4)

    def test_full_scope_checks_exact_roster_and_frozen_options_before_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            targets = self._targets(308)
            args = self._prepared_args(tmp, targets, list(RUN.DEFAULT_SEEDS))
            args.smoke, args.skip_pb = False, False
            args.expected_roster = Path(tmp) / "author-roster.txt"
            args.expected_roster.write_text("\n".join(t["target_id"] for t in targets) + "\n")
            manifest = json.loads(args.manifest.read_text())
            selected, cov, scope, roster = RUN._validate_plan(args, manifest)
            self.assertEqual((len(selected), cov["planned_rows"], scope), (308, 1540, "full_cohort"))
            self.assertTrue(cov["exact_roster_checked"])
            self.assertEqual(roster["sha256"], RUN._sha256(args.expected_roster))
            cases = [
                {"expected_roster": None}, {"seeds": [42]}, {"skip_pb": True}, {"num_modes": 8},
                {"require_full_cohort": True, "smoke": True},
                {"require_full_cohort": True, "max_targets": 400},
                {"seeds": [42, 42]}, {"max_targets": -1}, {"timeout_s": 0}, {"mc_steps": -1},
            ]
            with mock.patch.object(RUN, "PoseBustersWorker") as worker, \
                    mock.patch.object(RUN.subprocess, "run") as dock:
                for overrides in cases:
                    invalid = type(args)(**{**vars(args), **overrides})
                    with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                        RUN.run_benchmark(invalid)
                    self.assertFalse(args.out_dir.exists())
                # Same count and grammar, but one substituted identifier.
                manifest["targets"][-1]["target_id"] = "9999_X"
                args.manifest.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "expected roster"):
                    RUN.run_benchmark(args)
                worker.assert_not_called()
                dock.assert_not_called()

    def test_record_validation_requires_exact_identity_and_terminal_status(self):
        targets = self._targets(2)
        rows = [{"target_id": t["target_id"], "seed": seed, "status": "prep_failed"}
                for t in targets for seed in (42, 43)]
        RUN._validate_records(rows, targets, [42, 43])
        for invalid in (rows[:-1], rows[:-1] + [rows[0]],
                        rows[:-1] + [{**rows[-1], "seed": 44}],
                        rows[:-1] + [{**rows[-1], "status": "running"}]):
            with self.assertRaises(RuntimeError):
                RUN._validate_records(invalid, targets, [42, 43])

    def test_roster_receipt_hashes_the_validated_snapshot_and_labels_subsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            targets = self._targets(308)
            args = self._prepared_args(tmp, targets, list(RUN.DEFAULT_SEEDS))
            args.smoke, args.skip_pb = False, False
            args.expected_roster = Path(tmp) / "roster.txt"
            snapshot = ("\n".join(t["target_id"] for t in targets) + "\n").encode()
            args.expected_roster.write_bytes(snapshot)
            read_bytes = Path.read_bytes
            reads = []

            def replace_after_read(path):
                data = read_bytes(path)
                if path == args.expected_roster:
                    reads.append(path)
                    path.write_bytes(b"a deterministic replacement, not the validated roster\n")
                return data

            manifest = json.loads(args.manifest.read_bytes())
            with mock.patch.object(Path, "read_bytes", replace_after_read):
                _, cov, _, receipt = RUN._validate_plan(args, manifest)
            self.assertEqual(reads, [args.expected_roster])
            self.assertEqual(receipt["sha256"], RUN.hashlib.sha256(snapshot).hexdigest())
            self.assertNotEqual(receipt["sha256"], RUN._sha256(args.expected_roster))
            self.assertTrue(cov["exact_roster_checked"])
            args.expected_roster.write_bytes(snapshot)
            args.smoke, args.max_targets = True, 5
            selected, cov, scope, _ = RUN._validate_plan(args, manifest)
            self.assertEqual((len(selected), scope), (5, "smoke"))
            self.assertTrue(cov["roster_membership_checked"])
            self.assertFalse(cov["exact_roster_checked"])

    def test_manifest_receipt_hashes_the_parsed_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self._prepared_args(tmp, self._targets(1), [42])
            snapshot = args.manifest.read_bytes()
            read_bytes = Path.read_bytes
            reads = []

            def replace_after_read(path):
                data = read_bytes(path)
                if path == args.manifest:
                    reads.append(path)
                    path.write_bytes(b'{"targets": []}')
                return data

            with mock.patch.object(Path, "read_bytes", replace_after_read):
                summary = RUN.run_benchmark(args)
            self.assertEqual(reads, [args.manifest])
            self.assertEqual(summary["manifest_sha256"], RUN.hashlib.sha256(snapshot).hexdigest())
            self.assertNotEqual(summary["manifest_sha256"], RUN._sha256(args.manifest))
            self.assertEqual(summary["aggregates"]["overall"]["n_planned"], 1)

    def test_full_symmetry_preflight_import_and_capability_fail_before_side_effects(self):
        import builtins
        original_import = builtins.__import__

        def unavailable(name, *args, **kwargs):
            if name == "rdkit":
                raise ImportError("synthetic missing outer RDKit")
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            targets = self._targets(308)
            args = self._prepared_args(tmp, targets, list(RUN.DEFAULT_SEEDS))
            args.smoke, args.skip_pb = False, False
            args.expected_roster = Path(tmp) / "roster.txt"
            args.expected_roster.write_text("\n".join(t["target_id"] for t in targets) + "\n")
            broken_chem = mock.Mock()
            broken_chem.MolFromSmiles.return_value.GetSubstructMatches.side_effect = RuntimeError("broken RDKit")
            for dependency in (mock.patch.object(builtins, "__import__", unavailable),
                               mock.patch.dict(sys.modules, {"rdkit": mock.Mock(Chem=broken_chem)})):
                with dependency, mock.patch.object(RUN, "PoseBustersWorker") as worker, \
                        mock.patch.object(RUN.subprocess, "run") as dock, \
                        self.assertRaisesRegex(RuntimeError, "pinned chemistry interpreter"):
                    RUN.run_benchmark(args)
                worker.assert_not_called()
                dock.assert_not_called()
                self.assertFalse(args.out_dir.exists())
            # An actual capability probe succeeds independently of the separate PB environment.
            chem = mock.Mock()
            chem.MolFromSmiles.return_value.GetSubstructMatches.return_value = ((0,),)
            with mock.patch.dict(sys.modules, {"rdkit": mock.Mock(Chem=chem)}):
                RUN._require_symmetry_evaluator()
            chem.MolFromSmiles.return_value.GetSubstructMatches.assert_called_once_with(
                chem.MolFromSmiles.return_value, uniquify=False, useChirality=True, maxMatches=4096)
            args.smoke, args.skip_pb, args.max_targets = True, True, 1
            with mock.patch.object(RUN, "_require_symmetry_evaluator") as preflight:
                summary = RUN.run_benchmark(args)
            preflight.assert_not_called()
            self.assertEqual(summary["run_scope"], "smoke")

    def test_receipts_hash_artifacts_and_refuse_overwrite_without_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            targets = [{"target_id": "T1", "prep_status": "prep_failed", "rejection_reason": str(Path(tmp) / "secret")}]
            args = self._prepared_args(tmp, targets, [42])
            summary = RUN.run_benchmark(args)
            rows_path = args.out_dir / "runs.jsonl.xz"
            summary_path = args.out_dir / "summary.json"
            original = (rows_path.read_bytes(), summary_path.read_bytes())
            self.assertEqual(summary["records_sha256"], RUN._sha256(rows_path))
            self.assertEqual(summary["manifest_sha256"], RUN._sha256(args.manifest))
            self.assertEqual(summary["ferrumdock_bin_sha256"], RUN._sha256(args.ferrumdock))
            self.assertEqual(summary["metrics_version"], "fd-posebusters-v2-metrics-v2")
            self.assertEqual(summary["run_scope"], "smoke")
            with RUN.lzma.open(rows_path, "rt") as stream:
                rows = stream.read()
            self.assertNotIn(tmp, rows + summary_path.read_text())
            with mock.patch.object(RUN, "PoseBustersWorker") as worker, self.assertRaises(FileExistsError):
                RUN.run_benchmark(args)
            worker.assert_not_called()
            self.assertEqual(original, (rows_path.read_bytes(), summary_path.read_bytes()))

    def test_receipt_publication_exposes_only_complete_summary_bound_to_final_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self._prepared_args(tmp, self._targets(1), [42])
            link = RUN.os.link
            published = []

            def inspect_link(source, dest):
                self.assertEqual(source.parent.parent, args.out_dir)
                self.assertFalse(RUN.os.path.lexists(dest))
                if dest.name == "summary.json":
                    summary = json.loads(source.read_bytes())
                    self.assertEqual(summary["records_sha256"], RUN._sha256(args.out_dir / "runs.jsonl.xz"))
                else:
                    with RUN.lzma.open(source, "rt") as stream:
                        self.assertEqual(json.loads(stream.readline())["status"], "prep_failed")
                    self.assertFalse((args.out_dir / "summary.json").exists())
                link(source, dest)
                self.assertEqual(dest.read_bytes(), source.read_bytes())
                published.append(dest.name)

            with mock.patch.object(RUN.os, "link", inspect_link):
                RUN.run_benchmark(args)
            self.assertEqual(published, ["runs.jsonl.xz", "summary.json"])
            self.assertEqual({p.name for p in args.out_dir.iterdir()}, set(published))

    def test_existing_dangling_receipt_symlinks_are_preserved_before_work(self):
        for name in ("summary.json", "runs.jsonl.xz"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                args = self._prepared_args(tmp, self._targets(1), [42])
                args.out_dir.mkdir()
                dest = args.out_dir / name
                dest.symlink_to("missing-competitor-output")
                with mock.patch.object(RUN, "PoseBustersWorker") as worker, self.assertRaises(FileExistsError):
                    RUN.run_benchmark(args)
                worker.assert_not_called()
                self.assertEqual(dest.readlink(), Path("missing-competitor-output"))
                self.assertEqual(list(args.out_dir.iterdir()), [dest])

    def test_competing_final_paths_are_never_clobbered_or_cleaned(self):
        for name in ("summary.json", "runs.jsonl.xz"):
            for symlink in (False, True):
                with self.subTest(name=name, symlink=symlink), tempfile.TemporaryDirectory() as tmp:
                    args = self._prepared_args(tmp, self._targets(1), [42])
                    args.out_dir.mkdir()
                    unrelated = args.out_dir / "keep.txt"
                    unrelated.write_bytes(b"unrelated output")
                    link = RUN.os.link

                    def compete(source, dest):
                        if dest.name == name:
                            if symlink:
                                dest.symlink_to("missing-competitor-output")
                            else:
                                dest.write_bytes(b"competitor output")
                        link(source, dest)

                    with mock.patch.object(RUN.os, "link", compete), self.assertRaises(FileExistsError):
                        RUN.run_benchmark(args)
                    dest = args.out_dir / name
                    if symlink:
                        self.assertEqual(dest.readlink(), Path("missing-competitor-output"))
                    else:
                        self.assertEqual(dest.read_bytes(), b"competitor output")
                    self.assertEqual(unrelated.read_bytes(), b"unrelated output")
                    self.assertFalse(any(p.is_dir() for p in args.out_dir.iterdir()))

    def test_second_publication_failure_or_interrupt_keeps_only_complete_records(self):
        for failure in (OSError("synthetic second-file failure"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as tmp:
                args = self._prepared_args(tmp, self._targets(1), [42])
                link = RUN.os.link

                def fail_summary(source, dest):
                    if dest.name == "summary.json":
                        raise failure
                    link(source, dest)

                with mock.patch.object(RUN.os, "link", fail_summary), self.assertRaises(type(failure)):
                    RUN.run_benchmark(args)
                self.assertEqual([p.name for p in args.out_dir.iterdir()], ["runs.jsonl.xz"])
                self.assertEqual(len(self._records(args)), 1)

    def _records(self, args):
        with RUN.lzma.open(args.out_dir / "runs.jsonl.xz", "rt") as stream:
            return [json.loads(line) for line in stream]

    @contextlib.contextmanager
    def _measured_geometry(self):
        with mock.patch.object(RUN, "_load_target_geometry", self._fake_geometry), \
                mock.patch.object(RUN.rep, "rdkit_symmetry_permutations",
                                  return_value=([(0,)], RUN.MEASURED_SYMMETRY_METHOD)):
            yield

    def _write_dock_result(self, cmd, **kwargs):
        run_dir = Path(cmd[cmd.index("--out-dir") + 1])
        run_dir.mkdir()
        (run_dir / "poses.pdbqt").write_text("synthetic poses")
        (run_dir / "manifest.json").write_text(self._dock_run_payload(cuda=False))
        return mock.Mock(returncode=0)

    def _evaluate_with_helper(self, poses, template, heavy, reference, perms, graph, worker, sdf, **kwargs):
        worker.bust(poses, graph, sdf)
        return {"symmetry_method": RUN.MEASURED_SYMMETRY_METHOD}

    def test_helper_transport_failure_recovers_once_without_repeating_docking(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self._prepared_args(tmp, [self._prepared_target(tmp, "0001_AAA")], [1, 2, 3])
            args.skip_pb, args.pb_python = False, Path("separate-pb-python")
            first, second = mock.Mock(pb_version="1"), mock.Mock(pb_version="1")
            first.bust.side_effect = RUN.PoseBustersTransportError("dead helper")
            with mock.patch.object(RUN, "PoseBustersWorker", side_effect=[first, second]) as factory, \
                    self._measured_geometry(), \
                    mock.patch.object(RUN, "_evaluate_run_result", self._evaluate_with_helper), \
                    mock.patch.object(RUN.subprocess, "run", side_effect=self._write_dock_result) as dock:
                summary = RUN.run_benchmark(args)
            self.assertEqual(factory.call_count, 2)
            self.assertEqual([call.args[0][call.args[0].index("--seed") + 1] for call in dock.call_args_list],
                             ["1", "2", "3"])
            rows = self._records(args)
            self.assertEqual([r["status"] for r in rows], ["eval_failed", "completed", "completed"])
            self.assertEqual(summary["posebusters_helper_restarts"], 1)
            self.assertEqual(summary["aggregates"]["overall"]["n_planned"], 3)
            self.assertTrue(all(not Path(call.args[0][call.args[0].index("--out-dir") + 1]).exists()
                                for call in dock.call_args_list))
            first.close.assert_called_once()
            second.close.assert_called_once()

    def test_unavailable_or_repeatedly_broken_helper_aborts_before_later_docking(self):
        for restart_fails in (False, True):
            with self.subTest(restart_fails=restart_fails), tempfile.TemporaryDirectory() as tmp:
                args = self._prepared_args(tmp, [self._prepared_target(tmp, "0001_AAA")], [1, 2, 3])
                args.skip_pb, args.pb_python = False, Path("separate-pb-python")
                first, second = mock.Mock(pb_version="1"), mock.Mock(pb_version="1")
                first.bust.side_effect = second.bust.side_effect = RUN.PoseBustersTransportError("dead helper")
                replacement = RuntimeError("helper unavailable") if restart_fails else second
                with mock.patch.object(RUN, "PoseBustersWorker", side_effect=[first, replacement]), \
                        self._measured_geometry(), \
                        mock.patch.object(RUN, "_evaluate_run_result", self._evaluate_with_helper), \
                        mock.patch.object(RUN.subprocess, "run", side_effect=self._write_dock_result) as dock, \
                        self.assertRaises(RuntimeError):
                    RUN.run_benchmark(args)
                self.assertEqual(dock.call_count, 1 if restart_fails else 2)
                self.assertEqual(list(args.out_dir.iterdir()), [])
                self.assertTrue(all(not Path(call.args[0][call.args[0].index("--out-dir") + 1]).exists()
                                    for call in dock.call_args_list))

    def test_evaluation_interrupt_reaps_helper_before_attempt_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self._prepared_args(tmp, [self._prepared_target(tmp, "0001_AAA")], [1, 2])
            args.skip_pb, args.pb_python = False, Path("separate-pb-python")
            worker = mock.Mock(pb_version="1")
            attempts = []

            def interrupt(poses, *args, **kwargs):
                attempts.append(poses.parent.parent)
                raise KeyboardInterrupt()

            def close():
                if worker.close.call_count == 1:
                    self.assertTrue(attempts[0].exists())

            worker.close.side_effect = close
            with mock.patch.object(RUN, "PoseBustersWorker", return_value=worker), \
                    self._measured_geometry(), \
                    mock.patch.object(RUN, "_evaluate_run_result", interrupt), \
                    mock.patch.object(RUN.subprocess, "run", side_effect=self._write_dock_result) as dock, \
                    self.assertRaises(KeyboardInterrupt):
                RUN.run_benchmark(args)
            self.assertEqual(dock.call_count, 1)
            self.assertFalse(attempts[0].exists())
            self.assertTrue(worker.close.called)
            self.assertEqual(list(args.out_dir.iterdir()), [])

    def test_attempt_failures_preserve_denominators_budgets_hashes_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = self._prepared_target(tmp, "0001_AAA")
            corrupt = self._prepared_target(tmp, "0002_BBB")
            (Path(corrupt["target_dir"]) / "box.json").write_text("changed after preparation")
            missing = {"target_id": "0003_CCC", "prep_status": "missing_source"}
            args = self._prepared_args(tmp, [good, corrupt, missing], list(range(1, 7)))
            args.exhaustiveness, args.mc_steps, args.local_evals = 8, 30, 128
            attempts = {}
            evaluated = []
            # The seed-like parent name checks that only the issued attempt identity selects seed 6.
            scratch = Path(tmp) / "s6_scratch"
            scratch.mkdir()
            payload = self._dock_run_payload(cuda=False)

            def fake_run(cmd, **kwargs):
                self.assertTrue(all(not p.exists() for p in attempts.values()))
                run_dir = Path(cmd[cmd.index("--out-dir") + 1])
                seed = int(cmd[cmd.index("--seed") + 1])
                self.assertTrue(run_dir.parent.name.startswith(f"0001_AAA_s{seed}_"))
                attempts[seed] = run_dir.parent
                self.assertEqual([cmd[cmd.index(flag) + 1] for flag in
                                  ("--exhaustiveness", "--mc-steps", "--local-evals")], ["8", "30", "128"])
                if seed == 2:
                    raise RUN.subprocess.TimeoutExpired(cmd, kwargs["timeout"])
                if seed == 4:
                    raise OSError(str(Path(tmp) / "private"))
                run_dir.mkdir()
                (run_dir / "poses.pdbqt").write_text("synthetic ranked poses")
                (run_dir / "manifest.json").write_text("[]" if seed == 5 else payload)
                return mock.Mock(returncode=1 if seed == 3 else 0)

            def evaluate(poses, *args, **kwargs):
                seed = next(s for s, attempt in attempts.items() if attempt == poses.parents[1])
                evaluated.append(seed)
                if seed == 6:
                    raise ValueError(str(Path(tmp) / "private-evaluation-input"))
                return {"top1_direct_rmsd": 1.0, "top1_sym_rmsd": 1.0, "top9_sym_rmsd": 1.0,
                        "symmetry_method": RUN.MEASURED_SYMMETRY_METHOD}

            with self._measured_geometry(), \
                    mock.patch.object(RUN, "_evaluate_run_result", evaluate), \
                    mock.patch.object(RUN.subprocess, "run", fake_run), \
                    mock.patch.object(RUN.tempfile, "tempdir", str(scratch)):
                summary = RUN.run_benchmark(args)
            rows = self._records(args)
            self.assertEqual([r["status"] for r in rows[:6]],
                             ["completed", "timeout", "dock_failed", "dock_failed", "eval_failed", "eval_failed"])
            self.assertEqual([r["status"] for r in rows[6:12]], ["input_failed"] * 6)
            self.assertEqual([r["status"] for r in rows[12:]], ["missing_source"] * 6)
            self.assertEqual(rows[0]["run_manifest_sha256"], RUN.hashlib.sha256(payload.encode()).hexdigest())
            self.assertEqual(rows[0]["poses_sha256"], RUN.hashlib.sha256(b"synthetic ranked poses").hexdigest())
            self.assertEqual(len(rows[0]["input_sha256"]), 9)
            self.assertEqual(rows[0]["prepared_sha256"], good["prepared_sha256"])
            self.assertEqual(rows[6]["prepared_sha256"], corrupt["prepared_sha256"])
            self.assertEqual(summary["aggregates"]["overall"]["n_planned"], 18)
            self.assertEqual(summary["aggregates"]["prepared_only"]["n_planned"], 12)
            self.assertEqual(summary["aggregates"]["overall"]["top1_sym_le_2"]["planned"], 18)
            self.assertNotIn(tmp, json.dumps(rows) + json.dumps(summary))
            self.assertEqual(list(attempts), list(range(1, 7)))
            self.assertEqual(evaluated, [1, 6])
            self.assertTrue(all(scratch in p.parents for p in attempts.values()))
            self.assertTrue(all(not p.exists() for p in attempts.values()))

    # Payloads transcribed from the Rust serializers at the base revision:
    # fd-dock-run-v1 from crates/fd-cli/src/manifest.rs (configuration/effort/timing_ms/cuda_execution blocks),
    # fd-ad4-dock-v1 from the manifest format string in crates/fd-cli/src/dock/ad4_search.rs.
    PTX = "ab" * 32

    def _dock_run_payload(self, cuda):
        cuda_block = (
            '{\n    "device_ordinal": 0,\n    "device_name": "GPU",\n    "driver_version": 12080,\n'
            f'    "ptx_sha256": "{self.PTX}",\n    "compute_capability": [8, 9],\n'
            '    "ptx_source": "rust-bundled",\n    "kernel_mapping": "warp-per-chain",\n'
            '    "batches_executed": 1,\n    "grid_upload_ms": 0.100,\n    "grid_kernel_ms": 0.200,\n'
            '    "grid_validate_dtoh_ms": 0.300,\n    "htod_ms": 0.010,\n    "kernel_ms": 4.000,\n'
            '    "dtoh_ms": 0.020\n  }'
        ) if cuda else "null"
        return (
            '{\n  "schema_version": "fd-dock-run-v1",\n  "run_id": "fd-0123456789abcdef",\n'
            '  "status": "completed",\n  "exit_code": 0,\n'
            '  "code_build": {\n    "package_version": "0.1.0",\n    "profile": "release",\n'
            f'    "backend": "{"cuda" if cuda else "cpu"}",\n    "evaluation_mode": "grid"\n  }},\n'
            '  "configuration": {\n    "config_sha256": "00",\n    "seed": 42,\n'
            f'    "backend": "{"cuda" if cuda else "cpu"}",\n'
            + ('    "cuda_kernels": "rust",\n' if cuda else '')
            + f'    "search_execution": "{"resident-mc" if cuda else "host-mc"}",\n'
            '    "search_strategy": "mc"\n  },\n'
            '  "effort": {\n    "chains_requested": 8,\n    "chains_completed": 8,\n'
            '    "mc_proposals_requested": 80,\n    "mc_proposals_completed": 80,\n'
            '    "total_evaluations": 1234,\n    "energy_only_evaluations": 0,\n'
            '    "total_local_solves": 80,\n    "converged_local_solves": 70,\n'
            '    "truncated_local_solves": 10,\n    "failed_local_solves": 0,\n'
            '    "feasible_candidates_observed": 80,\n    "num_modes_requested": 9,\n'
            '    "num_modes_written": 9\n  },\n'
            '  "timing_ms": {\n    "grid_build_ms": 113.249,\n    "search_ms": 654.000,\n'
            '    "write_ms": 0.196,\n    "total_ms": 770.000\n  },\n'
            f'  "cuda_execution": {cuda_block},\n  "poses": []\n}}\n'
        )

    def _ad4_payload(self, cuda):
        cuda_block = (
            '{"execution": "host-mc-device-opt00", "device_ordinal": 0, "device_name": "GPU", '
            '"driver_version": 12080, "compute_capability": [8, 9], "ptx_source": "rust-bundled", '
            f'"ptx_sha256": "{self.PTX}", "grid_source": "native-analytic", "grid_value_count": 10}}'
        ) if cuda else "null"
        return f"""{{
  "schema_version": "fd-ad4-dock-v1", "status": "completed",
  "scoring": "ad4", "energy_unit": "kcal/mol", "score_direction": "lower_is_better",
  "reported_score": "intermolecular_plus_torsional_penalty", "rank_by": "backend_search_objective",
  "backend": "{"cuda" if cuda else "cpu"}", "mode": "grid", "optimizer": "opt00", "search": "single-seed-host-mc",
  "search_precision": "{"fp32" if cuda else "fp64"}", "replay_precision": "fp64", "replay": "cpu-ad4-grid",
  "seed": 7, "chains": 2, "mc_steps": 3, "local_evals": 32, "num_modes": 3,
  "local_iterations": 40, "joint_evaluations": 321, "energy_only_evaluations": 17,
  "undefined_device_solves": 0, "stop_reason": "Completed",
  "timing_ms": {{"prepare": 1.5, "grid_build": 20, "search": 1500, "replay": 0.25, "total": 1522.25}},
  "cuda_execution": {cuda_block},
  "artifacts": []
}}
"""

    def _metrics(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(text, encoding="utf-8")
            return RUN._read_manifest_metrics(path)

    def test_dock_run_v1_manifest_metrics(self):
        cpu = self._metrics(self._dock_run_payload(cuda=False))
        self.assertEqual(cpu, {
            "engine_schema": "fd-dock-run-v1", "search_seconds": 0.654, "ptx_sha256": None,
            "search_execution": "host-mc", "search_label": None, "search_precision": None,
            "total_evaluations": 1234, "joint_evaluations": None, "energy_only_evaluations": 0,
        })
        gpu = self._metrics(self._dock_run_payload(cuda=True))
        self.assertEqual((gpu["search_execution"], gpu["ptx_sha256"], gpu["search_precision"]),
                         ("resident-mc", self.PTX, None))

    def _nvp_payload(self, **over):
        doc = json.loads(self._dock_run_payload(cuda=False))
        doc.update(status="no_valid_pose", exit_code=1)
        doc["effort"].update(feasible_candidates_observed=0, num_modes_written=0)
        doc.update(over)
        return json.dumps(doc)

    def _receipt(self, text, returncode=1):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            if text is not None:
                path.write_text(text, encoding="utf-8")
            return RUN._failure_receipt(path, returncode)

    def test_failure_receipt_valid_no_valid_pose_keeps_status_digest_and_work(self):
        text = self._nvp_payload()
        r = self._receipt(text)
        self.assertEqual((r["engine_receipt"], r["engine_status"], r["engine_exit_code"]),
                         ("valid", "no_valid_pose", 1))
        self.assertEqual(r["run_manifest_sha256"], RUN.hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(r["engine_inconsistency"], [])
        paired = self._metrics(text)
        self.assertEqual({k: r[k] for k in paired}, paired)
        self.assertEqual((r["total_evaluations"], r["search_seconds"]), (1234, 0.654))

    def test_failure_receipt_flags_inconsistent_status_and_exit(self):
        mismatch = self._receipt(self._nvp_payload(exit_code=0), 1)["engine_inconsistency"]
        self.assertEqual(mismatch, ["declared_status_exit_code_mismatch",
                                    "declared_exit_code_differs_from_process_returncode"])
        done = self._receipt(self._dock_run_payload(cuda=False), 0)
        self.assertEqual((done["engine_status"], done["engine_inconsistency"]),
                         ("completed", ["completed_manifest_on_failed_row"]))

    def test_failure_receipt_absent_and_malformed_are_unavailable_never_zero(self):
        bad = {"truncated": "{\"status\": ", "not_object": "[]",
               "unknown_schema": self._nvp_payload(schema_version="other"),
               "unknown_status": self._nvp_payload(status="weird"),
               "list_status": self._nvp_payload(status=[]),
               "object_status": self._nvp_payload(status={}),
               "string_exit": self._nvp_payload(exit_code="1"),
               "negative_evaluations": self._nvp_payload(effort={"total_evaluations": -1}),
               "bad_container": self._nvp_payload(timing_ms=[])}
        cases = {"absent": self._receipt(None)} | {k: self._receipt(v) for k, v in bad.items()}
        for name, r in cases.items():
            self.assertEqual(r["engine_receipt"], "absent" if name == "absent" else "invalid", name)
            unknown = [v for k, v in r.items() if k not in ("engine_receipt", "engine_inconsistency")]
            self.assertEqual(unknown, [None] * len(unknown), name)
            self.assertEqual(r["engine_inconsistency"], [], name)

    DEEP_JSON = "[" * 100_000 + "]" * 100_000

    def _assert_invalid_receipt(self, r):
        self.assertEqual((r["engine_receipt"], r["engine_inconsistency"]), ("invalid", []))
        unknown = [v for k, v in r.items() if k not in ("engine_receipt", "engine_inconsistency")]
        self.assertEqual(unknown, [None] * len(unknown))

    def test_failure_receipt_invalid_limits_unrepresentable_manifest(self):
        huge = int("9" * 400)
        ad4 = json.loads(self._ad4_payload(cuda=False))
        ad4["timing_ms"]["search"] = huge
        # A decoder may refuse this depth or decode it as an array; inject each legal outcome
        # at the parser boundary, then also run the real decoder below.
        refused = mock.Mock(side_effect=RecursionError("injected"))
        with self.assertRaises(RecursionError):
            with mock.patch.object(RUN.json, "loads", refused):
                RUN._manifest_doc(self.DEEP_JSON.encode())
        array = mock.Mock(return_value=[[]])
        with mock.patch.object(RUN.json, "loads", array), \
                self.assertRaisesRegex(ValueError, "not a JSON object"):
            RUN._manifest_doc(self.DEEP_JSON.encode())
        for decoder in (refused, array):
            with mock.patch.object(RUN.json, "loads", decoder):
                self._assert_invalid_receipt(self._receipt(self.DEEP_JSON))
            self.assertEqual(decoder.call_args_list, [mock.call(self.DEEP_JSON)] * 2)
        for name, text in (("dock_run_timing", self._nvp_payload(timing_ms={"search_ms": huge})),
                           ("ad4_timing", json.dumps(ad4)),
                           ("deep_nesting", self.DEEP_JSON)):
            with self.subTest(name):
                self._assert_invalid_receipt(self._receipt(text))

    def test_failure_receipt_invalid_limits_stat_error(self):
        with mock.patch.object(Path, "is_file", side_effect=PermissionError("denied")):
            self._assert_invalid_receipt(RUN._failure_receipt(Path("manifest.json"), 1))

    def test_failure_receipt_invalid_limits_unexpected_errors_propagate(self):
        for exc in (RuntimeError, KeyboardInterrupt):
            for method in ("is_file", "read_bytes"):
                with self.subTest(exc=exc.__name__, method=method), \
                        mock.patch.object(Path, "is_file", return_value=True), \
                        mock.patch.object(Path, method, side_effect=exc), self.assertRaises(exc):
                    RUN._failure_receipt(Path("manifest.json"), 1)

    def test_failure_receipt_invalid_limits_keep_rows_and_denominator(self):
        secret = "MOLECULE-DEPENDENT-OUTPUT"
        with tempfile.TemporaryDirectory() as tmp:
            manifests = {"0001_BIG": self._nvp_payload(timing_ms={"search_ms": int("9" * 400)}),
                         "0002_DEEP": self.DEEP_JSON, "0003_STAT": self._nvp_payload(),
                         "0004_NON": None}
            targets = [self._prepared_target(tmp, tid) for tid in manifests]
            args = self._prepared_args(tmp, targets, [1])
            real_is_file = Path.is_file

            def fake_run(cmd, **kwargs):
                run_dir = Path(cmd[cmd.index("--out-dir") + 1])
                text = manifests[Path(cmd[cmd.index("--receptor") + 1]).parent.name]
                run_dir.mkdir()
                if text is not None:
                    (run_dir / "manifest.json").write_text(text)
                return mock.Mock(returncode=1, stdout=secret, stderr=secret)

            def is_file(path):
                if (path.name, path.parent.name) == ("manifest.json", "dock") \
                        and path.parent.parent.name.startswith("0003_STAT_"):
                    raise PermissionError(secret)
                return real_is_file(path)

            with self._measured_geometry(), \
                    mock.patch.object(Path, "is_file", is_file), \
                    mock.patch.object(RUN.subprocess, "run", fake_run):
                summary = RUN.run_benchmark(args)
            rows = {r["target_id"]: r for r in self._records(args)}
        self.assertEqual({t: (r["status"], r["engine_receipt"]) for t, r in rows.items()},
                         {t: ("dock_failed", "absent" if t == "0004_NON" else "invalid") for t in manifests})
        for r in rows.values():
            self.assertIsNone(r["total_evaluations"])
            self.assertIsNone(r["search_seconds"])
        self.assertNotIn(secret, json.dumps(rows))
        overall = summary["aggregates"]["overall"]
        self.assertEqual((overall["n_planned"], overall["n_completed"], overall["n_failed"]), (4, 0, 4))

    def test_failure_receipt_keeps_ad4_work_on_nonzero_exit(self):
        r = self._receipt(self._ad4_payload(cuda=False), 1)
        self.assertEqual((r["engine_receipt"], r["engine_status"], r["engine_exit_code"]),
                         ("valid", "completed", None))
        self.assertEqual((r["total_evaluations"], r["joint_evaluations"], r["energy_only_evaluations"]),
                         (None, 321, 17))
        self.assertEqual(r["engine_inconsistency"], ["completed_manifest_on_failed_row"])

    def test_failure_receipt_uses_one_byte_snapshot(self):
        first, second = self._nvp_payload(), self._nvp_payload(status="completed", exit_code=0)
        reads = iter([first.encode(), second.encode()])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(first, encoding="utf-8")
            with mock.patch.object(Path, "read_bytes", side_effect=lambda self: next(reads), autospec=True) as rb, \
                    mock.patch.object(Path, "read_text", side_effect=AssertionError("second read")), \
                    mock.patch.object(Path, "open", side_effect=AssertionError("second open")):
                r = RUN._failure_receipt(path, 1)
        self.assertEqual(rb.call_count, 1)
        self.assertEqual((r["engine_receipt"], r["engine_status"], r["engine_inconsistency"]),
                         ("valid", "no_valid_pose", []))
        self.assertEqual(r["run_manifest_sha256"], RUN.hashlib.sha256(first.encode()).hexdigest())
        self.assertEqual(r["total_evaluations"], 1234)

    def test_run_benchmark_failure_rows_keep_receipts_and_denominator(self):
        secret = "MOLECULE-DEPENDENT-OUTPUT"
        with tempfile.TemporaryDirectory() as tmp:
            kinds = {"0001_NVP": 1, "0002_NON": 3, "0003_BAD": 1, "0004_OK": 0}
            targets = [self._prepared_target(tmp, tid) for tid in kinds]
            args = self._prepared_args(tmp, targets, [1])

            def fake_run(cmd, **kwargs):
                run_dir = Path(cmd[cmd.index("--out-dir") + 1])
                kind = Path(cmd[cmd.index("--receptor") + 1]).parent.name
                run_dir.mkdir()
                if kind == "0001_NVP":
                    (run_dir / "manifest.json").write_text(self._nvp_payload())
                elif kind == "0003_BAD":
                    (run_dir / "manifest.json").write_text("{")
                elif kind == "0004_OK":
                    (run_dir / "poses.pdbqt").write_text("synthetic poses")
                    (run_dir / "manifest.json").write_text(self._dock_run_payload(cuda=False))
                return mock.Mock(returncode=kinds[kind], stdout=secret, stderr=secret)

            def evaluate(*a, **k):
                return {"top1_direct_rmsd": 1.0, "top1_sym_rmsd": 1.0, "top9_sym_rmsd": 1.0,
                        "symmetry_method": RUN.MEASURED_SYMMETRY_METHOD}

            with self._measured_geometry(), \
                    mock.patch.object(RUN, "_evaluate_run_result", evaluate), \
                    mock.patch.object(RUN.subprocess, "run", fake_run):
                summary = RUN.run_benchmark(args)
            rows = {r["target_id"]: r for r in self._records(args)}
        self.assertEqual([rows[t]["status"] for t in kinds], ["dock_failed"] * 3 + ["completed"])
        nvp = rows["0001_NVP"]
        self.assertEqual((nvp["engine_status"], nvp["total_evaluations"], nvp["exit_code"]), ("no_valid_pose", 1234, 1))
        self.assertEqual(rows["0002_NON"]["engine_receipt"], "absent")
        self.assertEqual(rows["0003_BAD"]["engine_receipt"], "invalid")
        for tid in ("0002_NON", "0003_BAD"):
            self.assertIsNone(rows[tid]["total_evaluations"])
            self.assertIsNone(rows[tid]["engine_status"])
        self.assertNotIn("engine_receipt", rows["0004_OK"])
        self.assertNotIn(secret, json.dumps(rows))
        overall = summary["aggregates"]["overall"]
        self.assertEqual((overall["n_planned"], overall["n_completed"], overall["n_failed"]), (4, 1, 3))

    def test_ad4_manifest_metrics_keep_joint_and_energy_only_distinct(self):
        cpu = self._metrics(self._ad4_payload(cuda=False))
        self.assertEqual(cpu, {
            "engine_schema": "fd-ad4-dock-v1", "search_seconds": 1.5, "ptx_sha256": None,
            "search_execution": None, "search_label": "single-seed-host-mc", "search_precision": "fp64",
            "total_evaluations": None, "joint_evaluations": 321, "energy_only_evaluations": 17,
        })
        gpu = self._metrics(self._ad4_payload(cuda=True))
        self.assertEqual((gpu["search_execution"], gpu["ptx_sha256"], gpu["search_precision"]),
                         ("host-mc-device-opt00", self.PTX, "fp32"))

    def test_transcribed_payload_keys_still_appear_in_serializer_sources(self):
        # The hand-transcribed payloads must fail loudly if a serializer renames a key the reader uses.
        root = Path(__file__).resolve().parents[2] / "crates/fd-cli/src"
        dock_run = (root / "manifest.rs").read_text().split('#[cfg(test)]', 1)[0]
        fields = set(re.findall(r'\.json_field\(\s*\d+,\s*"(\w+)"', dock_run))
        fields.update(re.findall(r'\\"(\w+)\\":', dock_run))
        ad4 = (root / "dock/ad4_search.rs").read_text()
        self.assertIn('pub const RUN_MANIFEST_SCHEMA: &str = "fd-dock-run-v1";', dock_run)
        for key in ("configuration", "search_execution", "effort", "total_evaluations",
                    "energy_only_evaluations", "timing_ms", "search_ms", "cuda_execution", "ptx_sha256"):
            self.assertIn(key, fields)
        self.assertNotIn('search_precision', fields)
        for fragment in ('"schema_version": "fd-ad4-dock-v1"', '"search": "single-seed-host-mc"',
                         '"search_precision": "{precision}"', '"joint_evaluations": {joint}',
                         '"energy_only_evaluations": {replay_evals}', '"search": {search_ms}',
                         '"cuda_execution": {cuda_execution}', '"execution": "host-mc-device-opt00"',
                         '"ptx_sha256": {}'):
            self.assertIn(fragment, ad4, fragment)
        self.assertNotIn('"total_evaluations"', ad4)

    def test_unrecognized_or_malformed_manifest_is_not_guessed(self):
        flat = json.dumps({"timing_ms": {"search_ms": 5}, "execution": "x", "ptx_sha256": "y",
                           "evaluations": 3})
        bad_count = self._ad4_payload(cuda=False).replace('"joint_evaluations": 321', '"joint_evaluations": 1.5')
        bad_time = self._dock_run_payload(cuda=False).replace('"search_ms": 654.000', '"search_ms": true')
        negative_time = self._dock_run_payload(cuda=False).replace('"search_ms": 654.000', '"search_ms": -1')
        bad_container = json.dumps({"schema_version": RUN.DOCK_RUN_SCHEMA, "timing_ms": []})
        for text in (flat, "[1]", bad_count, bad_time, negative_time, bad_container):
            with self.assertRaises(ValueError):
                self._metrics(text)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            RUN._read_manifest_metrics(Path(tmp) / "manifest.json")

    def _ad4_cli_flags(self):
        source = (Path(__file__).resolve().parents[2] / "crates/fd-cli/src/dock/ad4_search.rs").read_text()
        flags = set()
        for name in ("VALUED", "SWITCHES"):
            body = re.search(rf"const {name}: &\[&str\] = &\[(.*?)\];", source, re.S).group(1)
            flags.update(re.findall(r'"(--[a-z-]+)"', body))
        return flags

    def test_resident_mc_policy_and_command_assembly(self):
        ad4_flags = self._ad4_cli_flags()
        self.assertIn("--box-json", ad4_flags)
        self.assertNotIn("--resident-mc", ad4_flags)
        cases = {
            ("cpu", "vina"): (False, "cpu-backend"),
            ("cuda", "vina"): (True, "requested"),
            ("cpu", "ad4"): (False, "cpu-backend"),
            ("cuda", "ad4"): (False, "unsupported-by-ad4-dock"),
        }
        for (backend, scoring), (resolved, reason) in cases.items():
            policy = RUN._resolve_resident_mc(backend, scoring, True)
            self.assertEqual((policy["requested"], policy["resolved"], policy["reason"]), (True, resolved, reason))
            with tempfile.TemporaryDirectory() as tmp:
                args = self._prepared_args(tmp, [], [1], backend, scoring, True)
            args.exhaustiveness, args.mc_steps, args.local_evals = 8, 3, 32
            cmd = RUN.build_dock_command(args, Path("t"), Path("r"), 7, policy["resolved"])
            self.assertEqual(cmd[cmd.index("--backend") + 1], backend)
            self.assertEqual("--resident-mc" in cmd, resolved)
            if scoring == "ad4":
                self.assertLessEqual({a for a in cmd if a.startswith("--")}, ad4_flags)
        self.assertEqual(RUN._resolve_resident_mc("cuda", "vina", False)["reason"], "not-requested")

    def test_ad4_cuda_run_omits_resident_mc_and_records_policy_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            targets = [self._prepared_target(tmp, "0001_AAA")]
            args = self._prepared_args(tmp, targets, [1], backend="cuda", scoring="ad4", resident_mc=True)
            payload = self._ad4_payload(cuda=True)
            cmds = []

            def fake_run(cmd, **kw):
                cmds.append(cmd)
                run_dir = Path(cmd[cmd.index("--out-dir") + 1])
                run_dir.mkdir(parents=True)
                (run_dir / "poses.pdbqt").write_text("", encoding="utf-8")
                (run_dir / "manifest.json").write_text(payload, encoding="utf-8")
                return mock.Mock(returncode=0, stderr="", stdout="")

            with mock.patch.object(RUN, "_load_target_geometry", self._fake_geometry), \
                    mock.patch.object(RUN.rep, "rdkit_symmetry_permutations",
                                      lambda *a: ([(0,)], RUN.MEASURED_SYMMETRY_METHOD)), \
                    mock.patch.object(RUN, "_evaluate_run_result", lambda *a, **k: {}), \
                    mock.patch.object(RUN.subprocess, "run", fake_run):
                summary = RUN.run_benchmark(args)
            self.assertEqual(len(cmds), 1)
            self.assertNotIn("--resident-mc", cmds[0])
            self.assertIs(summary["resident_mc"], False)
            self.assertEqual(summary["resident_mc_policy"]["reason"], "unsupported-by-ad4-dock")
            row = json.loads(RUN.lzma.open(Path(tmp) / "out" / "runs.jsonl.xz", "rt").readline())
            self.assertEqual((row["status"], row["resident_mc"], row["engine_schema"], row["joint_evaluations"],
                              row["energy_only_evaluations"], row["search_seconds"], row["ptx_sha256"]),
                             ("completed", False, "fd-ad4-dock-v1", 321, 17, 1.5, self.PTX))

    def _fixture_pose(self, tmp):
        """3ptb fixture ligand as a one-pose PDBQT; the reference swaps two heavy atoms."""
        fixture = Path(__file__).resolve().parents[2] / "fixtures/pdb_complexes/3ptb/ligand.pdbqt"
        poses = Path(tmp) / "poses.pdbqt"
        shutil.copyfile(fixture, poses)
        template = RUN.ce.parse_poses(poses)[0][0]
        heavy = sorted(s for s, (ident, _) in template.items() if ident[1] not in ("H", "HD"))
        reference = {s: template[s][1] for s in heavy}
        a, b = heavy[0], heavy[-1]
        reference[a], reference[b] = reference[b], reference[a]
        swap = list(range(len(heavy)))
        swap[0], swap[-1] = swap[-1], swap[0]
        return poses, template, heavy, reference, [tuple(range(len(heavy))), tuple(swap)]

    def test_direct_only_symmetry_fallback_is_unavailable_not_success(self):
        class PB:
            def bust(self, *a):
                return [{"pb_valid": True, "pb_failed_checks": []}]

        with tempfile.TemporaryDirectory() as tmp:
            poses, template, heavy, reference, perms = self._fixture_pose(tmp)
            sym = RUN._evaluate_run_result(poses, template, heavy, reference, perms, {}, PB(),
                                           Path(tmp) / "p.sdf", symmetry_method=RUN.MEASURED_SYMMETRY_METHOD)
            direct_only = RUN._evaluate_run_result(poses, template, heavy, reference, perms[:1], {}, PB(),
                                                   Path(tmp) / "p.sdf", symmetry_method="unavailable_direct_only")
        self.assertEqual(sym["top1_sym_rmsd"], 0.0)
        self.assertGreater(sym["top1_direct_rmsd"], 0.0)
        self.assertIs(sym["top9_joint"], True)
        self.assertEqual(direct_only["symmetry_method"], "unavailable_direct_only")
        self.assertEqual(direct_only["top1_direct_rmsd"], sym["top1_direct_rmsd"])
        self.assertEqual((direct_only["top1_sym_rmsd"], direct_only["top9_sym_rmsd"], direct_only["top9_joint"]),
                         (None, None, None))
        self.assertIs(direct_only["top1_pb_valid"], True)

        common = {"status": "completed", "top1_pb_failed_checks": []}
        rows = [
            {**common, "target_id": "A", "symmetry_method": RUN.MEASURED_SYMMETRY_METHOD, "top1_sym_rmsd": 1.0,
             "top9_sym_rmsd": 1.0, "top1_direct_rmsd": 1.0, "top1_pb_valid": True, "top9_joint": True,
             "search_seconds": 0.5},
            # Even a numeric symmetry value must not count when the recorded method is a fallback.
            {**common, "target_id": "B", "symmetry_method": "unavailable_direct_only", "top1_sym_rmsd": 1.0,
             "top9_sym_rmsd": None, "top1_direct_rmsd": 1.0, "top1_pb_valid": True, "top9_joint": None},
            {"target_id": "C", "status": "prep_failed"},
        ]
        overall = RUN.summarize_records(rows, expected_pb=True)
        self.assertEqual(overall["n_planned"], 3)
        self.assertEqual(overall["top1_direct_le_2"]["hits"], 2)
        for key in ("top1_sym_le_2", "top9_sym_le_2", "top1_joint", "top9_joint"):
            self.assertEqual((overall[key]["hits"], overall[key]["planned"], overall[key]["unavailable"]),
                             (1, 3, 1), key)
        self.assertEqual(overall["top1_pb_valid"]["unavailable"], 0)
        self.assertNotIn("unavailable", overall["top1_direct_le_2"])
        self.assertEqual(overall["symmetry_methods"],
                         {RUN.MEASURED_SYMMETRY_METHOD: 1, "unavailable_direct_only": 1})
        self.assertEqual((overall["search_timed"], overall["search_unavailable"]), (1, 1))

    def test_pb_missing_or_nonbinary_checks_fail_closed_and_positions_are_sorted(self):
        class Frame:
            columns = ["sanity", "clash", "rmsd_≤_2å"]

            def iterrows(self):
                return iter([
                    (("pose.sdf", "", 1), {"sanity": True, "clash": True, "rmsd_≤_2å": False}),
                    (("pose.sdf", "", 0), {"sanity": float("nan"), "clash": "False", "rmsd_≤_2å": True}),
                ])

        class PB:
            config = {"modules": [
                {"function": "rdkit_sanity", "chosen_binary_test_output": ["sanity", "clash", "missing"]},
                {"function": "rmsd", "chosen_binary_test_output": ["r"],
                 "rename_outputs": {"r": "RMSD ≤ 2Å"}},
            ]}

            def bust(self, *_args):
                return Frame()

        rows = RUN._evaluate_pb_df(PB(), Path("pred"), Path("ref"), Path("rec"))
        self.assertFalse(rows[0]["pb_valid"])
        self.assertEqual(rows[0]["pb_failed_checks"], ["clash", "missing", "sanity"])
        self.assertTrue(rows[0]["pb_rmsd_le_2"])
        self.assertFalse(rows[1]["pb_valid"])
        self.assertEqual(rows[1]["pb_missing_checks"], ["missing"])
        PB.config["modules"][0]["chosen_binary_test_output"].remove("missing")
        rows = RUN._evaluate_pb_df(PB(), Path("pred"), Path("ref"), Path("rec"))
        self.assertTrue(rows[1]["pb_valid"])
        self.assertFalse(rows[1]["pb_rmsd_le_2"])

    def test_pb_binary_values_are_strict(self):
        for value in (None, float("nan"), float("inf"), "", "true", 2):
            self.assertIsNone(RUN._binary_check(value))
        self.assertTrue(RUN._binary_check(True))
        self.assertFalse(RUN._binary_check(False))
        self.assertTrue(RUN._binary_check(1))
        self.assertFalse(RUN._binary_check(0))

    def test_pb_duplicate_columns_and_invalid_pose_positions_are_rejected(self):
        pb = mock.Mock(config={"modules": [
            {"function": "sanity", "chosen_binary_test_output": ["sanity"]},
            {"function": "rmsd", "chosen_binary_test_output": ["rmsd"]},
        ]})
        for columns, positions in ((["sanity", "sanity"], [0]), (["sanity"], [0, 0]),
                                   (["sanity"], [-1]), (["sanity"], [1]),
                                   (["sanity"], [True]), (["sanity"], [None])):
            frame = mock.Mock(columns=columns)
            frame.iterrows.return_value = [(("pred", "", p), {"sanity": True}) for p in positions]
            pb.bust.return_value = frame
            with self.subTest(positions=positions, columns=columns), self.assertRaises(ValueError):
                RUN._evaluate_pb_df(pb, Path("pred"), Path("ref"), Path("rec"))

    def test_pb_cardinality_is_strict_even_without_symmetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            poses, template, heavy, reference, perms = self._fixture_pose(tmp)
            for rows in ([], [{"pb_valid": True}] * 2):
                worker = mock.Mock()
                worker.bust.return_value = rows
                with self.assertRaisesRegex(ValueError, "row count"):
                    RUN._evaluate_run_result(poses, template, heavy, reference, perms, {}, worker,
                                             Path(tmp) / "p.sdf", symmetry_method="unavailable_direct_only")

    def test_top9_joint_requires_both_checks_on_the_same_pose(self):
        worker = mock.Mock()
        worker.bust.return_value = [
            {"pb_valid": False, "pb_failed_checks": ["clash"]},
            {"pb_valid": True, "pb_failed_checks": []},
        ]
        poses = [({1: (("C1", "C"), xyz)}, -1.0) for xyz in ((0, 0, 0), (5, 0, 0))]
        with mock.patch.object(RUN.rep, "evaluate_pdbqt_poses", return_value={"top1_sym_rmsd": 0.0}), \
                mock.patch.object(RUN.ce, "parse_poses", return_value=poses):
            result = RUN._evaluate_run_result(Path("poses"), {}, [1], {1: (0, 0, 0)}, [(0,)], {}, worker, Path("pred"))
        self.assertFalse(result["top9_joint"])
        self.assertFalse(result["top1_pb_valid"])
        self.assertEqual(len(result["pb_pose_checks"]), 2)

    def test_load_target_geometry_independent_conformer_with_graph_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "ligand.pdbqt").write_text(
                "ROOT\nATOM      1  C1  UNL     1       0.000   0.000   0.000  0.00  0.00     0.000 C \n"
                "ATOM      2  O2  UNL     1       1.000   0.000   0.000  0.00  0.00     0.000 OA\nENDROOT\nTORSDOF 0\n",
                encoding="ascii",
            )
            ref_path = tdir / "crystal_ligand_heavy.json"
            map_path = tdir / "ligand_graph_map.json"
            rows = [{"serial": 1, "atom_name": "C1", "element": "C",
                     "coords": [10.0, 20.0, 30.0], "ref_atom_idx": 0},
                    {"serial": 2, "atom_name": "O2", "element": "O",
                     "coords": [11.0, 20.0, 30.0], "ref_atom_idx": 1}]
            graph = {"heavy_serial_to_ref_atom_idx": {"1": 0, "2": 1},
                     "ref_heavy_count": 2, "ref_sdf": str(tdir / "ref.sdf")}
            ref_path.write_text(json.dumps(rows))
            map_path.write_text(json.dumps(graph))
            self.assertEqual(RUN._load_target_geometry(tdir)[2][1], (10., 20., 30.))
            def verified():
                return RUN._load_target_geometry(tdir, verify_reference_graph=True)

            atoms = [mock.Mock(), mock.Mock()]
            for idx, (atom, symbol, number) in enumerate(zip(atoms, ("C", "O"), (6, 8))):
                atom.GetIdx.return_value = idx
                atom.GetSymbol.return_value = symbol
                atom.GetAtomicNum.return_value = number
            mol = mock.Mock()
            mol.GetAtoms.return_value = atoms
            mol.GetAtomWithIdx.side_effect = atoms.__getitem__
            mol.GetNumConformers.return_value = 1
            bond = mock.Mock()
            bond.GetBeginAtomIdx.return_value = 0
            bond.GetEndAtomIdx.return_value = 1
            mol.GetBonds.return_value = [bond]
            (tdir / "ligand.fdmol").write_text("bond 1 2 single\n")
            mol.GetConformer.return_value.GetAtomPosition.side_effect = [
                (10.0, 20.0, 30.0), (11.0, 20.0, 30.0)].__getitem__
            chem = mock.Mock()
            chem.MolFromMolFile.return_value = mol
            with mock.patch.dict(sys.modules, {"rdkit": mock.Mock(Chem=chem)}):
                template, heavy, reference, gmap = verified()
                self.assertEqual(heavy, [1, 2])
                self.assertEqual(reference[1], (10.0, 20.0, 30.0))
                self.assertEqual(template[1][1], (0.0, 0.0, 0.0))
                self.assertEqual(gmap, graph)
                (tdir / "ligand.fdmol").write_text("")
                with self.assertRaisesRegex(ValueError, "connectivity differs"):
                    verified()
                (tdir / "ligand.fdmol").write_text("bond 1 2 single\n")

                for invalid in (rows[::-1], [rows[0], rows[0]], rows[:1],
                                [{**rows[0], "element": "N"}, rows[1]],
                                [{**rows[0], "coords": [float("nan"), 0, 0]}, rows[1]],
                                [{**rows[0], "ref_atom_idx": 1}, rows[1]]):
                    with self.subTest(rows=invalid):
                        ref_path.write_text(json.dumps(invalid))
                        with self.assertRaises(ValueError):
                            verified()
                ref_path.write_text(json.dumps(rows))
                map_path.write_text(json.dumps({**graph, "heavy_serial_to_ref_atom_idx": {"1": 1, "2": 0}}))
                with self.assertRaisesRegex(ValueError, "bijection"):
                    verified()
                map_path.write_text(json.dumps(graph))
                ref_path.write_text(json.dumps([{**rows[0], "coords": [99, 20, 30]}, rows[1]]))
                with self.assertRaisesRegex(ValueError, "coordinates differ from crystal SDF"):
                    verified()

            map_path.write_text(json.dumps(graph))
            ref_path.write_text(json.dumps([{**rows[0], "coords": [0, 0, 0]},
                                            {**rows[1], "coords": [1, 0, 0]}]))
            self.assertEqual(RUN._load_target_geometry(tdir)[1], [1, 2])


class TestPoseBustersWorkerStartup(unittest.TestCase):
    def test_venv_symlink_is_kept_and_not_treated_as_current_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "venv-python"
            link.symlink_to(Path(sys.executable).resolve())
            self.assertEqual(RUN._lexical_abspath(link), link)
            self.assertNotEqual(RUN._lexical_abspath(link), RUN._lexical_abspath(Path(sys.executable).resolve()))
            seen = {}

            class FakeProc:
                stdin = io.StringIO()
                stdout = io.StringIO('{"posebusters_version": "9.9"}\n')
                stderr = io.StringIO()

            def fake_popen(cmd, **kwargs):
                seen["cmd"] = cmd
                return FakeProc()

            with mock.patch.object(RUN.subprocess, "Popen", fake_popen), \
                    mock.patch.object(RUN.PoseBustersWorker, "_readline", lambda _: '{"posebusters_version": "9.9"}'), \
                    mock.patch.object(RUN.sys, "executable", str(Path(tmp) / "other")):
                worker = RUN.PoseBustersWorker(link)
            self.assertEqual(seen["cmd"][0], str(link))
            self.assertEqual(worker.pb_version, "9.9")

    def test_failed_hello_raises_and_cleans_worker(self):
        killed = []

        class DeadProc:
            stdin = io.StringIO()
            stdout = io.StringIO("")
            stderr = io.StringIO("ModuleNotFoundError: posebusters")

            def kill(self):
                killed.append(True)

            def wait(self, timeout=None):
                return -9

        with mock.patch.object(RUN.subprocess, "Popen", lambda *a, **k: DeadProc()), \
                mock.patch.object(RUN.PoseBustersWorker, "_readline", side_effect=RuntimeError("worker closed pipe")):
            with self.assertRaisesRegex(RuntimeError, "closed pipe"):
                RUN.PoseBustersWorker(Path("/nonexistent/venv/bin/python"))
        self.assertEqual(killed, [True])

    def test_helper_startup_timeout_kills_and_closes_pipes(self):
        read_fd, write_fd = RUN.os.pipe()
        with RUN.os.fdopen(read_fd, "rb") as reader, RUN.os.fdopen(write_fd, "wb"):
            proc = mock.Mock(stdin=io.StringIO(), stdout=reader, stderr=None)
            with mock.patch.object(RUN.subprocess, "Popen", return_value=proc), \
                    self.assertRaises(TimeoutError):
                RUN.PoseBustersWorker(Path("different-python"), timeout_s=0.01)
            proc.kill.assert_called_once()
            proc.wait.assert_called_once_with(timeout=5)
            self.assertTrue(reader.closed)
            self.assertTrue(proc.stdin.closed)

    def test_close_kills_a_worker_that_ignores_eof(self):
        worker = RUN.PoseBustersWorker(None)
        proc = mock.Mock(stdin=io.StringIO(), stdout=io.StringIO(), stderr=None)
        proc.wait.side_effect = [RUN.subprocess.TimeoutExpired("worker", 10), -9]
        worker.proc = proc
        worker.close()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_args_list, [mock.call(timeout=10), mock.call(timeout=5)])
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertIsNone(worker.proc)

    def test_dead_requested_worker_never_becomes_a_skipped_evaluation(self):
        worker = RUN.PoseBustersWorker(None)
        worker.enabled = True
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            worker.bust(Path("poses"), {}, Path("pred"))

    def test_write_flush_and_response_faults_kill_reap_and_reset_transport(self):
        faults = ("write", "flush", "timeout", "eof", "malformed", "oversize", "schema", "interrupt")
        for fault in faults:
            with self.subTest(fault=fault):
                worker = RUN.PoseBustersWorker(None)
                worker.enabled = True
                worker._response_buffer = b"stale bytes from failed response"
                proc = mock.Mock(stdin=mock.Mock(), stdout=io.StringIO(), stderr=None)
                worker.proc = proc
                response = mock.Mock(return_value='{"ok": true, "rows": []}')
                if fault in ("write", "flush"):
                    getattr(proc.stdin, fault).side_effect = BrokenPipeError("synthetic dead pipe")
                elif fault in ("timeout", "eof", "oversize", "interrupt"):
                    response.side_effect = {"timeout": TimeoutError(), "eof": RuntimeError("EOF"),
                                            "oversize": ValueError("oversize"),
                                            "interrupt": KeyboardInterrupt()}[fault]
                else:
                    response.return_value = "not json" if fault == "malformed" else '{"ok": "yes"}'
                expected = KeyboardInterrupt if fault == "interrupt" else RUN.PoseBustersTransportError
                with mock.patch.object(worker, "_readline", response), self.assertRaises(expected):
                    worker.bust(Path("poses"), {}, Path("pred"))
                proc.kill.assert_called_once()
                proc.wait.assert_called_once_with(timeout=5)
                proc.stdin.close.assert_called_once()
                self.assertTrue(proc.stdout.closed)
                self.assertIsNone(worker.proc)
                self.assertEqual(worker._response_buffer, b"")

    def test_response_timeout_is_contained_and_child_reaped(self):
        read_fd, write_fd = RUN.os.pipe()
        with RUN.os.fdopen(read_fd, "rb") as reader, RUN.os.fdopen(write_fd, "wb"):
            worker = RUN.PoseBustersWorker(None, timeout_s=0.01)
            proc = mock.Mock(stdin=io.StringIO(), stdout=reader, stderr=None)
            worker.enabled, worker.proc = True, proc
            with self.assertRaises(RUN.PoseBustersTransportError) as error:
                worker.bust(Path("poses"), {}, Path("pred"))
            self.assertIsInstance(error.exception.__cause__, TimeoutError)
            proc.kill.assert_called_once()
            proc.wait.assert_called_once_with(timeout=5)
            self.assertTrue(reader.closed)
            self.assertIsNone(worker.proc)

    def test_response_size_bound_is_enforced_and_child_reaped(self):
        worker = RUN.PoseBustersWorker(None)
        proc = mock.Mock(stdin=io.StringIO(), stdout=mock.Mock(), stderr=None)
        worker.enabled, worker.proc = True, proc
        selector = mock.MagicMock()
        selector.__enter__.return_value.select.return_value = [object()]
        with mock.patch.object(RUN.selectors, "DefaultSelector", return_value=selector), \
                mock.patch.object(RUN.os, "read", return_value=b"x" * (4 * 1024 * 1024 + 1)), \
                self.assertRaises(RUN.PoseBustersTransportError) as error:
            worker.bust(Path("poses"), {}, Path("pred"))
        self.assertIsInstance(error.exception.__cause__, ValueError)
        self.assertIn("4 MiB", str(error.exception.__cause__))
        proc.kill.assert_called_once()
        proc.wait.assert_called_once_with(timeout=5)
        self.assertIsNone(worker.proc)

    def test_close_failure_or_interruption_still_kills_and_reaps(self):
        for where in ("stdin", "wait"):
            for failure in (OSError("close failed"), KeyboardInterrupt()):
                with self.subTest(where=where, failure=type(failure).__name__):
                    worker = RUN.PoseBustersWorker(None)
                    proc = mock.Mock(stdin=mock.Mock(), stdout=io.StringIO(), stderr=None)
                    worker.proc = proc
                    if where == "stdin":
                        proc.stdin.close.side_effect = [failure, None]
                    else:
                        proc.wait.side_effect = [failure, -9]
                    if isinstance(failure, KeyboardInterrupt):
                        with self.assertRaises(KeyboardInterrupt):
                            worker.close()
                    else:
                        worker.close()
                    proc.kill.assert_called_once()
                    self.assertEqual(proc.wait.call_args, mock.call(timeout=5))
                    self.assertTrue(proc.stdout.closed)
                    self.assertIsNone(worker.proc)


if __name__ == "__main__":
    unittest.main()
