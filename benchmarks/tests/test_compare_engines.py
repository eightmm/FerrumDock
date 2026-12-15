"""Dependency-free tests of the benchmark's mapping and metric gate."""
import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "compare_engines", Path(__file__).resolve().parents[1] / "compare_engines.py"
)
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def atom(serial, name, x, kind="C"):
    return (f"ATOM  {serial:5d} {name:4s} LIG A   1    "
            f"{x:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{0.:6.2f}    {0.:6.3f} {kind}")


class Metrics(unittest.TestCase):
    def test_reference_frame_and_explicit_permutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poses.pdbqt"
            path.write_text("MODEL 1\n" + atom(1, "A", 2.) + "\n" + atom(2, "B", 0.) + "\nENDMDL\n")
            template = {1: (("A", "C"), (0., 0., 0.)), 2: (("B", "C"), (2., 0., 0.))}
            reference = {i: value[1] for i, value in template.items()}
            values = BENCH.evaluate_poses(path, template, [1, 2], reference, [(1, 2), (2, 1)], True)
            self.assertTrue(math.isclose(values["top1_direct"], 2.))
            self.assertEqual(values["top1_graph_diagnostic"], 0.)
            path.write_text(atom(1, "WRNG", 0.) + "\n" + atom(2, "B", 2.) + "\n")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                BENCH.evaluate_poses(path, template, [1, 2], reference, [(1, 2)], True)

    def test_duplicate_serial_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poses.pdbqt"
            path.write_text(atom(1, "A", 0.) + "\n" + atom(1, "A", 1.) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                BENCH.parse_poses(path)


class PairedSearch(unittest.TestCase):
    BASE = ["--ferrumdock", "fd", "--out", "runs"]
    PAIR = BASE + ["--fd-steric-comparison-cap", "101"]

    def test_same_cap_and_original_optimizer_arguments(self):
        paths = {"ligand_manifest": "l", "receptor_manifest": "r", "box": "box"}

        def args(engine, cfg):
            argv, pose = BENCH.commands(engine, "fd", paths, {}, Path("out"), 42, cfg)
            self.assertEqual(pose, Path("out/dock/poses.pdbqt"))
            return dict(zip(argv[2::2], argv[3::2], strict=True))

        legacy = BENCH.parse_args(self.BASE)
        self.assertEqual(legacy.optimizers, ["opt00", "opt01"])
        # Older comparator scripts supply a namespace without the new field.
        del legacy.fd_steric_comparison_cap
        old = args("fd-opt01", legacy)
        self.assertEqual([old[k] for k in ("--backend", "--optimizer", "--exhaustiveness", "--mc-steps")],
                         ["cuda", "opt01", "8", "16"])
        self.assertNotIn("--search-evaluation-budget", old)
        cfg = BENCH.parse_args(self.PAIR)
        baseline = args("fd-opt00", cfg)
        experiment = args(BENCH.COOPERATIVE_ENGINE, cfg)
        self.assertEqual(baseline.pop("--mc-steps"), "7")
        self.assertEqual(experiment.pop("--policy-preset"), "steric-cooperative-v1")
        self.assertEqual(experiment, baseline)
        self.assertEqual([baseline[k] for k in ("--backend", "--optimizer", "--cpu-threads",
                                               "--exhaustiveness", "--search-evaluation-budget")],
                         ["cpu", "opt00", "1", "16", "101"])
        for flag, value in (("--fd-backend", "cuda"), ("--fd-chains", "8"), ("--optimizers", "opt01"),
                            ("--fd-steps", "1"), ("--fd-steric-comparison-cap", "36"), ("--gnina", "other")):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                BENCH.parse_args(self.PAIR + [flag, value])

    def test_verify_policy_and_actual_charges_including_unused_work(self):
        cfg = BENCH.parse_args(self.PAIR)
        config = dict(seed=42, backend="cpu", optimizer="opt00", cpu_threads=1, exhaustiveness=16,
                      search_evaluation_budget=101, mc_steps_per_chain=7, local_max_evaluations=128,
                      num_modes=9, search_strategy="mc-chains@1")
        data = dict(schema_version="fd-dock-run-v1", status="completed", configuration=config,
                    objective={"scoring_profile": "vina"}, effort={"total_evaluations": 98},
                    timing_ms={"grid_build_ms": 1, "search_ms": 2.25, "write_ms": 0, "total_ms": 4})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dock").mkdir()

            def work(engine):
                (root / "dock/manifest.json").write_text(json.dumps(data))
                return BENCH.paired_work(root, engine, 42, cfg)

            self.assertEqual(work("fd-opt00")["effort"]["total_evaluations"], 98)
            with self.assertRaisesRegex(ValueError, "configuration"):
                work(BENCH.COOPERATIVE_ENGINE)
            config["search_strategy"] = BENCH.COOPERATIVE
            with self.assertRaisesRegex(ValueError, "receipt"):
                work(BENCH.COOPERATIVE_ENGINE)
            data["steric_cooperative"] = dict(
                policy=BENCH.COOPERATIVE, ranking_lambda=1.0, evaluation_cap=101, joint_evaluations=98,
                unused_evaluations=3, initialization_evaluations=16, mutation_evaluations=65,
                fresh_restart_evaluations=2, checkpoint_promotion_evaluations=7, terminal_promotion_evaluations=8)
            self.assertEqual(work(BENCH.COOPERATIVE_ENGINE)["steric_cooperative"]["unused_evaluations"], 3)
            for key, value in (("timing_ms", None), ("timing_ms", {}),
                               ("timing_ms", dict(data["timing_ms"], search_ms=True)),
                               ("timing_ms", dict(data["timing_ms"], total_ms=-1)),
                               ("effort", dict(data["effort"], other=[math.inf])),
                               ("steric_cooperative", dict(data["steric_cooperative"], extra=math.nan))):
                original, data[key] = data[key], value
                with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                    work(BENCH.COOPERATIVE_ENGINE)
                data[key] = original
            config["search_strategy"] = "mc-chains@1"
            with self.assertRaisesRegex(ValueError, "unexpected cooperative receipt"):
                work("fd-opt00")
            config["search_strategy"] = BENCH.COOPERATIVE
            for key, value in (("unused_evaluations", 0), ("ranking_lambda", 0.8),
                               ("ranking_lambda", True), ("joint_evaluations", 98.0),
                               ("terminal_promotion_evaluations", 7), ("mutation_evaluations", None)):
                receipt = data["steric_cooperative"]
                original, receipt[key] = receipt[key], value
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "receipt"):
                    work(BENCH.COOPERATIVE_ENGINE)
                receipt[key] = original
            data["effort"]["total_evaluations"] = 102
            with self.assertRaisesRegex(ValueError, "out-of-budget"):
                work(BENCH.COOPERATIVE_ENGINE)

    def test_terminal_no_valid_pose_keeps_work_as_failed_attempt(self):
        cfg = BENCH.parse_args(self.PAIR)
        timing = {"grid_build_ms": 1, "search_ms": 2, "write_ms": 0, "total_ms": 3.0}
        config = dict(seed=42, backend="cpu", optimizer="opt00", cpu_threads=1, exhaustiveness=16,
                      search_evaluation_budget=101, mc_steps_per_chain=7, local_max_evaluations=128,
                      num_modes=9, search_strategy="mc-chains@1")
        receipt = dict(
            policy=BENCH.COOPERATIVE, ranking_lambda=1, evaluation_cap=101, joint_evaluations=40,
            unused_evaluations=61, initialization_evaluations=16, mutation_evaluations=20,
            fresh_restart_evaluations=0, checkpoint_promotion_evaluations=2, terminal_promotion_evaluations=2)
        paths = {"ligand_manifest": "l", "receptor_manifest": "r", "box": "box"}

        def run(engine, code=1, **changes):
            data = dict(schema_version="fd-dock-run-v1", status="no_valid_pose",
                        configuration=dict(config), objective={"scoring_profile": "vina"},
                        effort={"total_evaluations": 40, "num_modes_written": 0}, poses=[],
                        timing_ms=timing)
            data.update(changes)
            if engine == BENCH.COOPERATIVE_ENGINE:
                data["configuration"]["search_strategy"] = BENCH.COOPERATIVE
                data["steric_cooperative"] = dict(receipt)
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "run"

                def fake(argv, **kwargs):
                    (out / "dock").mkdir()
                    raw = json.dumps(data).replace('"overflow"', '1e500')
                    (out / "dock/manifest.json").write_text(raw)
                    return mock.Mock(returncode=code)

                with mock.patch.object(BENCH.subprocess, "run", fake):
                    return BENCH.run_one(engine, "fd", paths, {}, None, None, None, None, True, out, 42, cfg)

        for engine in ("fd-opt00", BENCH.COOPERATIVE_ENGINE):
            with self.subTest(engine=engine):
                row = run(engine)
                self.assertEqual((row["status"], row["exit_code"], row["error"]),
                                 ("failed", 1, "nonzero process exit"))
                self.assertEqual(row["effort"]["total_evaluations"], 40)
                self.assertEqual(row["timing_ms"], timing)
                self.assertEqual(len(row["manifest_sha256"]), 64)
                self.assertEqual(row["steric_cooperative"] is not None, engine == BENCH.COOPERATIVE_ENGINE)
                self.assertNotIn("metrics", row)
        for label, code, changes in (
                ("completed status", 1, {"status": "completed"}),
                ("modes written", 1, {"effort": {"total_evaluations": 40, "num_modes_written": 1}}),
                ("poses present", 1, {"poses": [{}]}),
                ("nonfinite timing", 1, {"timing_ms": dict(timing, total_ms=math.inf)}),
                ("overflow in metadata", 0, {"status": "completed",
                                             "effort": {"total_evaluations": 40, "other": "overflow"}}),
                ("over budget", 1, {"effort": {"total_evaluations": 102, "num_modes_written": 0}}),
                ("other exit", 2, {}), ("zero exit", 0, {}), ("stale configuration", 1, {"configuration": {}})):
            with self.subTest(label=label):
                row = run("fd-opt00", code, **changes)
                self.assertEqual(row["status"], "failed")
                self.assertNotIn("effort", row)
                self.assertNotIn("metrics", row)
                self.assertEqual(row["exit_code"], code)
                json.dumps(row, allow_nan=False)


class LoadCase(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[2] / "fixtures" / "pdb_complexes"

    def test_default_fixtures_load(self):
        for name in ("3ptb", "1stp", "1hsg", "10gs"):
            with self.subTest(name=name):
                BENCH.load_case(self.ROOT / name)

    def test_element_mismatch_rejected(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "case"
            shutil.copytree(self.ROOT / "3ptb", case)
            path = case / "crystal_ligand_heavy.json"
            ref = json.loads(path.read_text())
            ref[0]["element"] = "FE"
            path.write_text(json.dumps(ref))
            with self.assertRaisesRegex(ValueError, "element"):
                BENCH.load_case(case)

    def test_ad_type_mapping(self):
        self.assertEqual(BENCH.ad_type_element("OA"), "O")
        self.assertEqual(BENCH.ad_type_element("Cl"), "CL")
        self.assertEqual(BENCH.ad_type_element("Si"), "SI")
        self.assertEqual(BENCH.ad_type_element("At"), "AT")
        self.assertEqual(BENCH.ad_type_element("NA"), "N")
        for bad in ("Na", "cl", "XX"):
            self.assertIsNone(BENCH.ad_type_element(bad))


if __name__ == "__main__":
    unittest.main()
