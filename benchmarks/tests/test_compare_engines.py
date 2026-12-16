"""Dependency-free tests of the benchmark's mapping and metric gate."""
import contextlib
import importlib.util
import io
import json
import math
import sys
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

    def test_resident_pair_pins_device_grid_and_charges(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            BENCH.parse_args(self.PAIR + ["--fd-serial-promotion"])
        for argv in (self.PAIR, self.BASE + ["--fd-backend", "cuda"],
                     self.PAIR + ["--fd-backend", "cuda", "--fd-steric-comparison-cap", "4294967295"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                BENCH.parse_args(argv + ["--fd-device-ordinal", "1"])
        cfg = BENCH.parse_args(self.PAIR + ["--fd-backend", "cuda", "--fd-device-ordinal", "1"])
        paths = {"ligand_manifest": "l", "receptor_manifest": "r", "box": "box"}
        for policy in ("fd-opt00", BENCH.COOPERATIVE_ENGINE):
            args, _ = BENCH.commands(policy, "fd", paths, {}, Path("out"), 42, cfg)
            self.assertNotIn("--cpu-threads", args)
            self.assertEqual(args[args.index("--device-ordinal") + 1], "1")
            self.assertEqual("--resident-mc" in args, policy == "fd-opt00")
            self.assertEqual("--policy-preset" in args, policy == BENCH.COOPERATIVE_ENGINE)
            self.assertEqual("--benchmark-steric-control" in args, policy == "fd-opt00")
        serial = BENCH.parse_args(self.PAIR + ["--fd-backend", "cuda", "--fd-device-ordinal", "1",
                                              "--fd-serial-promotion"])
        args, _ = BENCH.commands(BENCH.COOPERATIVE_ENGINE, "fd", paths, {}, Path("out"), 42, serial)
        self.assertIn("--benchmark-steric-control", args)
        device = dict(device_ordinal=1, ptx_source="rust-bundled", ptx_sha256="a" * 64,
                      batches_executed=4, device_name="GPU A", driver_version=13000,
                      compute_capability=[8, 9])
        objective = dict(grid_projection="search-box-v1", grid_spacing_angstrom=0.375)
        epochs = dict(interval_launches=2, interval_dtoh_bytes=256, observation_bytes_included=64,
                      hard_solve_batches=2, checkpoint_htod_bytes=16, checkpoint_copies=1, interval_htod_bytes=64,
                      exploration_device_evaluations=81, device_payload_bytes=4096)
        receipt = dict(resident_epochs=epochs, initialization_evaluations=16, mutation_evaluations=65,
                       fresh_restarts_attempted=0, checkpoint_promotions_attempted=2,
                       terminal_promotions_attempted=1)
        data = dict(cuda_execution=device, objective=objective, steric_cooperative=receipt)
        self.assertEqual(BENCH.check_gpu_pair(data, cfg, True), device)
        with self.assertRaises(ValueError):
            BENCH.check_gpu_pair(data, serial, True)
        with self.assertRaises(ValueError):
            BENCH.check_gpu_pair(data, cfg, False)
        scalar = dict(data, objective=dict(objective, steric_control="serial-promotion"))
        with self.assertRaisesRegex(ValueError, "batching"):
            BENCH.check_gpu_pair(scalar, serial, True)
        scalar["steric_cooperative"] = dict(receipt, checkpoint_promotions_attempted=1)
        self.assertEqual(BENCH.check_gpu_pair(scalar, serial, True), device)
        independent = dict(cuda_execution=device, objective=dict(objective, steric_control="projected-mc"))
        self.assertEqual(BENCH.check_gpu_pair(independent, cfg, False), device)
        for bad in (0, True, None):
            with self.subTest(batches=bad), self.assertRaises(ValueError):
                BENCH.check_gpu_pair(dict(independent, cuda_execution=dict(device, batches_executed=bad)),
                                     cfg, False)
        for mapping, key, bad in (
                (device, "device_name", " "), (device, "compute_capability", [True, 0]),
                (device, "driver_version", 0), (device, "batches_executed", 0),
                (device, "device_ordinal", 0), (device, "device_ordinal", True),
                (device, "ptx_source", "cpu"), (device, "ptx_sha256", "X" * 64),
                (objective, "grid_projection", None), (objective, "grid_spacing_angstrom", 0.5),
                (epochs, "hard_solve_batches", 3), (epochs, "checkpoint_copies", 0),
                (receipt, "fresh_restarts_attempted", True), (receipt, "terminal_promotions_attempted", 31),
                (epochs, "observation_bytes_included", 257), (epochs, "interval_launches", 0),
                (epochs, "exploration_device_evaluations", 80), (epochs, "device_payload_bytes", True)):
            with self.subTest(key=key, bad=bad):
                previous, mapping[key] = mapping[key], bad
                with self.assertRaises(ValueError):
                    BENCH.check_gpu_pair(data, cfg, True)
                mapping[key] = previous
        expected = BENCH.check_panel_device(independent, None)
        self.assertEqual(BENCH.check_panel_device({}, expected), expected)
        for key, value in (("device_name", "GPU B"), ("driver_version", 13001),
                           ("compute_capability", [9, 0]), ("ptx_sha256", "b" * 64),
                           ("batches_executed", 7)):
            row = dict(status="completed", cuda_execution=dict(device, **{key: value}))
            self.assertEqual(BENCH.check_panel_device(row, expected), expected)
            if key == "batches_executed":
                self.assertEqual(row["status"], "completed")
            else:
                self.assertEqual(row["status"], "failed")
                self.assertIn("changed", row["receipt_error"])
                self.assertEqual(row["cuda_execution"][key], value)

    def test_cuda_pair_checks_both_caps_before_starting(self):
        argv = self.BASE + ["--fd-backend", "cuda", "--fd-device-ordinal", "0"]
        # 15 * 286331153 is exactly u32::MAX. One additional step exceeds it.
        for local in (128, 286331153):
            limit = ((2**32 - 1) // local - 4) * 16
            flags = argv + ["--fd-local-evals", str(local), "--fd-steric-comparison-cap"]
            cfg = BENCH.parse_args(flags + [str(limit)])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                BENCH.parse_args(flags + [str(limit + 1)])
        del cfg.fd_device_ordinal
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(BENCH.subprocess, "run") as run:
            row = BENCH.run_one("fd-opt00", "fd", {}, {}, {}, [], {}, [], False,
                                Path(tmp) / "missing", 42, cfg)
            run.assert_not_called()
            self.assertEqual(row["status"], "failed")
            self.assertIn("device ordinal", row["error"])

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


class CudaBudgetPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(BENCH.__file__).parent / "results/steric_cuda_controls_2026-12-16/sweep.py"
        spec = importlib.util.spec_from_file_location("sweep", src)
        cls.sweep = importlib.util.module_from_spec(spec)
        with mock.patch("sys.path", list(sys.path)):
            spec.loader.exec_module(cls.sweep)

    def test_ten_cells_and_two_seeds_only_on_development_split(self):
        run = self.sweep
        cases = run.pilot()
        self.assertEqual(set(cases), {"10gs", "1c83", "1tlp", "1xjd", "2p98", "3ckz", "3f8y", "5auz"})
        self.assertTrue(all(spec["split"] == "dev" for spec in cases.values()))
        self.assertEqual(len(set(run.CELLS)), 10)
        for index in range(len(cases)):
            self.assertEqual(run.order(index, 42), run.order(index, 43)[::-1])
            self.assertCountEqual(run.order(index, 42), run.CELLS)
        launches = [run.order(i, seed) for i in range(len(cases)) for seed in run.SEEDS]
        for position in (0, -1):
            self.assertEqual({sequence[position] for sequence in launches}, set(run.CELLS))
        for mode, cap in run.CELLS:
            cfg = run.config("dummy", "out", 1, mode, cap)
            self.assertEqual(cfg.fd_steps * cfg.fd_chains, cap)
            self.assertEqual((cfg.modes, cfg.fd_backend, cfg.fd_local_evals), (50, "cuda", 128))
            self.assertEqual(getattr(cfg, "fd_serial_promotion", False), mode == "serial")

    def test_rejects_nonfinite_geometry_and_checks_the_first_device(self):
        sw = self.sweep
        selected = dict(name="selected", ordinal=1, driver_version=13000,
                        compute_capability=[8, 9], uuid="test-only")
        execution = dict(device_name="selected", driver_version=13000,
                         compute_capability=[8, 9], ptx_sha256="a" * 64)
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "results"
            example = Path(root) / "dock"
            example.mkdir()
            raw = example / "manifest.json"
            raw.write_text('{"pose_geometry": {"max": 1e999}}')
            record = dict(artifact_dir=root, manifest_sha256=sw.ce.digest(raw))
            case = ({}, {}, [], [], {})
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                sw.validate_output(record, case, "unused", 50)
            incorrect = dict(execution, device_name="substitute")
            runs = [dict(status="completed", cuda_execution=device)
                    for device in (incorrect, execution)]
            with mock.patch.object(sw, "pilot", return_value={"target": {}}), \
                 mock.patch.object(sw, "load_inputs", return_value=case), \
                 mock.patch.object(sw, "physical_devices", return_value=[selected]) as inventory, \
                 mock.patch.object(sw, "CELLS", [("mc", 32768)]), \
                 mock.patch.object(sw.ce, "run_one", side_effect=runs):
                before = sw.os.sched_getaffinity(0)
                sw.collect(sys.executable, root, 1, dest)
                self.assertEqual(sw.os.sched_getaffinity(0), before)
                self.assertEqual(json.loads((dest / "plan.json").read_text())["cpu_affinity"], [min(before)])
            self.assertEqual(inventory.call_args_list, [mock.call(1, first_ordinal=1, details=True)] * 2)
            self.assertEqual(json.loads((dest / "plan.json").read_text())["device"], selected)
            lines = (dest / "attempts.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(row)["status"] for row in lines], ["failed", "completed"])

    def test_grid_time_and_launch_order_keep_first_process(self):
        sw = self.sweep
        example = {"fixture": {}}
        measurements = dict(grid_upload_ms=0.25, grid_kernel_ms=1, grid_validate_dtoh_ms=0.5)
        row = dict(status="completed", timing_ms=dict(grid_build_ms=11), cuda_execution=measurements)
        rows = [dict(row, target=t, seed=s, mode=m, cap=c) for t, s, m, c in sw.launches(example)]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(sw, "pilot", return_value=example), \
             mock.patch.object(sw, "compare", return_value={}) as compare, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "attempts.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(sw.summarize(Path(tmp)), 0)
            first = json.loads((Path(tmp) / "summary.json").read_text())["first_launch"]
            self.assertEqual(first["grid_unattributed_ms"], 9.25)
            self.assertEqual(compare.call_args.args[0][sw.CELLS[0]][0], rows[0])
            compare.return_value = {"comparison_blocked": "failed receipt"}
            self.assertEqual(sw.summarize(Path(tmp)), 3)
            path.write_text(json.dumps(rows[1]) + "\n")
            with self.assertRaisesRegex(ValueError, "launch order"):
                sw.summarize(Path(tmp))
        for bad in (math.inf, -1, True, None):
            measurements["grid_kernel_ms"] = bad
            with self.assertRaisesRegex(ValueError, "grid times"):
                sw.grid_times(row)

    def test_failed_or_changed_pairs_do_not_qualify_for_time_matching(self):
        sw = self.sweep

        def attempt(mode, cap, seed):
            hit = mode != "mc" and seed == 42
            pose = dict(rank=1, direct_rmsd_angstrom=1.9 if hit else 2.1)
            return dict(target="fixture", seed=seed, cap=cap, mode=mode, status="completed",
                        metrics=dict(poses=[pose], top1_direct=pose["direct_rmsd_angstrom"],
                                     best_direct=pose["direct_rmsd_angstrom"]),
                        process_wall_seconds=cap / (32768 if mode == "mc" else 16384),
                        outputs={"poses": "same"}, effort={"total_evaluations": cap - 1},
                        timing_ms=dict(search_ms=1, grid_build_ms=3), geometry=dict(poses_valid=1),
                        cuda_execution=dict(grid_upload_ms=0.25, grid_kernel_ms=1,
                                            grid_validate_dtoh_ms=0.5),
                        diversity=dict(representatives=1),
                        steric_cooperative=dict(joint_evaluations=cap - 1,
                                                checkpoint_promotions_attempted=2, terminal_promotions_attempted=2,
                                                fresh_restarts_attempted=2,
                                                resident_epochs=dict(hard_solve_batches=4 if mode == "batch" else 6)))

        example = {"fixture": {"ligand": {"heavy_atoms": 20, "torsion_stratum": "0-2"}}}
        with mock.patch.object(sw, "pilot", return_value=example):
            cells = {(mode, cap): [attempt(mode, cap, s) for s in sw.SEEDS]
                     for mode, cap in sw.CELLS}
            report = sw.compare(cells)
            self.assertEqual(report["cells"]["mc-32768"]["grid_unattributed_ms"], 1.25)
            self.assertEqual(report["attempts_with_grouped_promotion"][32768], len(sw.SEEDS))
            for row in cells["batch", 32768]:
                row["steric_cooperative"]["resident_epochs"]["hard_solve_batches"] = 6
            scalar = sw.compare(cells)
            self.assertIn("no observed grouping", scalar["comparison_blocked"])
            self.assertNotIn("pareto_top1_wall", scalar)
            cells["batch", 32768][0]["steric_cooperative"]["resident_epochs"]["hard_solve_batches"] = 4
            self.assertEqual(sw.compare(cells)["attempts_with_grouped_promotion"][32768], 1)
            nearest = report["nearest_mc_for_batch_32768"]
            self.assertEqual(nearest["cap"], 65536)
            self.assertEqual(nearest["paired_top1"]["target_wtl"], [1, 0, 0])
            self.assertEqual(report["primary"]["delta_pp"], 50)
            self.assertEqual(report["cells"]["batch-32768"]["missing"], 98)
            self.assertEqual(sw.summarize_arm(cells["batch", 32768], modes=9)["missing"], 16)
            for row in cells["batch", 32768] + cells["serial", 32768]:
                row["process_wall_seconds"] = 2.5
            self.assertIsNone(sw.compare(cells)["nearest_mc_for_batch_32768"]["paired_top1"])
            cells["serial", 32768][0]["outputs"]["poses"] = "changed"
            self.assertIn("comparison_blocked", sw.compare(cells))
            cells["serial", 32768][0]["outputs"]["poses"] = "same"
            cells["batch", 32768][0]["status"] = "failed"
            blocked = sw.compare(cells)
            self.assertEqual(blocked["primary"]["delta_pp"], 0)
            stratum = blocked["cells"]["batch-32768"]["strata"]["atoms:20-29"]
            self.assertEqual(stratum, {"attempts": 2, "top1": 0, "top9": 0})
            self.assertNotIn("nearest_mc_for_batch_32768", blocked)
            cells["batch", 32768].pop()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                sw.compare(cells)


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
