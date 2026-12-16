"""CPU checks for the physical screening report.

No GPU results are measured. Synthetic records exist only in temporary directories.
"""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import types
import unittest
from unittest import mock

path = Path(__file__).resolve().parents[1] / "screen_scaling.py"
spec = importlib.util.spec_from_file_location("screen_scaling", path)
scaling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scaling)


# Written out here so that a counter dropped from the runner's own list is noticed.
EFFORT = dict(chains_requested=8, chains_completed=8, mc_proposals_requested=128,
              mc_proposals_completed=128, total_evaluations=9, energy_only_evaluations=0,
              total_local_solves=136, converged_local_solves=130, truncated_local_solves=6,
              failed_local_solves=0, feasible_candidates_observed=136, num_modes_requested=9,
              num_modes_written=1)


def emit_screen(root, planned, devices, run_device, ptx="hash", configuration=None, **accounting):
    """Write synthetic native-shaped screen output for the runner's auditor."""
    rows = []
    for case, device in zip(planned, devices):
        tid = case["task_id"]
        rows.append(dict(task_id=tid, seed=case["seed"], device_ordinal=device, status="completed",
                         total_evaluations=9, modes_written=1, best_reported_score=-3.5,
                         evaluations_complete=True))
        target = root / "tasks" / tid
        target.mkdir(parents=True, exist_ok=True)
        for name in scaling.ARTIFACTS:
            (target / name).write_text(tid)
        scaling.write_json(target / "manifest.json", {
            "status": "completed", "pose_geometry": {"poses_valid": 1},
            "cuda_execution": {"device_ordinal": device if run_device is Ellipsis else run_device,
                               "ptx_sha256": ptx},
            "effort": EFFORT,
            "configuration": {"config_sha256": tid, "backend": "cuda", "seed": case["seed"],
                              "search_execution": "resident-mc", "exhaustiveness": 8,
                              "mc_steps_per_chain": 16, "local_max_evaluations": 128},
            "artifacts": [dict(path=name, sha256=scaling.digest(target / name))
                          for name in scaling.ARTIFACTS],
        })
    totals = dict(completed=len(planned), failed=0, cancelled=0,
                  pipeline_drained=True, credits_released=True)
    totals.update(accounting)
    batch = {"accounting": totals, "tasks": rows}
    if configuration is not None:
        batch["configuration"] = configuration
    scaling.write_json(root / "batch_manifest.json", batch)


def as_cpu(row, run):
    """Turn one synthetic CUDA task into the CPU shape."""
    row.update(device_ordinal=None, total_ms=0.0)
    run["configuration"].update(backend="cpu", search_execution="host-mc")
    run["cuda_execution"] = None


class Qualification(unittest.TestCase):
    def test_strong_and_weak_share_the_same_task_identities(self):
        cases = scaling.tasks(16)
        self.assertEqual(scaling.tasks(8), cases[:8])
        self.assertEqual(len({case["task_id"] for case in cases}), 16)
        self.assertEqual(len({(case["ligand"], case["seed"]) for case in cases}), 16)

    def test_scientific_changes_fail_even_if_throughput_is_higher(self):
        with self.assertRaisesRegex(ValueError, "a differs.*effort"):
            scaling.compare({"a": {"effort": 11}}, {"a": {"effort": 10}})

    def test_selected_cuda_identity_does_not_probe_other_ordinals(self):
        def assign(ptr, value):
            ptr._obj.value = value
            return 0

        with mock.patch.object(scaling.ctypes, "CDLL") as library:
            driver = library.return_value
            driver.cuInit.return_value = driver.cuDeviceGetUuid.return_value = 0
            driver.cuDeviceGetCount.side_effect = lambda p: assign(p, 3)
            driver.cuDriverGetVersion.side_effect = lambda p: assign(p, 13000)
            driver.cuDeviceGet.side_effect = assign
            driver.cuDeviceGetAttribute.side_effect = lambda p, k, d: assign(p, {75: 8, 76: 9}[k])
            driver.cuDeviceGetPCIBusId.return_value = driver.cuDeviceGetName.return_value = 0
            for ordinal in (-1, 3):
                with self.assertRaisesRegex(ValueError, "CUDA exposes"):
                    scaling.physical_devices(1, first_ordinal=ordinal)
            result, = scaling.physical_devices(1, first_ordinal=2, details=True)
            driver.cuDeviceGet.assert_called_once_with(mock.ANY, 2)
            self.assertEqual((result["ordinal"], result["driver_version"],
                              result["compute_capability"]), (2, 13000, [8, 9]))
            self.assertEqual(set(scaling.physical_devices(1)[0]), {"ordinal", "name", "uuid", "pci_bus"})
            driver.cuDriverGetVersion.assert_called_once()
            driver.cuDeviceGetAttribute.side_effect = None
            driver.cuDeviceGetAttribute.return_value = 1
            with self.assertRaisesRegex(ValueError, "cuDeviceGetAttribute"):
                scaling.physical_devices(1, details=True)

    def test_missing_duplicate_and_unused_devices_fail(self):
        planned = scaling.tasks(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for case in planned:
                tid = case["task_id"]
                rows.append(dict(task_id=tid, seed=case["seed"], device_ordinal=0,
                                 status="completed", total_evaluations=9, modes_written=1,
                                 best_reported_score=-3.5))
                target = root / "tasks" / tid
                target.mkdir(parents=True)
                for name in scaling.ARTIFACTS:
                    (target / name).write_text(tid)
                scaling.write_json(target / "manifest.json", {
                    "status": "completed", "pose_geometry": {"poses_valid": 1},
                    "cuda_execution": {"device_ordinal": 0, "ptx_sha256": "hash"},
                    "effort": {"total_evaluations": 9},
                    "configuration": {"config_sha256": tid, "backend": "cuda", "seed": case["seed"]},
                })
            accounting = dict(completed=2, failed=0, cancelled=0,
                              pipeline_drained=True, credits_released=True)
            def emit(task_rows):
                scaling.write_json(root / "batch_manifest.json",
                                   {"accounting": accounting, "tasks": task_rows})
            emit(rows)
            with self.assertRaisesRegex(ValueError, "did no completed work"):
                scaling.audit(root, planned, 2, "hash")
            sig, loads = scaling.audit(root, planned, 1, "hash")
            self.assertEqual(loads, [2])
            self.assertEqual(len(sig), 2)
            for invalid in [[rows[0], rows[0]], [rows[0]]]:
                emit(invalid)
                with self.assertRaisesRegex(ValueError, "task results"):
                    scaling.audit(root, planned, 1, "hash")

    def test_non_integer_ordinals_and_unmeasured_accounting_fail(self):
        planned = scaling.tasks(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for row_device, run_device in [(False, 0), (0.0, 0), (0, False), (0, 0.0),
                                           ("0", 0), (None, None)]:
                emit_screen(root, planned, [row_device] * 2, run_device)
                with self.subTest(row=row_device, run=run_device):
                    with self.assertRaisesRegex(ValueError, "provenance"):
                        scaling.audit(root, planned, 1, "hash")
            for key, value in [("failed", None), ("cancelled", False), ("completed", 2.0),
                               ("pipeline_drained", 1)]:
                emit_screen(root, planned, [0, 0], 0, **{key: value})
                with self.subTest(key=key):
                    with self.assertRaisesRegex(ValueError, "accounting"):
                        scaling.audit(root, planned, 1, "hash")

    def test_planned_ids_are_unique_and_results_match_the_planned_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duplicate = scaling.tasks(1) * 2
            emit_screen(root, duplicate, [0, 0], 0)
            with self.assertRaisesRegex(ValueError, "planned task IDs"):
                scaling.audit(root, duplicate, 1, "hash")
            with self.assertRaisesRegex(ValueError, "planned task IDs"):
                scaling.audit_cpu(root, duplicate)
            for reported, planned in [(4, 2), (2, 4)]:
                emit_screen(root, scaling.tasks(reported), [0] * reported, 0, completed=planned)
                with self.assertRaisesRegex(ValueError, "task results"):
                    scaling.audit(root, scaling.tasks(planned), 1, "hash")

    def test_integer_identities_are_not_coerced(self):
        planned = [dict(scaling.tasks(1)[0], seed=1)]
        for backend in ("cuda", "cpu"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                emit_screen(root, planned, [0], 0)
                run_path = root / "tasks" / planned[0]["task_id"] / "manifest.json"
                batch, run = scaling.read_json(root / "batch_manifest.json"), scaling.read_json(run_path)
                row, totals = batch["tasks"][0], batch["accounting"]
                totals["tasks_total"] = 1
                batch["configuration"] = dict(backend=backend, devices=int(backend == "cuda"))
                # Work of 1 lets JSON true pass a plain equality check, as 1.0 always does.
                row["total_evaluations"] = run["effort"]["total_evaluations"] = 1
                if backend == "cpu":
                    as_cpu(row, run)

                def audit():
                    scaling.write_json(root / "batch_manifest.json", batch)
                    scaling.write_json(run_path, run)
                    if backend == "cpu":
                        return scaling.audit_cpu(root, planned)
                    return scaling.audit(root, planned, 1, "hash")

                audit()
                evaluations = [(row, "total_evaluations"), (run["effort"], "total_evaluations")]
                for fields, others, error in [
                        ([(totals, "tasks_total")], [0, 2], "accounting"),
                        ([(batch["configuration"], "devices")], [2], "devices"),
                        ([(row, "seed")], [2], "provenance"),
                        ([(run["configuration"], "seed")], [2], "provenance"),
                        (evaluations[:1], [2], "provenance"),
                        (evaluations[1:], [2], "provenance"),
                        (evaluations, [], "provenance"),
                        ([(row, "modes_written")], [0], "provenance")]:
                    record, key = fields[0]
                    valid = record[key]
                    for value in [bool(valid), float(valid), str(valid), None, *others]:
                        for record, key in fields:
                            record[key] = value
                        with self.subTest(backend=backend, key=key, places=len(fields), value=value), \
                                self.assertRaisesRegex(ValueError, error):
                            audit()
                    for record, key in fields:
                        record[key] = valid
                audit()

    def test_unfinished_effort_and_invalid_telemetry_fail(self):
        planned = scaling.tasks(1)
        nonfinite = [float("nan"), float("inf"), float("-inf"), 10 ** 400]
        for backend in ("cuda", "cpu"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                emit_screen(root, planned, [0], 0, tasks_total=1,
                            configuration=dict(backend=backend, devices=int(backend == "cuda")))
                batch_path = root / "batch_manifest.json"
                run_path = root / "tasks" / planned[0]["task_id"] / "manifest.json"
                batch, run = scaling.read_json(batch_path), scaling.read_json(run_path)
                row, effort, geometry = batch["tasks"][0], run["effort"], run["pose_geometry"]
                effort.update(converged_local_solves=None, truncated_local_solves=None,
                              failed_local_solves=0)
                geometry.update(validator="synthetic", all_finite=True, min_pair_distance_angstrom=1.25)
                evaluations = [(row, "total_evaluations"), (effort, "total_evaluations")]
                malformed = [True, False, -1, 1.0, 1.5, "3", [], {}]
                cases = [(evaluations, [0, -1], "provenance or work"),
                         ([(run, "effort")], [None, [], "9"], "provenance or work"),
                         ([(row, "evaluations_complete")], [False, None, 1, "true"], "provenance or work"),
                         ([(effort, "failed_local_solves")], [None, *malformed],
                          "task telemetry.*failed_local_solves"),
                         ([(effort, "truncated_local_solves")], malformed,
                          "task telemetry.*truncated_local_solves")]
                if backend == "cpu":
                    as_cpu(row, run)
                    cases.append(([(row, "total_ms")], [-0.5, *nonfinite], "task timing"))
                else:
                    cases += [([(row, "best_reported_score")], [None, *nonfinite], "task telemetry"),
                              ([(effort, "converged_local_solves")], [-1, *nonfinite], "task telemetry"),
                              ([(geometry, "min_pair_distance_angstrom")], [-0.5, *nonfinite],
                               "task telemetry")]
                    del run["artifacts"]  # Older CUDA manifests may omit published hashes.

                def audit():
                    # write_json refuses nonfinite values, so emit what a faulty producer could.
                    batch_path.write_text(json.dumps(batch))
                    run_path.write_text(json.dumps(run))
                    if backend == "cpu":
                        return scaling.audit_cpu(root, planned)
                    return scaling.audit(root, planned, 1, "hash")

                del row["evaluations_complete"]
                audit()  # Older rows omit evaluations_complete.
                row["evaluations_complete"] = True
                audit()
                for fields, values, error in cases:
                    record, key = fields[0]
                    valid = record[key]
                    for value in values:
                        for record, key in fields:
                            record[key] = value
                        with self.subTest(backend=backend, key=key, value=str(value)[:8]), \
                                self.assertRaisesRegex(ValueError, error):
                            audit()
                    for record, key in fields:
                        record[key] = valid
                audit()

    def test_current_runs_require_every_native_effort_counter(self):
        planned = scaling.tasks(1)
        unavailable = ("converged_local_solves", "truncated_local_solves")
        for backend in ("cuda", "cpu"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                emit_screen(root, planned, [0], 0, tasks_total=1,
                            configuration=dict(backend=backend, devices=int(backend == "cuda")))
                run_path = root / "tasks" / planned[0]["task_id"] / "manifest.json"
                batch, run = scaling.read_json(root / "batch_manifest.json"), scaling.read_json(run_path)
                if backend == "cpu":
                    as_cpu(batch["tasks"][0], run)
                    scaling.write_json(root / "batch_manifest.json", batch)
                execution = run["configuration"]["search_execution"]

                def audit(effort, execution=execution, strict=True):
                    run["effort"] = effort
                    run["configuration"]["search_execution"] = execution
                    scaling.write_json(run_path, run)
                    if backend == "cpu":
                        return scaling.audit_cpu(root, planned, require_native=strict)
                    return scaling.audit(root, planned, 1, "hash", require_native=strict)

                audit(EFFORT)
                audit(dict(EFFORT, direct_refine_evaluations=3))
                audit({"total_evaluations": 9}, strict=False)
                for key in EFFORT:
                    # The evaluation identity is checked before the remaining counters.
                    identity = "|provenance or work" if key == "total_evaluations" else ""
                    with self.subTest(backend=backend, omitted=key), \
                            self.assertRaisesRegex(ValueError, f"effort omits {key}$" + identity):
                        audit({name: value for name, value in EFFORT.items() if name != key})
                    for value in (None, True, -1, 1.0, "3"):
                        for mode in (execution, "resident-lga"):
                            if value is None and mode == "resident-lga" and key in unavailable:
                                continue
                            with self.subTest(backend=backend, key=key, value=value, mode=mode), \
                                    self.assertRaisesRegex(ValueError, f"effort {key} must" + identity):
                                audit(dict(EFFORT, **{key: value}), mode)
                unmeasured = dict(EFFORT, **dict.fromkeys(unavailable))
                audit(unmeasured, "resident-lga")
                audit(unmeasured, strict=False)
                for mode in (None, "resident-csa"):
                    with self.subTest(backend=backend, mode=mode), \
                            self.assertRaisesRegex(ValueError, "effort converged_local_solves must"):
                        audit(unmeasured, mode)

                batch_path, row, published = root / "batch_manifest.json", batch["tasks"][0], run["artifacts"]
                older = {key: value for key, value in row.items() if key != "evaluations_complete"}
                for reported in (older, *[dict(row, evaluations_complete=v) for v in (False, None, 1)]):
                    scaling.write_json(batch_path, dict(batch, tasks=[reported]))
                    complete = reported.get("evaluations_complete", "omitted")
                    with self.subTest(backend=backend, complete=complete), \
                            self.assertRaisesRegex(ValueError, "provenance or work"):
                        audit(EFFORT)
                scaling.write_json(batch_path, dict(batch, tasks=[older]))
                audit(EFFORT, strict=False)
                scaling.write_json(batch_path, batch)

                invalid = [(None, "missing published")]
                for index, entry in enumerate(published):
                    others = published[:index] + published[index + 1:]
                    invalid += [(others, "missing published"), (published + [entry], "duplicate published"),
                                (others + [dict(entry, sha256="0" * 64)], "artifact hash mismatch")]
                for entries, error in invalid:
                    run["artifacts"] = entries
                    with self.subTest(backend=backend, entries=entries), \
                            self.assertRaisesRegex(ValueError, error):
                        audit(EFFORT)
                run["artifacts"] = published
                audit(EFFORT)
                (run_path.parent / scaling.ARTIFACTS[0]).write_text("tampered")
                with self.assertRaisesRegex(ValueError, "artifact hash mismatch"):
                    audit(EFFORT)

    def test_requested_execution_decides_which_counters_may_be_null(self):
        planned = scaling.tasks(1)
        unmeasured = dict(EFFORT, converged_local_solves=None, truncated_local_solves=None)
        for backend, requested in (("cuda", "resident-mc"), ("cpu", "host-mc")):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                emit_screen(root, planned, [0], 0, tasks_total=1,
                            configuration=dict(backend=backend, devices=int(backend == "cuda")))
                run_path = root / "tasks" / planned[0]["task_id"] / "manifest.json"
                batch, run = scaling.read_json(root / "batch_manifest.json"), scaling.read_json(run_path)
                if backend == "cpu":
                    as_cpu(batch["tasks"][0], run)
                    scaling.write_json(root / "batch_manifest.json", batch)

                def audit(reported, effort, expected, strict=True):
                    run["effort"] = effort
                    run["configuration"]["search_execution"] = reported
                    if reported is None:
                        del run["configuration"]["search_execution"]
                    scaling.write_json(run_path, run)
                    options = dict(require_native=strict, expected_execution=expected)
                    if backend == "cpu":
                        return scaling.audit_cpu(root, planned, **options)
                    return scaling.audit(root, planned, 1, "hash", **options)

                audit(requested, EFFORT, requested)
                audit("resident-lga", unmeasured, "resident-lga")
                audit(None, unmeasured, None, strict=False)
                with self.assertRaisesRegex(ValueError, "effort converged_local_solves must"):
                    audit(requested, unmeasured, requested)
                other = "host-mc" if requested == "resident-mc" else "resident-mc"
                for reported in ("resident-lga", "resident-csa", other, None):
                    for effort in (EFFORT, unmeasured):
                        with self.subTest(backend=backend, reported=reported, forged=effort is unmeasured), \
                                self.assertRaisesRegex(ValueError, f"not the requested '{requested}'"):
                            audit(reported, effort, requested)
                with self.assertRaisesRegex(ValueError, "not the requested 'resident-lga'"):
                    audit(requested, EFFORT, "resident-lga")

    @unittest.skipUnless(sys.platform == "linux", "the CPU smoke run is Linux specific")
    def test_cpu_smoke_requires_full_effort_and_an_exact_failure_probe(self):
        def screen(cmd, log_path):
            """Stand in for the native CPU child: one completed screen, then one failed task."""
            option = dict(zip(cmd[2:], cmd[3:]))
            output = Path(option["--out-dir"])
            cases = scaling.read_json(Path(option["--manifest"]))["tasks"]
            failed = output.name == "cpu-failure"
            totals = dict(tasks_total=len(cases))
            if failed:
                totals.update(completed=0, failed=1)
            emit_screen(output, cases, [0] * len(cases), 0,
                        configuration=dict(backend="cpu", devices=0), **totals)
            batch = scaling.read_json(output / "batch_manifest.json")
            for row in batch["tasks"]:
                run_path = output / "tasks" / row["task_id"] / "manifest.json"
                run = scaling.read_json(run_path)
                as_cpu(row, run)
                run["effort"] = effort
                run["configuration"]["search_execution"] = execution
                if budget:
                    run["configuration"].update(exhaustiveness=1, mc_steps_per_chain=8,
                                                local_max_evaluations=64)
                    run["effort"] = dict(effort, chains_requested=1, chains_completed=1,
                                         mc_proposals_requested=8, mc_proposals_completed=8)
                scaling.write_json(run_path, run)
                if failed:
                    row.update(status="failed", failure_kind="preparation", artifact_dir=None)
            scaling.write_json(output / "batch_manifest.json", batch)
            return int(failed), 1.0, dict(host_peak_rss_bytes=1)

        args = types.SimpleNamespace(binary=Path(sys.executable), cpu_threads=1)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(scaling, "_run_child", screen):
            effort, execution, budget = {"total_evaluations": 9}, "host-mc", False
            (Path(tmp) / "sparse").mkdir()
            with self.assertRaisesRegex(ValueError, "effort omits chains_requested"):
                scaling.cpu_smoke(args, Path(tmp) / "sparse", {})
            effort = dict(EFFORT, converged_local_solves=None, truncated_local_solves=None)
            execution = "resident-lga"
            (Path(tmp) / "forged").mkdir()
            with self.assertRaisesRegex(ValueError, "'resident-lga' is not the requested 'host-mc'"):
                scaling.cpu_smoke(args, Path(tmp) / "forged", {})
            execution = "host-mc"
            # The old 8/16/128 receipt is not the 1/8/64 budget the child was given.
            effort = EFFORT
            (Path(tmp) / "mismatched").mkdir()
            with self.assertRaisesRegex(ValueError, r"did not report the issued budget \(1, 8, 64\)"):
                scaling.cpu_smoke(args, Path(tmp) / "mismatched", {})
            budget = True
            root, report = Path(tmp) / "full", {}
            root.mkdir()
            scaling.cpu_smoke(args, root, report)
            self.assertEqual(report["cpu_smoke"]["tasks_completed"], 4)
            self.assertEqual(report["intentional_failure_probe"]["failed"], 1)
            smoke, cases = root / "cpu-smoke", scaling.read_json(root / "cpu-smoke-manifest.json")["tasks"]
            path = smoke / "tasks" / cases[0]["task_id"] / "manifest.json"
            record = scaling.read_json(path)
            for chains, proposals, valid in ((0, 0, True), (1, 5, True), (1, 9, False),
                                             (2, 8, False), (0, 1, False)):
                changed = scaling.read_json(path)
                changed["effort"].update(chains_completed=chains, mc_proposals_completed=proposals)
                scaling.write_json(path, changed)
                with self.subTest(chains=chains, proposals=proposals):
                    if valid:
                        scaling.audit_cpu(smoke, cases, require_native=True, expected_budget=(1, 8, 64))
                    else:
                        with self.assertRaisesRegex(ValueError, "issued budget"):
                            scaling.audit_cpu(smoke, cases, require_native=True,
                                              expected_budget=(1, 8, 64))
                    # Standalone audits without a budget are unchanged.
                    scaling.audit_cpu(smoke, cases, require_native=True)
            scaling.write_json(path, record)

            output = root / "cpu-failure"
            task_id = report["intentional_failure_probe"]["task_id"]
            batch = scaling.read_json(output / "batch_manifest.json")
            accounting = batch["accounting"]
            scaling.audit_failure(output, task_id, 1)
            omitted = object()
            for key, valid in list(accounting.items()):
                values = [omitted, None, float(valid), str(valid), [valid]]
                values += [1, False] if type(valid) is bool else [bool(valid), -1, valid + 1]
                for value in values:
                    changed = {name: kept for name, kept in accounting.items() if name != key}
                    if value is not omitted:
                        changed[key] = value
                    scaling.write_json(output / "batch_manifest.json", dict(batch, accounting=changed))
                    with self.subTest(key=key, value="omitted" if value is omitted else value), \
                            self.assertRaisesRegex(ValueError, "intentional failure probe"):
                        scaling.audit_failure(output, task_id, 1)
            scaling.write_json(output / "batch_manifest.json", batch)
            with self.assertRaisesRegex(ValueError, "intentional failure probe"):
                scaling.audit_failure(output, task_id, 0)

    def test_malformed_accounting_fails_with_a_diagnostic(self):
        planned = scaling.tasks(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emit_screen(root, planned, [0], 0, configuration=dict(backend="cuda", devices=1))
            batch = scaling.read_json(root / "batch_manifest.json")
            audits = [lambda: scaling.audit(root, planned, 1, "hash"),
                      lambda: scaling.audit(root, planned, 1, "hash", require_native=True),
                      lambda: scaling.audit_cpu(root, planned)]
            for value in (None, [], "complete", 1):
                scaling.write_json(root / "batch_manifest.json", dict(batch, accounting=value))
                for index, audit in enumerate(audits):
                    with self.subTest(value=value, audit=index), self.assertRaisesRegex(
                            ValueError, f"accounting must be a JSON object, not {type(value).__name__}"):
                        audit()

    def test_current_runs_require_native_batch_identity(self):
        planned = scaling.tasks(1)
        valid = dict(backend="cuda", devices=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emit_screen(root, planned, [0], 0)
            scaling.audit(root, planned, 1, "hash")
            invalid = [(configuration, dict(tasks_total=1)) for configuration in [
                None, [], dict(devices=1), dict(backend="cuda"), dict(valid, backend="cpu"),
                *[dict(valid, devices=value) for value in (0, 2, True, 1.0, None)]]]
            invalid += [(valid, {}), *[(valid, dict(tasks_total=value)) for value in (0, 2, True, 1.0, None)]]
            for configuration, accounting in invalid:
                emit_screen(root, planned, [0], 0, configuration=configuration, **accounting)
                with self.subTest(configuration=configuration, accounting=accounting), \
                        self.assertRaisesRegex(ValueError, "native screen record"):
                    scaling.audit(root, planned, 1, "hash", require_native=True)
            emit_screen(root, planned, [0], 0, configuration=valid, tasks_total=1)
            self.assertEqual(scaling.audit(root, planned, 1, "hash", require_native=True),
                             scaling.audit(root, planned, 1, "hash"))

            def screen(cmd, log_path):
                option = dict(zip(cmd[2:], cmd[3:]))
                cases = scaling.read_json(Path(option["--manifest"]))["tasks"]
                emit_screen(Path(option["--out-dir"]), cases, [0] * len(cases), 0,
                            scaling.digest(scaling.ROOT / "kernels/rust-ptx/fd_cuda_kernels.ptx"))
                return 0, 1.0, {}

            valid = dict(valid, routing="single-device", device_ordinals=[0])
            args = types.SimpleNamespace(gpus=1, repeats=1, tasks_per_gpu=4, binary=Path(sys.executable))
            with mock.patch.object(scaling, "physical_devices", return_value=[]), \
                    mock.patch.object(scaling, "_run_child", screen), \
                    self.assertRaisesRegex(ValueError, "native screen record"):
                scaling.run(args, root, dict(trials=[]))

            def forged(cmd, log_path):
                """Complete screen whose runs claim resident LGA to excuse two null counters."""
                option = dict(zip(cmd[2:], cmd[3:]))
                output = Path(option["--out-dir"])
                cases = scaling.read_json(Path(option["--manifest"]))["tasks"]
                emit_screen(output, cases, [0] * len(cases), 0,
                            scaling.digest(scaling.ROOT / "kernels/rust-ptx/fd_cuda_kernels.ptx"),
                            valid, tasks_total=len(cases))
                for run_path in output.glob("tasks/*/manifest.json"):
                    record = scaling.read_json(run_path)
                    record["effort"].update(converged_local_solves=None, truncated_local_solves=None)
                    record["configuration"]["search_execution"] = "resident-lga"
                    scaling.write_json(run_path, record)
                return 0, 1.0, {}

            with mock.patch.object(scaling, "physical_devices", return_value=[]), \
                    mock.patch.object(scaling, "_run_child", forged), \
                    self.assertRaisesRegex(ValueError, "'resident-lga' is not the requested 'resident-mc'"):
                scaling.run(args, root, dict(trials=[]))

    @unittest.skipUnless(sys.platform == "linux", "wait4 RSS units are Linux specific")
    def test_child_resources_are_per_trial_and_keep_failure_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "child.log"

            def child(code):
                return scaling._run_child([sys.executable, "-c", code], log)

            rc, seconds, usage = child(
                "import sys; print('out', flush=True); print('err', file=sys.stderr); sys.exit(3)")
            self.assertEqual(rc, 3)
            self.assertEqual(log.read_text().split(), ["out", "err"])
            self.assertGreater(seconds, 0)
            self.assertGreater(usage["host_peak_rss_bytes"], 0)
            self.assertGreaterEqual(usage["user_cpu_seconds"], 0)
            self.assertGreaterEqual(usage["system_cpu_seconds"], 0)
            self.assertEqual(usage["cpu_affinity"], sorted(os.sched_getaffinity(0)))

            # Real children, scripted usage: proves the bookkeeping, not how Linux measures RSS.
            # The larger record comes first, so a running peak or total would leak into the second.
            wait4 = os.wait4
            records = [types.SimpleNamespace(ru_maxrss=4096, ru_utime=2.0, ru_stime=1.0),
                       types.SimpleNamespace(ru_maxrss=1024, ru_utime=0.5, ru_stime=0.25)]
            pids = []

            def scripted(pid, options):
                reaped, status, _ = wait4(pid, options)
                self.assertEqual(reaped, pid)
                pids.append(pid)
                return reaped, status, records[len(pids) - 1]

            with mock.patch.object(os, "wait4", scripted):
                trials = [child("raise SystemExit(4)"), child("pass")]
            self.assertEqual(len(pids), 2)
            self.assertEqual([rc for rc, _, _ in trials], [4, 0])
            for (_, _, usage), record in zip(trials, records):
                self.assertEqual(usage["host_peak_rss_bytes"], record.ru_maxrss * 1024)
                self.assertEqual(usage["user_cpu_seconds"], record.ru_utime)
                self.assertEqual(usage["system_cpu_seconds"], record.ru_stime)

    @unittest.skipUnless(sys.platform == "linux", "wait4 is used as on Linux")
    def test_interrupted_wait_kills_and_reaps_the_child(self):
        children = []

        class Recorded(scaling.subprocess.Popen):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                children.append(self)

        # The child never exits by itself, so only the cleanup can end it.
        blocked = [sys.executable, "-c", "import signal\nwhile True: signal.pause()"]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(scaling.subprocess, "Popen", Recorded), \
                mock.patch.object(os, "wait4", side_effect=KeyboardInterrupt("interrupted")) as wait4:
            with self.assertRaisesRegex(KeyboardInterrupt, "^interrupted$"):
                scaling._run_child(blocked, Path(tmp) / "log")
        child, = children
        wait4.assert_called_once_with(child.pid, 0)
        self.assertEqual(child.returncode, -signal.SIGKILL)
        with self.assertRaises(ChildProcessError):
            os.waitpid(child.pid, os.WNOHANG)

    @unittest.skipUnless(sys.platform == "linux", "wait4 RSS units are Linux specific")
    def test_unavailable_child_metrics_are_null_not_zero(self):
        wait4 = os.wait4

        def no_rss(pid, options):
            pid, status, usage = wait4(pid, options)
            return pid, status, types.SimpleNamespace(ru_maxrss=0, ru_utime=usage.ru_utime,
                                                      ru_stime=usage.ru_stime)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(os, "wait4", no_rss), \
                mock.patch.object(os, "sched_getaffinity", side_effect=OSError):
            usage = scaling._run_child([sys.executable, "-c", "pass"], Path(tmp) / "log")[2]
            self.assertIsNone(usage["host_peak_rss_bytes"])
            self.assertIsNone(usage["cpu_affinity"])
            with self.assertRaisesRegex(ValueError, "no positive per-process RSS"):
                scaling._run_screen(Path(sys.executable), Path(tmp) / "none", Path(tmp) / "out")

    def test_runner_records_each_scheduling_mode_and_stops_at_a_failed_child(self):
        devices = [dict(ordinal=i, pci_bus=f"synthetic-{i}") for i in range(2)]
        ptx = scaling.digest(scaling.ROOT / "kernels/rust-ptx/fd_cuda_kernels.ptx")
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "never-launched"
            binary.write_bytes(b"")
            for fail, expected_rc in [("", 0), ("dynamic", 1), ("mislabel", 1), ("reduced", 1)]:
                observed = []
                emitted = []

                def screen(cmd, log_path):
                    """Stand in for one native child: same argv, synthetic manifests, no process."""
                    option = dict(zip(cmd[2:], cmd[3:]))
                    trial = len(observed) + 1
                    observed.append(dict(host_peak_rss_bytes=(10 - trial) << 20, user_cpu_seconds=trial / 4,
                                         system_cpu_seconds=trial / 8, cpu_affinity=[trial]))
                    if fail == "dynamic" and option.get("--device-schedule") == fail:
                        return 7, trial / 2, observed[-1]
                    planned = scaling.read_json(Path(option["--manifest"]))["tasks"]
                    width = len(option["--devices"].split(","))
                    # Spelled out from the options, not through the helper under test.
                    ordinals = [int(value) for value in option["--devices"].split(",")]
                    routing = ("single-device" if width == 1 else
                               {"static": "static-estimated-work-shards",
                                "dynamic": "dynamic-work-queue"}[option["--device-schedule"]])
                    emitted.append((width, option.get("--device-schedule"), routing, ordinals))
                    if fail == "mislabel" and routing == "dynamic-work-queue":
                        routing = "static-estimated-work-shards"
                    emit_screen(Path(option["--out-dir"]), planned,
                                [i % width for i in range(len(planned))], Ellipsis, ptx,
                                dict(backend="cuda", devices=width, routing=routing,
                                     device_ordinals=ordinals), tasks_total=len(planned))
                    if not fail:
                        # A valid shortfall: some requested chains never initialized.
                        for path in Path(option["--out-dir"]).glob("tasks/*/manifest.json"):
                            record = scaling.read_json(path)
                            record["effort"].update(chains_completed=7, mc_proposals_completed=112)
                            scaling.write_json(path, record)
                    if fail == "reduced":
                        # Every trial, the first included, runs a smaller budget than the command.
                        for path in Path(option["--out-dir"]).glob("tasks/*/manifest.json"):
                            record = scaling.read_json(path)
                            record["configuration"]["mc_steps_per_chain"] = 8
                            record["effort"]["mc_proposals_requested"] = 64
                            scaling.write_json(path, record)
                    return 0, trial / 2, observed[-1]

                out = Path(tmp) / f"run-{fail or 'ok'}"
                argv = ["screen_scaling.py", "--binary", str(binary), "--out", str(out),
                        "--gpus", "2", "--repeats", "1", "--tasks-per-gpu", "4"]
                with mock.patch.object(sys, "argv", argv), \
                        mock.patch.object(scaling, "physical_devices", return_value=devices), \
                        mock.patch.object(scaling, "_run_child", screen), \
                        contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(scaling.main(), expected_rc)
                report = scaling.read_json(out / "report.json")
                rows = report["trials"]
                self.assertEqual([{key: row[key] for key in observed[0]} for row in rows], observed)
                self.assertEqual([row["seconds"] for row in rows],
                                 [(i + 1) / 2 for i in range(len(rows))])
                if not fail:
                    self.assertIn((2, "static", "static-estimated-work-shards", [0, 1]), emitted)
                    self.assertIn((2, "dynamic", "dynamic-work-queue", [0, 1]), emitted)
                    self.assertIn((1, None, "single-device", [0]), emitted)
                    self.assertEqual(report["trial_counts"], dict(started=6, passed=6, failed=0))
                    self.assertEqual([row["tasks_completed"] for row in rows], [8, 8, 8, 4, 8, 8])
                    # Totals are per trial (retries and repeats never accumulate) and keep
                    # the requested and completed work apart.
                    for row in rows:
                        n = row["tasks_completed"]
                        self.assertEqual(row["effort"], dict(
                            chains_requested=8 * n, chains_completed=7 * n,
                            mc_proposals_requested=128 * n, mc_proposals_completed=112 * n,
                            total_evaluations=9 * n))
                    self.assertEqual(
                        [(r["mode"], r["schedule"], r["gpu_count"]) for r in report["summary"]],
                        [(m, s, n) for m in ("strong", "weak")
                         for s, n in (("static", 1), ("static", 2), ("dynamic", 2))])
                elif fail == "reduced":
                    self.assertEqual(report["trial_counts"], dict(started=1, passed=0, failed=1))
                    self.assertEqual(rows[0]["status"], "failed")
                    for key in ("tasks_completed", "completed_per_device", "throughput", "effort"):
                        self.assertNotIn(key, rows[0])
                    self.assertNotIn("summary", report)
                elif fail == "mislabel":
                    # Dynamic scheduling was requested but static routing was reported.
                    self.assertEqual(report["trial_counts"], dict(started=3, passed=2, failed=1))
                    self.assertEqual(rows[-1]["schedule"], "dynamic")
                    self.assertEqual(rows[-1]["status"], "failed")
                    for key in ("tasks_completed", "completed_per_device", "throughput", "effort"):
                        self.assertNotIn(key, rows[-1])
                    self.assertNotIn("summary", report)
                else:
                    self.assertEqual(report["trial_counts"], dict(started=3, passed=2, failed=1))
                    self.assertEqual((rows[-1]["status"], rows[-1]["exit_code"]), ("failed", 7))
                    for key in ("tasks_completed", "completed_per_device", "throughput", "effort"):
                        self.assertNotIn(key, rows[-1])
                    self.assertNotIn("summary", report)

    def test_reported_routing_and_device_ordinals_must_match_the_command(self):
        planned = scaling.tasks(2)
        dynamic = ["--devices", "0,1", "--device-schedule", "dynamic"]
        expected = scaling.requested_routing(["screen"] + dynamic)
        self.assertEqual(expected, ("dynamic-work-queue", [0, 1]))
        self.assertEqual(scaling.requested_routing(["s", "--devices", "0"]), ("single-device", [0]))
        good = dict(backend="cuda", devices=2, routing="dynamic-work-queue", device_ordinals=[0, 1])
        bad = [dict(good, routing="static-estimated-work-shards"), dict(good, routing="single-device"),
               {k: v for k, v in good.items() if k != "routing"},
               {k: v for k, v in good.items() if k != "device_ordinals"},
               *[dict(good, device_ordinals=value) for value in
                 ([1, 0], [0, 0], [0], [0, 1, 2], [True, 1], [False, 1], [0, True], [0.0, 1],
                  ["0", "1"], None, 0)]]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emit_screen(root, planned, [0, 1], Ellipsis, "hash", good, tasks_total=2)
            scaling.audit(root, planned, 2, "hash", require_native=True, expected_routing=expected)
            for configuration in bad:
                emit_screen(root, planned, [0, 1], Ellipsis, "hash", configuration, tasks_total=2)
                with self.subTest(configuration=configuration), \
                        self.assertRaisesRegex(ValueError, "did not report routing"):
                    scaling.audit(root, planned, 2, "hash", require_native=True,
                                  expected_routing=expected)
                # Legacy callers that pass no expectation are unchanged.
                scaling.audit(root, planned, 2, "hash", require_native=True)
        with self.assertRaises(ValueError):
            scaling.requested_routing(["s", "--devices", "0,1"])

    def test_reported_budget_must_match_the_issued_command(self):
        planned = scaling.tasks(1)
        cmd = ["s", "--exhaustiveness", "8", "--mc-steps", "16", "--local-evals", "128"]
        budget = scaling.requested_budget(cmd)
        self.assertEqual(budget, (8, 16, 128))
        changes = [("configuration", "exhaustiveness"), ("configuration", "mc_steps_per_chain"),
                   ("configuration", "local_max_evaluations"), ("effort", "chains_requested"),
                   ("effort", "mc_proposals_requested")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emit_screen(root, planned, [0], 0)
            scaling.audit(root, planned, 1, "hash", expected_budget=budget)
            path = root / "tasks" / planned[0]["task_id"] / "manifest.json"
            original = scaling.read_json(path)
            for section, field in changes:
                expected = original[section][field]
                for value in (None, True, 4.0, "8", 7, expected * 2, float(expected), str(expected)):
                    record = scaling.read_json(path)
                    if value is None:
                        del record[section][field]
                    else:
                        record[section][field] = value
                    scaling.write_json(path, record)
                    with self.subTest(field=field, value=value), \
                            self.assertRaisesRegex(ValueError, "issued budget"):
                        scaling.audit(root, planned, 1, "hash", expected_budget=budget)
                    if section == "configuration":
                        # Legacy callers that pass no budget are unchanged.
                        scaling.audit(root, planned, 1, "hash")
                scaling.write_json(path, original)

    def test_completed_work_cannot_exceed_requested_or_initialized_capacity(self):
        planned = scaling.tasks(1)
        budget = (8, 16, 128)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emit_screen(root, planned, [0], 0)
            path = root / "tasks" / planned[0]["task_id"] / "manifest.json"
            original = scaling.read_json(path)
            # Real shortfalls and early terminations remain valid.
            for chains, proposals in ((7, 112), (8, 100), (0, 0), (3, 5)):
                record = scaling.read_json(path)
                record["effort"].update(chains_completed=chains, mc_proposals_completed=proposals)
                scaling.write_json(path, record)
                scaling.audit(root, planned, 1, "hash", expected_budget=budget)
            for chains, proposals in ((9, 128), (8, 129), (7, 113), (-1, 0), (True, 8),
                                      (8.0, 128), (8, "128"), (8, None), (None, 128), (8, -1)):
                record = scaling.read_json(path)
                record["effort"].update(chains_completed=chains, mc_proposals_completed=proposals)
                scaling.write_json(path, record)
                with self.subTest(chains=chains, proposals=proposals), \
                        self.assertRaisesRegex(ValueError, "issued budget"):
                    scaling.audit(root, planned, 1, "hash", expected_budget=budget)
            record = scaling.read_json(path)
            record["effort"].update(chains_completed=9, mc_proposals_completed=129)
            scaling.write_json(path, record)
            # Legacy callers that pass no budget are unchanged.
            scaling.audit(root, planned, 1, "hash")
            scaling.write_json(path, original)

    def test_a_boolean_never_stands_in_for_an_expected_one(self):
        planned = scaling.tasks(1)
        budget = (1, 16, 128)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emit_screen(root, planned, [0], 0)
            path = root / "tasks" / planned[0]["task_id"] / "manifest.json"
            record = scaling.read_json(path)
            record["configuration"]["exhaustiveness"] = 1
            record["effort"].update(chains_requested=1, chains_completed=1, mc_proposals_requested=16,
                                    mc_proposals_completed=16)
            scaling.write_json(path, record)
            scaling.audit(root, planned, 1, "hash", expected_budget=budget)
            for section, field in (("configuration", "exhaustiveness"), ("effort", "chains_requested")):
                changed = scaling.read_json(path)
                changed[section][field] = True
                scaling.write_json(path, changed)
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "issued budget"):
                    scaling.audit(root, planned, 1, "hash", expected_budget=budget)
                scaling.write_json(path, record)

    def test_efficiency_uses_the_single_gpu_baseline_for_each_mode(self):
        trials = [dict(mode=m, schedule=s, gpu_count=n, throughput=r)
                  for m, s, n, r in [
                      ("strong", "static", 1, 4), ("strong", "static", 1, 6),
                      ("strong", "dynamic", 2, 8), ("weak", "static", 1, 2),
                      ("weak", "static", 4, 6)]]
        summary = scaling.summarize(trials)
        self.assertEqual(summary[1]["efficiency"], 0.8)
        self.assertEqual(summary[3]["efficiency"], 0.75)

    def test_cpu_smoke_requires_explicit_binary_and_never_discovers_devices(self):
        import argparse
        args = argparse.Namespace(binary=None, cpu_threads=1)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "explicit --binary"):
                scaling.cpu_smoke(args, Path(tmp), {})

    def test_cpu_audit_rejects_dropped_rows_and_tampered_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            planned = scaling.cpu_tasks()[:1]
            output = root / "screen"
            output.mkdir()
            directory = output / "tasks" / planned[0]["task_id"]
            directory.mkdir(parents=True)
            artifacts = []
            for name in scaling.ARTIFACTS:
                artifact = directory / name
                artifact.write_text("pinned artifact", encoding="utf-8")
                artifacts.append(dict(path=name, sha256=scaling.digest(artifact)))
            scaling.write_json(directory / "manifest.json", {
                "status": "completed", "configuration": {"backend": "cpu", "seed": planned[0]["seed"]},
                "cuda_execution": None, "effort": {"total_evaluations": 1}, "artifacts": artifacts,
            })
            row = dict(task_id=planned[0]["task_id"], seed=planned[0]["seed"], status="completed",
                       total_evaluations=1, modes_written=1, total_ms=1.0)
            accounting = dict(tasks_total=1, completed=1, failed=0, cancelled=0,
                              pipeline_drained=True, credits_released=True)
            batch = dict(configuration=dict(backend="cpu", devices=0), accounting=accounting, tasks=[row])
            scaling.write_json(output / "batch_manifest.json", batch)
            result, _, _ = scaling.audit_cpu(output, planned)
            self.assertEqual(result["accounting"]["completed"], 1)
            for section, key, value in [("accounting", "tasks_total", True),
                                        ("accounting", "failed", None),
                                        ("configuration", "devices", False),
                                        ("tasks", "device_ordinal", 0),
                                        ("tasks", "total_ms", True)]:
                invalid = copy.deepcopy(batch)
                (invalid[section][0] if section == "tasks" else invalid[section])[key] = value
                scaling.write_json(output / "batch_manifest.json", invalid)
                with self.subTest(key=key), self.assertRaisesRegex(
                        ValueError, "accounting|non-CPU|timing"):
                    scaling.audit_cpu(output, planned)
            batch["tasks"] = []
            scaling.write_json(output / "batch_manifest.json", batch)
            with self.assertRaisesRegex(ValueError, "accounting incomplete|terminal task"):
                scaling.audit_cpu(output, planned)
            batch["tasks"] = [row]
            scaling.write_json(output / "batch_manifest.json", batch)
            (directory / scaling.ARTIFACTS[0]).write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact|manifest"):
                scaling.audit_cpu(output, planned)
