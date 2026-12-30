"""CPU policy checks. Generated native manifests exercise validation branches."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "ops_qualification.py"
spec = importlib.util.spec_from_file_location("ops_qualification", SCRIPT)
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)

DIGEST = "a" * 64
INPUTS = {role: {"fdmol_sha256": DIGEST, "pdbqt_sha256": "b" * 64}
          for role in ("receptor", "ligand")}
BOX = dict(center_angstrom=[0.0] * 3, size_angstrom=[12.0] * 3, penalty_stiffness=1000.0)
# Summed stage_timing_ms keys written by format_batch_json in crates/fd-cli/src/screen.rs.
# Kept literal and independent of ops.PHASE_TIMINGS so a dropped or renamed field fails.
NATIVE_PHASE_TIMINGS = (
    "prepare_ms_total", "grid_build_ms_total", "grid_build_failed_ms_total", "search_ms_total",
    "refine_direct_ms_total", "write_ms_total", "task_phases_ms_total", "cuda_kernel_ms_total",
    "cuda_htod_ms_total", "cuda_dtoh_ms_total", "cuda_grid_kernel_ms_total",
)


def emit(path, data):
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return ops.file_digest(path)


def gpu_info(width):
    return [dict(ordinal=i, uuid=f"00000000-0000-0000-0000-{i + 1:012d}",
                 pci_bus=f"0000:{i + 1:02x}:00.0", name=f"test GPU {i}") for i in range(width)]


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.ptx = ops.kernel_identity()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def evidence(self, width=0, rows=()):
        return {
            "schema": ops.EVIDENCE_SCHEMA, "rows": list(rows),
            "host": dict(cuda_visible_devices=",".join(map(str, range(width))),
                         driver_version="test-driver" if width else None,
                         cuda_version=13000 if width else None, devices=gpu_info(width)),
            "provenance": dict(source_revision="b" * 40, binary_sha256=DIGEST,
                               kernel_source_sha256=self.source, bundled_ptx_sha256=self.ptx),
        }

    def measured(self, row_id="smoke", width=0, *, kind="smoke", size=3, seed=42,
                 failed=(), cancelled=(), idle=False, effort=2, profile=None):
        out = self.root / row_id
        out.mkdir()
        backend = "cuda" if width else "cpu"
        request = dict(profile="vina", precision="fp32" if width else "fp64",
                       effort=dict(exhaustiveness=effort, mc_steps=4, local_evals=64),
                       selection=dict(num_modes=3, rmsd_metric="direct",
                                      rmsd_cutoff_angstrom=1.0, refine_direct="none"), tasks=[])
        rows = []
        for i in range(size):
            task_id = f"task-{i}"
            status = "failed" if i in failed else "cancelled" if i in cancelled else "completed"
            ordinal = (0 if idle else i % width) if width else None
            directory = f"tasks/{task_id}"
            request["tasks"].append(dict(task_id=task_id, seed=seed + i,
                                         input_sha256=ops.input_identity(dict(inputs=INPUTS, box=BOX))))
            rows.append(dict(task_id=task_id, seed=seed + i, status=status,
                             failure_kind="injected-error" if status != "completed" else "",
                             device_ordinal=ordinal, evaluations_complete=True,
                             total_evaluations=11, artifact_dir=directory if status == "completed" else None))
            if status != "completed":
                continue
            target = out / directory
            target.mkdir(parents=True)
            artifacts = []
            for name in sorted(ops.ARTIFACTS):
                (target / name).write_text(task_id, encoding="utf-8")
                artifacts.append(dict(path=name, sha256=ops.file_digest(target / name)))
            emit(target / "manifest.json", {
                "schema_version": "fd-dock-run-v1", "status": "completed",
                "configuration": dict(config_sha256=DIGEST, backend=backend, seed=seed + i, exhaustiveness=effort,
                                      mc_steps_per_chain=4, local_max_evaluations=64,
                                      num_modes=3, rmsd_metric="direct", rmsd_cutoff_angstrom=1.0),
                "objective": {"scoring_profile": "vina"}, "effort": {"total_evaluations": 11},
                "inputs": INPUTS, "box": BOX, "artifacts": artifacts,
                "cuda_execution": dict(ptx_source="rust-bundled", ptx_sha256=self.ptx,
                                       device_ordinal=ordinal, driver_version=13000,
                                       device_name=f"test GPU {ordinal}") if width else None,
            })
        completed = size - len(failed) - len(cancelled)
        digest = emit(out / "batch_manifest.json", {
            "schema_version": "fd-screen-batch-v1", "tasks": rows,
            "configuration": dict(backend=backend, devices=width, device_ordinals=list(range(width)),
                                  scoring_profile="vina"),
            "accounting": dict(tasks_total=size, completed=completed, failed=len(failed),
                               cancelled=len(cancelled), pipeline_drained=True, credits_released=True),
            **(profile or {}),
        })
        return dict(id=row_id, kind=kind, gpu_count=width, status="measured", request=request,
                    request_sha256=ops.json_digest(request), loaded_ptx_sha256=self.ptx if width else None,
                    comparison="static", argv=["ferrumdock", "screen"],
                    screen=dict(out_dir=row_id, batch_manifest_sha256=digest),
                    gpu_metrics=[dict(ordinal=i, high_water_bytes=3000, min_free_bytes=7000,
                                      h2d_ms=20, d2h_ms=10, compute_ms=50) for i in range(width)],
                    metrics=dict(planned=size, completed=completed, failed=len(failed), cancelled=len(cancelled),
                                 wall_seconds=2, tasks_per_s=completed / 2, p50_task_ms=(size + 1) // 2,
                                 p95_task_ms=size, host_rss_bytes=2000,
                                 task_latency_ms={f"task-{i}": i + 1 for i in range(size)}))

    def validate(self, data, mode="report", **options):
        return ops.validate_report(data, self.root, mode, **options)

    def cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=self.root,
                              text=True, capture_output=True, check=False)

    def test_cpu_and_live_lanes_and_one_device_blockers(self):
        cpu = self.measured("cpu")
        gpu = self.measured("gpu", 1)
        data = self.evidence(1, [cpu, gpu])
        self.assertTrue(self.validate(data, "smoke", require_live=True)["gate_passed"])
        summary = self.validate(data, require_multi=True)
        self.assertFalse(summary["gate_passed"])
        self.assertEqual([(r["id"], r["status"]) for r in summary["rows"][2:]],
                         [("2-gpu", "blocked_insufficient_devices"), ("4-gpu", "blocked_insufficient_devices")])
        self.assertIn("CPU and one-GPU measurements", ops.markdown(summary))
        self.assertIn("CUDA telemetry", ops.markdown(summary))
        self.assertFalse(self.validate(self.evidence(0, [cpu]), require_live=True)["gate_passed"])

    def test_mock_dry_run_and_skipped_rows_cannot_satisfy_live(self):
        gpu = self.measured("native", 1)
        for status in ("mock", "dry_run", "skipped"):
            with self.subTest(status=status):
                row = dict(id="synthetic", kind="smoke", gpu_count=1, status=status, reason="test")
                self.assertFalse(self.validate(self.evidence(1, [row]), require_live=True)["gate_passed"])
                self.assertFalse(self.validate(self.evidence(1, [gpu, row]), require_live=True)["gate_passed"])
                row["gpu_count"] = 2
                self.assertFalse(self.validate(self.evidence(1, [gpu, row]), require_live=True)["gate_passed"])
        with self.assertRaisesRegex(ValueError, "non-measured row carries"):
            self.validate(self.evidence(1, [dict(gpu, status="mock")]))

    def test_four_gpu_strong_and_weak_comparison(self):
        rows = [self.measured(f"{kind}-{width}", width, kind=kind,
                              size=4 if kind == "strong" else 2 * width)
                for kind in ("strong", "weak") for width in (1, 2, 4)]
        summary = self.validate(self.evidence(4, rows), "scaling", require_multi=True)
        self.assertTrue(summary["gate_passed"])
        self.assertEqual([(r["throughput_ratio"], r["efficiency"]) for r in summary["scaling"]],
                         [(1, 1), (1, .5), (1, .25), (1, 1), (2, 1), (4, 1)])

    def test_scaling_checks_fixed_effort_seed_and_weak_size(self):
        reference = self.measured("strong1", 1, kind="strong")
        for suffix, options, error in (
            ("seeds", {"seed": 43}, "identities changed"),
            ("effort", {"effort": 4}, "scientific options changed"),
        ):
            with self.subTest(suffix=suffix):
                changed = self.measured(f"strong2-{suffix}", 2, kind="strong", **options)
                with self.assertRaisesRegex(ValueError, error):
                    self.validate(self.evidence(2, [reference, changed]), "scaling")
        weak1 = self.measured("weak1", 1, kind="weak")
        weak2 = self.measured("weak2", 2, kind="weak", size=5)
        with self.assertRaisesRegex(ValueError, "constant tasks per GPU"):
            self.validate(self.evidence(2, [weak1, weak2]), "scaling")
        with self.assertRaisesRegex(ValueError, "missing 1-GPU baseline"):
            self.validate(self.evidence(2, [weak2]), "scaling")
        same = self.measured("strong-native-drift", 2, kind="strong")
        path = self.root / same["id"] / "tasks/task-0/manifest.json"
        native = json.loads(path.read_text())
        native["configuration"]["config_sha256"] = "b" * 64
        emit(path, native)
        with self.assertRaisesRegex(ValueError, "native configuration or evaluations changed"):
            self.validate(self.evidence(2, [reference, same]), "scaling")

    def test_failures_and_cancellations_remain_in_denominator(self):
        row = self.measured(failed=(1,), cancelled=(2,))
        summary = self.validate(self.evidence(rows=[row]), "smoke")
        self.assertFalse(summary["gate_passed"])
        results = summary["rows"][0]
        self.assertEqual(results["metrics"]["tasks_per_s"], .5)
        self.assertEqual(results["metrics"]["planned"], 3)
        self.assertEqual(results["metrics"]["failed"], 1)
        self.assertEqual(results["metrics"]["cancelled"], 1)
        self.assertEqual(results["failures"], {"task-1": "failed/injected-error", "task-2": "cancelled/injected-error"})
        for key, value in (("planned", 1), ("failed", 0), ("tasks_per_s", 1.5), ("p95_task_ms", 1)):
            invalid = copy.deepcopy(row)
            invalid["metrics"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.validate(self.evidence(rows=[invalid]))

    def test_provenance_and_telemetry_rejections(self):
        row = self.measured(width=1)
        data = self.evidence(1, [row])
        for path, change, error in (
            (("provenance", "kernel_source_sha256"), DIGEST, "kernel source"),
            (("provenance", "bundled_ptx_sha256"), DIGEST, "bundled PTX"),
            (("host", "driver_version"), None, "driver version"),
            (("host", "cuda_version"), 12000, "CUDA version"),
            (("rows", 0, "loaded_ptx_sha256"), DIGEST, "loaded PTX"),
            (("rows", 0, "request_sha256"), DIGEST, "scientific request"),
            (("rows", 0, "metrics", "host_rss_bytes"), True, "host RSS"),
            (("rows", 0, "metrics", "task_latency_ms"), {}, "latency samples"),
            (("rows", 0, "gpu_metrics", 0, "compute_ms"), float("inf"), "compute_ms"),
            (("rows", 0, "gpu_metrics", 0, "min_free_bytes"), -1, "free memory"),
        ):
            invalid = copy.deepcopy(data)
            node = invalid
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = change
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, error):
                self.validate(invalid)
        with self.assertRaisesRegex(ValueError, "insufficient visible"):
            self.validate(self.evidence(0, [row]))
        duplicate = self.evidence(2, [row])
        duplicate["host"]["devices"][1]["pci_bus"] = "00000000:01:00.0"
        with self.assertRaisesRegex(ValueError, "duplicate physical GPU"):
            self.validate(duplicate)

    def test_native_provenance_and_output_hashes(self):
        row = self.measured(width=1)
        data = self.evidence(1, [row])
        path = self.root / row["id"] / "tasks/task-0/manifest.json"
        native = json.loads(path.read_text())
        native["cuda_execution"]["ptx_sha256"] = DIGEST
        emit(path, native)
        with self.assertRaisesRegex(ValueError, "native loaded PTX"):
            self.validate(data)
        native["cuda_execution"]["ptx_sha256"] = self.ptx
        native["configuration"]["local_max_evaluations"] = 1
        emit(path, native)
        with self.assertRaisesRegex(ValueError, "local_max_evaluations"):
            self.validate(data)
        native["configuration"]["local_max_evaluations"] = 64
        emit(path, native)
        (path.parent / "poses.sdf").write_text("corrupted")
        with self.assertRaisesRegex(ValueError, "artifact SHA-256 mismatch"):
            self.validate(data)
        (self.root / row["id"] / "batch_manifest.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "artifact SHA-256 mismatch"):
            self.validate(data)

    def profile(self):
        # Summed intervals legitimately exceed both total_ms and the evidence wall time.
        return dict(total_ms=1500.5, managed_host_charge_peak_bytes=4096,
                    stage_profile_ms={"artifact_format": 9000.25, "odd|stage": 0},
                    stage_timing_ms=dict.fromkeys(NATIVE_PHASE_TIMINGS, 7000.0))

    def test_stage_profiles_are_carried_raw_and_never_qualify(self):
        single = self.profile()
        multi = self.profile()
        del multi["managed_host_charge_peak_bytes"]
        rows = [self.measured("single", profile=single), self.measured("multi", 2, profile=multi),
                self.measured("failed", failed=(0,), profile=single), self.measured("plain")]
        summary = self.validate(self.evidence(2, rows))
        results = {row["id"]: row for row in summary["rows"]}
        self.assertEqual(results["single"]["stage_profile"], single)
        self.assertEqual(results["multi"]["stage_profile"], multi)
        self.assertFalse(results["failed"]["qualified"])
        self.assertNotIn("stage_profile", results["plain"])
        report = ops.markdown(summary)
        self.assertIn(r"odd\|stage", report)
        self.assertIn("| multi | 2 | 2 | 1500 | — |", report)
        self.assertNotIn("Stage profiles", ops.markdown(self.validate(self.evidence(rows=rows[-1:]))))

    def test_reused_tasks_mark_mixed_timing_scope(self):
        resumed = dict(self.profile(), verified_tasks_reused=2)
        resumed["stage_profile_ms"]["artifact_format"] = 123456.789012
        fresh = dict(self.profile(), verified_tasks_reused=0)
        rows = [self.measured("resumed", profile=resumed), self.measured("fresh", profile=fresh)]
        summary = self.validate(self.evidence(rows=rows))
        self.assertTrue(summary["gate_passed"])
        results = {row["id"]: row["stage_profile"] for row in summary["rows"] if row["status"] == "measured"}
        self.assertEqual(results["fresh"], fresh)
        scope = results["resumed"].pop("mixed_timing_scope")
        self.assertEqual(results["resumed"], resumed)
        self.assertEqual(scope, {
            "total_ms": "current_invocation", "stage_profile_ms": "current_invocation",
            "managed_host_charge_peak_bytes": "current_invocation",
            "stage_timing_ms": "reused_and_current_tasks",
            "stage_timing_ms.grid_build_failed_ms_total": "current_invocation",
        })
        results["resumed"]["mixed_timing_scope"] = scope
        report = ops.markdown(summary)
        self.assertIn("**Mixed timing scope in resumed.** 2 verified task(s) were reused.", report)
        self.assertNotIn("Mixed timing scope in fresh", report)
        self.assertIn("| 123456.789012 |", report)
        path = self.root / "resumed/batch_manifest.json"
        batch = json.loads(path.read_text())
        for value in (True, 1.0, -1, None, 4):
            batch["verified_tasks_reused"] = value
            rows[0]["screen"]["batch_manifest_sha256"] = emit(path, batch)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "verified_tasks_reused"):
                self.validate(self.evidence(rows=rows))

    def test_malformed_stage_profiles_are_rejected(self):
        row = self.measured(profile=self.profile())
        path = self.root / row["id"] / "batch_manifest.json"
        original = json.loads(path.read_text())
        peak = "managed_host_charge_peak_bytes"
        for keys, value, error in (
            (("stage_profile_ms",), [], "stage_profile_ms must be an object"),
            (("stage_profile_ms", "artifact_format"), True, "stage artifact_format"),
            (("stage_profile_ms", "artifact_format"), -1, "stage artifact_format"),
            (("stage_profile_ms", "artifact_format"), float("inf"), "non-finite"),
            (("stage_profile_ms", "bad\nstage"), 1, "profile stage"),
            (("stage_timing_ms", "search_ms_total"), None, "search_ms_total"),
            (("total_ms",), None, "total_ms"),
            ((peak,), None, peak),
            ((peak,), True, peak),
            (("stage_profile_ms",), None, "without stage_profile_ms"),
        ):
            batch = copy.deepcopy(original)
            node = batch
            for key in keys[:-1]:
                node = node[key]
            if value is None:
                del node[keys[-1]]
            else:
                node[keys[-1]] = value
            row["screen"]["batch_manifest_sha256"] = emit(path, batch)
            with self.subTest(keys=keys, value=value), self.assertRaisesRegex((KeyError, ValueError), error):
                self.validate(self.evidence(rows=[row]))
        multi = self.measured("multi", 2, profile=self.profile())
        with self.assertRaisesRegex(ValueError, "multiple devices"):
            self.validate(self.evidence(2, [multi]))

    def test_idle_selected_gpu_fails_even_with_all_tasks_completed(self):
        row = self.measured(width=2, idle=True)
        summary = self.validate(self.evidence(2, [row]), "smoke", require_live=True)
        self.assertFalse(summary["gate_passed"])
        self.assertEqual(summary["rows"][0]["metrics"]["gpu"][1]["completed"], 0)

    def sustained(self, tag="sustained"):
        row = self.measured(tag, 1, kind="sustained")
        row["limits"] = dict(host_rss_growth_bytes=30, vram_growth_bytes=30, max_ready_wait_ms=20)
        row["waves"] = [dict(wave=i + 1, planned_task_ids=[f"task-{i}"], terminal_task_ids=[f"task-{i}"],
                             host_rss_bytes=1000 + i, gpu_high_water_bytes={"0": 2000 + i},
                             max_ready_wait_ms=10, pending_tasks=0, outstanding_credits=0,
                             outstanding_leases=0, tail_flushed=True) for i in range(3)]
        return self.evidence(1, [row])

    def test_sustained_complete_waves_and_empty_tail(self):
        data = self.sustained()
        waves = data["rows"][0]["waves"]
        waves.append(dict(waves[-1], wave=4, planned_task_ids=[], terminal_task_ids=[]))
        summary = self.validate(data, "sustained")
        self.assertTrue(summary["gate_passed"])
        self.assertIn("Sustained memory", ops.markdown(summary))

    def native_receipts(self, data, history, drain):
        screen = data["rows"][0]["screen"]
        path = self.root / screen["out_dir"] / "batch_manifest.json"
        batch = json.loads(path.read_text(encoding="utf-8"))
        batch.update(scheduler_wave_history=history, scheduler_drain_max=drain)
        screen["batch_manifest_sha256"] = emit(path, batch)

    @staticmethod
    def wave_sample(phase, terminal, **overrides):
        # Counter names written by write_wave_history in crates/fd-cli/src/screen.rs.
        sample = dict.fromkeys(
            ("unfinished", "ready", "running_batches", "occupied_slots", "grid_pins", "pending_loads",
             "work_bytes", "idle_workspace_charge_bytes", "host_items", "host_bytes", "staging_bytes",
             "output_items", "output_bytes"), 0)
        sample.update(phase=phase, terminal=terminal, **overrides)
        return sample

    def test_sustained_native_wave_history(self):
        data = self.sustained()
        sample = self.wave_sample
        drained = dict.fromkeys(("unfinished", "running_batches", "occupied_slots", "grid_pins",
                                 "pending_loads", "work_bytes"), 0)
        live = sample("live", 1, unfinished=2, host_items=2)
        later = sample("live", 2, unfinished=1)
        exit_sample = sample("exit", 3)
        # Exit-only short run, merged owners/windows whose counts restart, and no samples.
        for history in ([exit_sample], [live, sample("exit", 2), live, sample("exit", 1)], []):
            self.native_receipts(data, history, drained if history else None)
            with self.subTest(valid=history):
                self.assertTrue(self.validate(data, "sustained")["gate_passed"])
        for history, error in (
            ([live, live, exit_sample], "duplicate or decreasing"),
            ([later, live, exit_sample], "duplicate or decreasing"),
            ([later, sample("exit", 1)], "duplicate or decreasing"),
            ([sample("exit", 4)], "exceeds planned tasks"),
            ([live], "does not end with an exit"),
            ([exit_sample, live], "does not end with an exit"),
            ([sample("other", 3)], "phase"),
            ([sample("exit", 3, host_items=1)], "did not drain"),
            ([sample("exit", 3, output_bytes=1)], "did not drain"),
            ([sample("exit", 3, grid_pins=1)], "did not drain"),
        ):
            self.native_receipts(data, history, drained)
            with self.subTest(error=error, history=history), self.assertRaisesRegex(ValueError, error):
                self.validate(data, "sustained")
        for drain in ({}, dict(drained, running_batches=1), dict(drained, grid_pins=False)):
            self.native_receipts(data, [exit_sample], drain)
            with self.assertRaisesRegex(ValueError, "scheduler drain"):
                self.validate(data, "sustained")

    def test_sustained_drain_cannot_substitute_for_work(self):
        data = self.sustained()
        waves = data['rows'][0]['waves']
        for key in ('planned_task_ids', 'terminal_task_ids'):
            waves[1][key].extend(waves[2][key])
            waves[2][key].clear()
        with self.assertRaisesRegex(ValueError, 'three non-empty'):
            self.validate(data, 'sustained')

    def test_sustained_impossible_wait_and_missing_gpu_measurement(self):
        data = self.sustained()
        row = data['rows'][0]
        row['limits']['max_ready_wait_ms'] = 5000
        row['waves'][1]['max_ready_wait_ms'] = 2001
        with self.assertRaisesRegex(ValueError, 'wall time'):
            self.validate(data, 'sustained')
        row['waves'][1]['max_ready_wait_ms'] = 10
        row['waves'][1]['gpu_high_water_bytes']['0'] = 0
        with self.assertRaisesRegex(ValueError, 'GPU high-water'):
            self.validate(data, 'sustained')

    def test_sustained_memory_credit_starvation_and_tail_gates(self):
        data = self.sustained()
        for key, value, error in (
            ("host_rss_bytes", 1090, "host RSS growth"),
            ("gpu_high_water_bytes", {"0": 2090}, "GPU 0 VRAM growth"),
            ("gpu_high_water_bytes", {}, "missing GPU samples"),
            ("outstanding_credits", 1, "leaked outstanding_credits"),
            ("outstanding_leases", 1, "leaked outstanding_leases"),
            ("pending_tasks", 1, "leaked pending_tasks"),
            ("max_ready_wait_ms", 30, "starvation"),
            ("tail_flushed", False, "tail flush"),
            ("terminal_task_ids", [], "terminal task IDs"),
            ("terminal_task_ids", ["task-2", "task-2"], "terminal task IDs"),
            ("planned_task_ids", ["task-1"], "duplicate logical task ID"),
        ):
            invalid = copy.deepcopy(data)
            invalid["rows"][0]["waves"][2][key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, error):
                self.validate(invalid, "sustained")
        data["rows"][0]["waves"][2].update(planned_task_ids=[], terminal_task_ids=[])
        with self.assertRaisesRegex(ValueError, "do not cover"):
            self.validate(data, "sustained")
        # Non-monotonic jittery growth (sub-limit dip followed by net jump) must also fail
        # for both host RSS and GPU VRAM.
        jittery = self.sustained(tag="sustained-jittery")
        jittery["rows"][0]["waves"][1]["host_rss_bytes"] = 1020
        jittery["rows"][0]["waves"][2]["host_rss_bytes"] = 1019
        jittery["rows"][0]["waves"].append(
            dict(jittery["rows"][0]["waves"][2], wave=4, planned_task_ids=[], terminal_task_ids=[],
                 host_rss_bytes=1200)
        )
        with self.assertRaisesRegex(ValueError, "host RSS growth"):
            self.validate(jittery, "sustained")
        vram_jittery = self.sustained(tag="sustained-vram-jittery")
        vram_jittery["rows"][0]["waves"][1]["gpu_high_water_bytes"] = {"0": 2020}
        vram_jittery["rows"][0]["waves"][2]["gpu_high_water_bytes"] = {"0": 2019}
        vram_jittery["rows"][0]["waves"].append(
            dict(vram_jittery["rows"][0]["waves"][2], wave=4, planned_task_ids=[], terminal_task_ids=[],
                 gpu_high_water_bytes={"0": 2090})
        )
        with self.assertRaisesRegex(ValueError, "GPU 0 VRAM growth"):
            self.validate(vram_jittery, "sustained")

    def test_cli_outputs_failed_gate_and_protects_evidence(self):
        evidence = self.root / "input.json"
        emit(evidence, self.evidence(1, [self.measured(width=1)]))
        report = self.root / "report.json"
        markdown = self.root / "report.md"
        result = self.cli("--mode", "report", "--input", evidence, "--out-json", report,
                          "--out-md", markdown, "--require-multi-gpu")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("4-gpu: blocked_insufficient_devices", result.stderr)
        self.assertFalse(json.loads(report.read_text())["gate_passed"])
        self.assertIn("Blocked and unmeasured rows", markdown.read_text())
        result = self.cli("--input", evidence, "--out-json", evidence)
        self.assertEqual(result.returncode, 1)
        self.assertIn("fresh path", result.stderr)
        self.assertEqual(json.loads(evidence.read_text())["schema"], ops.EVIDENCE_SCHEMA)
        self.assertEqual(self.cli("--mode", "sustained").returncode, 2)
        self.assertEqual(self.cli("--self-test", "--input", evidence).returncode, 2)

    def test_strict_json_and_evidence_paths(self):
        evidence = self.root / "input.json"
        for payload in ('{"schema":"a","schema":"b"}', '{"n":NaN}', '{"n":1e400}'):
            evidence.write_text(payload, encoding="utf-8")
            result = self.cli("--input", evidence)
            self.assertEqual(result.returncode, 1)
            self.assertNotIn("Traceback", result.stderr)
        with self.assertRaisesRegex(ValueError, "unsafe evidence path"):
            ops.local_path(self.root, "../input.json")
        (self.root / "link").symlink_to(evidence)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            ops.local_path(self.root, "link")


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = dict(id="interruption", interrupted_dir="before", recovered_dir="after")
        self.manifest = dict(schema=ops.SNAPSHOT_SCHEMA,
                             identity={key: DIGEST for key in
                                       ("config_sha256", "input_sha256", "binary_sha256", "kernel_sha256")},
                             planned_evaluations={"completed": 10, "restart": 10, "unknown": 10, "unstarted": 10})
        artifact = {"result.txt": hashlib.sha256(b"verified").hexdigest()}
        self.before = [
            self.attempt("completed", "completed", 10, 7, 3, artifacts=artifact),
            self.attempt("restart", "interrupted", 10, 3, 7, terminal=False),
            self.attempt("unknown", "interrupted", 10, 2, 0, 8, terminal=False),
        ]
        self.after = copy.deepcopy(self.before) + [
            self.attempt("restart", "completed", 7, 6, 1, attempt=2,
                         artifacts={"restart.txt": artifact["result.txt"]}),
            self.attempt("unknown", "failed", 0, 0, 0, attempt=2),
            self.attempt("unstarted", "cancelled", 10, 0, 10),
        ]
        before = self.root / "before"
        before.mkdir()
        (before / "result.txt").write_bytes(b"verified")
        after = self.root / "after"
        after.mkdir()
        for name in ("result.txt", "restart.txt"):
            (after / name).write_bytes(b"verified")

    def attempt(self, task, status, planned, worked, unstarted, unknown=0, *,
                attempt=1, terminal=True, artifacts=None):
        row = dict(task_id=task, attempt=attempt, status=status, terminal=terminal,
                   effort=dict(planned=planned, worked=worked, unstarted=unstarted, unknown=unknown),
                   artifacts=artifacts or {})
        if status != "completed":
            row["reason"] = "test interruption"
        return row

    def write_snapshot(self, name, entries, *, raw_tail=b"", manifest=None):
        root = self.root / name
        data = b"".join((json.dumps(entry) + "\n").encode() for entry in entries) + raw_tail
        (root / "journal.jsonl").write_bytes(data)
        emit(root / "manifest.json", dict(self.manifest if manifest is None else manifest,
                                         journal_sha256=hashlib.sha256(data).hexdigest()))

    def snapshots(self):
        self.write_snapshot("before", self.before)
        self.write_snapshot("after", self.after)

    def validate(self):
        return ops.validate_recovery(self.case, self.root)

    def test_preserves_budget_and_all_terminal_outcomes(self):
        self.snapshots()
        result = self.validate()
        self.assertEqual((result["planned_tasks"], result["completed"], result["failed"], result["cancelled"]),
                         (4, 2, 1, 1))
        self.assertEqual((result["worked"], result["unstarted"], result["unknown"]), (18, 14, 8))
        self.assertEqual(result["planned_evaluations"], sum(result[key] for key in ("worked", "unstarted", "unknown")))

    def test_identity_or_budget_change_rejected(self):
        self.snapshots()
        for key in self.manifest["identity"]:
            modified = copy.deepcopy(self.manifest)
            modified["identity"][key] = "b" * 64
            self.write_snapshot("after", self.after, manifest=modified)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.validate()
        modified = copy.deepcopy(self.manifest)
        modified["planned_evaluations"]["restart"] = 12
        self.write_snapshot("after", self.after, manifest=modified)
        with self.assertRaisesRegex(ValueError, "plan mismatch"):
            self.validate()

    def test_journal_framing_and_digest(self):
        self.snapshots()
        for name in ("before", "after"):
            entries = self.before if name == "before" else self.after
            for raw_tail, error in ((b"{}", "truncated JSONL"), (b"{\n", "Expecting"), (b"\n", "Expecting")):
                with self.subTest(name=name, raw_tail=raw_tail):
                    self.write_snapshot(name, entries, raw_tail=raw_tail)
                    with self.assertRaisesRegex(ValueError, error):
                        self.validate()
            self.write_snapshot(name, entries)
        with (self.root / "after/journal.jsonl").open("ab") as stream:
            stream.write(b"{}\n")
        with self.assertRaisesRegex(ValueError, "journal SHA-256 mismatch"):
            self.validate()

    def test_missing_terminal_and_duplicate_terminal_rejected(self):
        self.snapshots()
        self.write_snapshot("after", self.after[:-1])
        with self.assertRaisesRegex(ValueError, "missing terminal state"):
            self.validate()
        duplicate = self.attempt("completed", "failed", 3, 0, 3, attempt=2)
        self.write_snapshot("after", self.after + [duplicate])
        with self.assertRaisesRegex(ValueError, "already-completed"):
            self.validate()

    def test_already_completed_artifact_must_survive(self):
        self.snapshots()
        for directory in ("before", "after"):
            path = self.root / directory / "result.txt"
            path.write_bytes(b"changed")
            with self.subTest(directory=directory), self.assertRaisesRegex(ValueError, "artifact SHA-256 mismatch"):
                self.validate()
            path.write_bytes(b"verified")
        (self.root / "after/restart.txt").unlink()
        with self.assertRaisesRegex(ValueError, "missing evidence"):
            self.validate()

    def test_rehashed_changes_to_prior_work_rejected(self):
        self.snapshots()
        self.after[1]["reason"] = "rewritten interruption"
        self.write_snapshot("after", self.after)
        with self.assertRaisesRegex(ValueError, "rewrites interrupted history"):
            self.validate()

    def test_effort_cannot_be_invented_or_reallocated(self):
        self.snapshots()
        for mutation, error in [
            (dict(worked=0, unstarted=1), "conservation"),
            (dict(planned=10, worked=10, unstarted=0), "retry exceeds"),
            (dict(worked=-1), "integer"),
        ]:
            with self.subTest(mutation=mutation):
                modified = copy.deepcopy(self.after)
                modified[3]["effort"].update(mutation)
                self.write_snapshot("after", modified)
                with self.assertRaisesRegex(ValueError, error):
                    self.validate()
        modified = copy.deepcopy(self.after)
        modified[4]["effort"].update(planned=8, worked=8)
        self.write_snapshot("after", modified)
        with self.assertRaisesRegex(ValueError, "retry exceeds"):
            self.validate()

    def test_attempt_lineage_and_partial_publication(self):
        self.snapshots()
        self.after[3]["attempt"] = 3
        self.write_snapshot("after", self.after)
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            self.validate()
        self.after[3]["attempt"] = 2
        self.after[4]["artifacts"] = self.after[3]["artifacts"]
        self.write_snapshot("after", self.after)
        with self.assertRaisesRegex(ValueError, "non-successful attempt claims"):
            self.validate()

    def test_fault_check_cli(self):
        self.snapshots()
        path = self.root / "recovery.json"
        emit(path, dict(schema=ops.RECOVERY_SCHEMA, cases=[self.case]))
        report = self.root / "report.md"
        code = [sys.executable, str(SCRIPT), "--mode", "fault-check", "--input", str(path), "--out-md", str(report)]
        result = subprocess.run(code, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["recovery"][0]["unknown"], 8)
        self.assertIn("Restart and fault integrity", report.read_text())
