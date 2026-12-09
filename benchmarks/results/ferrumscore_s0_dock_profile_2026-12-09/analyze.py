"""Generate scalar-only S0 profile evidence from the private benchmark receipts."""
import argparse
import collections
import hashlib
import itertools
import json
import lzma
import math
from pathlib import Path
import random
import re
import statistics

HERE = Path(__file__).resolve().parent
TARGETS = ("10gs", "1stp")
PRESETS = ((16, 5), (128, 30))
SEEDS = range(42, 52)
PTX = "6848831bd0997ba315d9e66baedcc7e4654c9c6bf4d42a6e388c73d96d6f03f5"
BASE_REVISION = "81718f002cc1d0d0a16b58a4078baa3eaa2b2774"
ARCHIVE = "03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208"
PROFILE_FIELDS = (
    "exit_code", "command_wall_seconds", "wrapper_wall_seconds", "search_seconds",
    "cuda_cache", "max_rss_kib", "gpu_samples", "device_used_peak_mib",
    "device_mean_utilization_percent", "ptx_sha256", "effort", "pose_count",
    "artifacts", "observed_coordinate_payload_sha256", "full_atom_payload_sha256", "mode",
)
EFFORT = ("initialized_chains", "proposals_attempted", "joint_evaluations", "replay_evaluations")
VINA_EFFORT = ("chains_completed", "mc_proposals_completed", "total_evaluations", "energy_only_evaluations")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keep(row, fields):
    return {field: row[field] for field in fields if field in row}


def environment(row):
    safe = keep(row, (
        "target", "job", "array_job", "stage", "binary_sha256", "worker_sha256",
        "input_sha256", "nsys", "ncu", "driver_profiling_restriction", "cpu_threads",
        "allocated_logical_cpus", "python", "source_archive_sha256", "source_seal_sha256",
        "binary_seal_sha256", "panel_manifest_sha256",
    ))
    for field in ("device", "gpu"):
        if field in row:
            safe[field] = keep(row[field], ("name", "driver", "compute_capability", "memory_mib", "binding_method"))
    return safe


def environment_report(data, build_logs, source_seal):
    builds = {}
    for phase, job in (("baseline", "3614"), ("candidate", "3617")):
        hashes = {item["binary_sha256"] for item in data["profiles"][phase]["environment"]}
        if len(hashes) != 1:
            raise ValueError(f"{phase} build used multiple executables")
        build = dict(binary_sha256=next(iter(hashes)), source_base_revision=data["baseline_revision"])
        if build_logs:
            log = build_logs / f"build-{job}.out"
            toolchain = dict(line.split(": ", 1) for line in log.read_text(encoding="utf-8").splitlines()
                             if line.startswith(("commit-hash: ", "host: ", "release: ", "LLVM version: ")))
            if (toolchain.get("release"), toolchain.get("host")) != ("1.85.1", "x86_64-unknown-linux-gnu"):
                raise ValueError(f"unexpected measured {phase} release toolchain")
            build.update(slurm_job=job, toolchain=toolchain, build_log_sha256=sha(log),
                         cargo_args=["build", "--release", "--locked", "--offline", "-p", "fd-cli"])
        builds[phase] = build
    builds["candidate"]["patch_sha256"] = data["candidate_patch_sha256"]
    if source_seal:
        builds["candidate"]["source_seal_sha256"] = sha(source_seal)
    return dict(
        schema_version="fd-s0-host-profile-environment-v1",
        bundled_ptx_sha256=PTX,
        builds=builds,
        profile_runs={name: row["environment"] for name, row in data["profiles"].items()},
        baseline_prefix=dict(slurm_array="3622", native_capture_seconds=75,
                             runs=[keep(row, ("target", "job", "binary_sha256", "input_sha256",
                                               "driver", "gpu", "tool", "perf_event_paranoid"))
                                   for row in data["baseline_prefix"]]) if data["baseline_prefix"] else None,
        panel=dict(reference_archive_sha256=ARCHIVE, scheduler=data["panel_scheduler"],
                   shard_environments=data["panel_environment"]),
        verification_jobs={kind: job for kind, job in (("cpu", "3619"), ("gpu", "3621"))
                           if kind in data["checks"]},
    )


def trace(row):
    if row.get("trace") is None:
        return None
    raw = row["trace"]
    kernels = [keep(item, ("name", "calls", "seconds", "blockX", "blockY", "blockZ",
                          "gridX", "gridY", "gridZ", "registersPerThread",
                          "staticSharedMemory", "dynamicSharedMemory", "localMemoryPerThread"))
               for item in raw["kernels"] if item["name"].startswith("fd_ferrum_s0_")]
    api_names = {"cuModuleLoadDataEx", "cuStreamSynchronize", "cuMemAlloc_v2", "cuMemFree_v2",
                 "cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2", "cuLaunchKernel"}
    api = [keep(item, ("name", "calls", "seconds")) for source in ("driver", "runtime")
           for item in raw[source] if item["name"] in api_names]
    return {"kernels": kernels, "api": api,
            "copies": [keep(item, ("copyKind", "calls", "bytes", "seconds")) for item in raw["copies"]]}


def profile(root):
    cases, envs = [], []
    for target in TARGETS:
        envs.append(environment(read(root / target / "environment.json")))
        for chains, steps in PRESETS:
            row = read(root / target / f"c{chains}-s{steps}" / "receipt.json")
            if (row["target"], row["seed"], row["chains"], row["steps"]) != (target, 42, chains, steps):
                raise ValueError("profile key mismatch")
            if row["status"] not in ("success", "timeout", "failure"):
                raise ValueError("unexpected profile status")
            if row["status"] == "success" and row["ptx_sha256"] != PTX:
                raise ValueError("unexpected profile PTX")
            cases.append(dict(target=target, chains=chains, steps=steps, seed=42, status=row["status"],
                              **keep(row, PROFILE_FIELDS), trace=trace(row)))
    return {"cases": cases, "environment": envs}


def baseline_prefix(root, baseline):
    records = []
    for target in TARGETS:
        row = read(root / target / "receipt.json")
        env = next(item for item in baseline["environment"] if item["target"] == target)
        if (row["target"], row["seed"], row["chains"], row["steps"], row["capture_seconds"],
                row["workload_cap_seconds"], row["binary_sha256"], row["input_sha256"]) != (
                target, 42, 128, 30, 75, 150, env["binary_sha256"], env["input_sha256"]):
            raise ValueError("baseline prefix policy or input mismatch")
        exit_code, wall = row["command_terminal"].split()
        if row["nsight_exit"] != 0 or int(exit_code) != 124:
            raise ValueError("unexpected baseline prefix terminal status")
        records.append(dict(command_exit_code=int(exit_code), command_wall_seconds=float(wall),
                            **keep(row, ("target", "seed", "chains", "steps", "capture_seconds",
                                         "workload_cap_seconds", "job", "nsight_exit", "binary_sha256",
                                         "input_sha256", "driver", "gpu", "tool", "perf_event_paranoid")), trace=trace(row)))
    return records


def hits(rmsds):
    if not 1 <= len(rmsds) <= 9 or not all(math.isfinite(x) and x >= 0 for x in rmsds):
        raise ValueError("invalid ranked RMSDs")
    return {"top1": rmsds[0] <= 2, "top9": min(rmsds) <= 2}


def panel(root, candidate, cancelled):
    targets = (HERE.parent / "external_comparator_2026-12-08/targets.txt").read_text().split()
    expected = set(itertools.product(targets, SEEDS))
    if len(expected) != 240:
        raise ValueError("invalid panel cohort")
    archive = HERE.parent / "cuda_budget_sweep_2026-12-09/attempts.jsonl.xz"
    if sha(archive) != ARCHIVE:
        raise ValueError("archive digest mismatch")
    old = {}
    with lzma.open(archive, "rt") as stream:
        for row in map(json.loads, stream):
            if row.get("preset") == "c128-s30" and row.get("engine") == "fd-cuda":
                key = row["target"], row["seed"]
                if key in old:
                    raise ValueError("duplicate archived attempt")
                old[key] = row
    if old.keys() != expected:
        raise ValueError("missing or extra archived attempts")
    actual = {p.relative_to(root) for p in root.glob("*/*/receipt.json")}
    received = {(path.parts[0], int(path.parts[1])) for path in actual}
    if not received <= expected or (cancelled is None and received != expected):
        raise ValueError("missing or extra panel receipts")
    if cancelled is not None and (not cancelled <= expected - received or received == expected):
        raise ValueError("invalid cancelled-panel accounting")
    coverage = [dict(target=t, seed=s, disposition=("terminal_receipt" if (t, s) in received else
                     "interrupted_no_receipt" if cancelled and (t, s) in cancelled else "cancelled_before_start"))
                for t, s in itertools.product(targets, SEEDS)]
    candidate_binary = {item["binary_sha256"] for item in candidate["environment"]}
    if len(candidate_binary) != 1:
        raise ValueError("candidate binary differs between pilot targets")
    results = []
    for target, seed in sorted(received):
        prior = old[target, seed]
        row = read(root / target / str(seed) / "receipt.json")
        if (row.get("schema"), row["target"], row["seed"], row["input_sha256"], row["source_archive_sha256"]) != (
                "fd-ferrum-s0-panel-attempt-v1", target, seed, prior["input_sha256"], ARCHIVE):
            raise ValueError("panel identity mismatch")
        if row["binary_sha256"] not in candidate_binary:
            raise ValueError("panel used a different candidate executable")
        status = row["status"]
        if status not in ("success", "failure", "timeout"):
            raise ValueError("invalid terminal status")
        if status == "success":
            if row["pose_count"] != len(row["direct_rmsd_by_rank"]) or row["full_atom_identity_verified"] is not True:
                raise ValueError("invalid panel pose coverage")
            cfg = row["configuration"]
            if tuple(cfg[k] for k in ("chains", "mc_steps", "local_evals", "num_modes", "ptx_sha256",
                                      "backend", "execution", "mode", "optimizer", "precision")) != (
                    128, 30, 128, 9, PTX, "cuda", "host-mc", "direct", "opt00", "fp32"):
                raise ValueError("invalid panel success policy")
        result = dict(target=target, seed=seed, status=status,
                      **keep(row, ("reason", "failure_stage", "wall_seconds", "search_seconds", "input_sha256",
                                   "binary_sha256", "source_seal_sha256", "effort", "direct_rmsd_by_rank")))
        result["vina_profile"] = dict(status=prior["status"], **keep(
            prior, ("wall_seconds", "direct_rmsd_by_rank", "effort")))
        for sample in (result, result["vina_profile"]):
            sample["hits"] = (hits(sample["direct_rmsd_by_rank"]) if sample["status"] == "success"
                              else {"top1": False, "top9": False})
        results.append(result)
    status_by_key = {(r["target"], r["seed"]): r["status"] for r in results}
    for key in coverage:
        key["status"] = status_by_key.get((key["target"], key["seed"]), "not_run")
    envs = [environment(read(p)) for p in sorted((root / "environment").glob("*.json"))]
    if not {target for target, _ in received} <= {record["target"] for record in envs} <= set(targets):
        raise ValueError("missing or extra panel environments")
    for record in envs:
        if (record["binary_sha256"] not in candidate_binary
                or record["input_sha256"] != old[record["target"], SEEDS[0]]["input_sha256"]
                or record["allocated_logical_cpus"] != 1
                or record["gpu"]["name"] != "NVIDIA GeForce RTX 5070 Ti"
                or record["gpu"]["compute_capability"] != "12.0"):
            raise ValueError("panel environment provenance mismatch")
    return results, targets, envs, coverage


def cancellation_evidence(root, coverage, ledger_file, scheduler_file):
    state_hash = sha(scheduler_file)
    ledger_hash = sha(ledger_file)
    expected = {(item["target"], item["seed"]): item for item in coverage}
    verified = set()
    with ledger_file.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            key = row["target"], row["seed"]
            if key in verified or key not in expected:
                raise ValueError("unexpected cancellation key")
            item = expected[key]
            receipt = root / key[0] / str(key[1]) / "receipt.json"
            status = {"interrupted_no_receipt": "interrupted_after_worker_entry",
                      "cancelled_before_start": "not_started"}.get(item["disposition"], item["status"])
            if row["status"] != status or row["receipt_sha256"] != (sha(receipt) if receipt.is_file() else None):
                raise ValueError("cancellation ledger does not match terminal evidence")
            item.update(array_index=row["array_index"], array_state=row["array_state"],
                        receipt_sha256=row["receipt_sha256"])
            verified.add(key)
    if verified != expected.keys():
        raise ValueError("incomplete cancellation ledger")
    scheduler = scheduler_file.read_text().splitlines()
    allocated = [line.split("|") for line in scheduler]
    if ([item[0] for item in allocated] != [f"3626_{i}" for i in range(8)] + ["3626_[8-23%2]"]
            or any(item[1] != "COMPLETED" for item in allocated[:6])
            or any(not item[1].startswith("CANCELLED") for item in allocated[6:])
            or any(item[2] == "None" for item in allocated[6:8]) or allocated[8][2] != "None"):
        raise ValueError("unexpected Slurm cancellation receipt")
    return dict(array_job="3626", completed_tasks=list(range(6)), cancelled_started_tasks=[6, 7],
                cancelled_unstarted_tasks=list(range(8, 24)), key_ledger_sha256=ledger_hash,
                scheduler_receipt_sha256=state_hash)


def paired(rows, targets, endpoint):
    blocks = dict.fromkeys(targets, 0)
    totals = [0, 0]
    for row in rows:
        a, b = row["vina_profile"]["hits"][endpoint], row["hits"][endpoint]
        totals[0] += a
        totals[1] += b
        blocks[row["target"]] += b - a
    rng = random.Random(20261209)
    draws = sorted(100 * sum(blocks[t] for t in rng.choices(targets, k=len(targets))) / len(rows)
                   for _ in range(10_000))
    return (*totals, 100 * (totals[1] - totals[0]) / len(rows), draws[250], draws[9749])


def seconds(value):
    return "—" if value is None else f"{value:.4f}"


def checks(cpu, gpu):
    stages = ("fmt", "clippy", "workspace", "optimizer-example", "release-status", "release-help")
    results = {}
    if cpu:
        codes = dict(line.split("\t") for line in (cpu / "status.tsv").read_text().splitlines())
        if tuple(codes) != stages or any(code != "0" for code in codes.values()):
            raise ValueError("CPU workspace check is incomplete or unsuccessful")
        results["cpu"] = {stage: int(code) for stage, code in codes.items()}
        for name in ("workspace", "optimizer-example"):
            summaries = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored",
                                   (cpu / f"{name}.log").read_text())
            if not summaries:
                raise ValueError("CPU test summary missing")
            results["cpu"][name + "_tests"] = dict(zip(("passed", "failed", "ignored"),
                (sum(map(int, counts)) for counts in zip(*summaries))))
    if gpu:
        results["gpu"] = {}
        for name in ("cuda", "cli"):
            summaries = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored",
                                   (gpu / f"{name}.log").read_text())
            if len(summaries) != 1:
                raise ValueError("GPU test summary missing or ambiguous")
            passed, failed, ignored = map(int, summaries[0])
            if not passed or failed or ignored:
                raise ValueError("GPU parity test missing, failing or skipped")
            results["gpu"][name] = dict(passed=passed, failed=failed, ignored=ignored)
    return results


def solver_seconds(row):
    return sum(item["seconds"] for item in (row["trace"] or {}).get("kernels", [])
               if "opt00" in item["name"])


def render(data, rows, targets):
    lines = [
        "# FerrumScore S0 CUDA host-MC profile",
        "",
        "Prepared 10GS and 1STP, seed 42, one pinned host CPU and one assigned NVIDIA GeForce RTX 5070 Ti.",
        "The fixed scoring profile is `ferrum-s0-eff-ff-2.2-v1`.",
        "Both budgets used direct S0, host MC, CUDA opt00, FP32 device evaluation, a 128-joint-evaluation local cap",
        "plus separately counted pose replay, and up to nine modes. Each target ran 16×5 with a fresh CUDA cache",
        "before 128×30 reused that cache. These are single-command observations, without repeat intervals.",
        "",
        "| Build | Target | Chains × steps | Status | Command s | Search s | Module load s | Solver s | Replay s | H2D s | D2H s | Sync API s |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, profile_data in data["profiles"].items():
        for row in profile_data["cases"]:
            tr = row["trace"]
            timings = [None] * 6
            if tr and (tr["kernels"] or tr["api"] or tr["copies"]):
                k = lambda suffix: sum(r["seconds"] for r in tr["kernels"] if suffix in r["name"])
                api = lambda name: sum(r["seconds"] for r in tr["api"] if r["name"] == name)
                copy = lambda kind: sum(r["seconds"] for r in tr["copies"] if r["copyKind"] == kind)
                timings = [api("cuModuleLoadDataEx"), k("opt00"), k("pose_values"),
                           copy(1), copy(2), api("cuStreamSynchronize")]
            values = [row.get("command_wall_seconds"), row.get("search_seconds"), *timings]
            lines.append(f"| {label} | {row['target']} | {row['chains']}×{row['steps']} | {row['status']} | "
                         + " | ".join(map(seconds, values)) + " |")
    lines.extend([
        "", "Command timing excludes profiler startup/export. CUDA activity durations are sums. The stream",
        "synchronization calls wait for the GPU and overlap device activity. Their durations cannot be added to",
        "kernel time. The cold module-load API interval includes PTX compilation/loading and is separate from",
        "the repeated solver. On the completed baseline 16×5 traces, command time minus module-load and solver",
        "durations leaves under 0.65 seconds per command, an upper bound on the remaining time when these",
        "intervals do not overlap. It includes initialization, transfers, host MC, scoring/selection, and output.",
        "The traces do not isolate those host components. Capped traces and missing activity cannot establish a",
        "settled effort ledger.",
        "",
        "The host fix distributes each small S0 solver cohort across one-thread blocks when the device launch",
        "limits and multiprocessor count allow it. Otherwise it retains the 32-thread block layout.",
        "The baseline solver launches one 32-thread block per cohort in the observed traces, using 221 registers",
        "per thread with zero reported local or shared bytes. Replay uses 128-thread blocks and 43 registers",
        "per thread. Nsight device records identify 70 multiprocessors and 32 threads per native warp.",
        "These trace resource and device fields do not measure achieved occupancy or spill traffic.",
        "The one-second device-memory samples include all use on the assigned GPU. They do not attribute peak",
        "memory to FerrumDock. The sampled driver reports `RmProfilingAdminOnly: 1`. Achieved occupancy and",
        "hardware performance counters were unavailable. See the scalar environment for driver and profiler versions.",
        "",
        f"Bundled PTX SHA-256 is `{PTX}`.",
        "",
    ])
    lines.extend(["## Control and launch evidence", "",
                  "| Build | Target | Chains × steps | Solver layout (grid X × block X × calls) | Device peak MiB | Host peak RSS KiB |",
                  "| --- | --- | --- | --- | ---: | ---: |"])
    for label, profile_data in data["profiles"].items():
        for row in profile_data["cases"]:
            layouts = ", ".join(f"{item['gridX']}×{item['blockX']}×{item['calls']}"
                                for item in (row["trace"] or {}).get("kernels", []) if "opt00" in item["name"])
            lines.append(f"| {label} | {row['target']} | {row['chains']}×{row['steps']} | {layouts or '—'} | "
                         f"{row.get('device_used_peak_mib') or '—'} | {row.get('max_rss_kib') or '—'} |")
    lines.extend(["", "| Build | Target | Chains × steps | Initialized | Proposals attempted | Joint evaluations | Replays | Poses |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for label, profile_data in data["profiles"].items():
        for row in profile_data["cases"]:
            effort = [row.get("effort", {}).get(key, "—") for key in EFFORT] + [row.get("pose_count", "—")]
            lines.append(f"| {label} | {row['target']} | {row['chains']}×{row['steps']} | "
                         + " | ".join(map(str, effort)) + " |")
    lines.append("")
    for item in data["parity"]:
        if item["comparable"]:
            lines.append(f"- {item['target']} {item['chains']}×{item['steps']} completed in both builds. "
                         f"Effort exact: {item['effort_exact']}. Output artifact hashes exact: {item['artifacts_exact']}.")
    for before, after in zip(data["profiles"]["baseline"]["cases"], data["profiles"]["candidate"]["cases"]):
        if before["chains"] == 16 and solver_seconds(before) and solver_seconds(after):
            lines.append(f"- {before['target'].upper()} 16×5 traced opt00 duration fell from "
                         f"{solver_seconds(before):.4f} to {solver_seconds(after):.4f} s "
                         f"({solver_seconds(before) / solver_seconds(after):.2f}×). Command duration "
                         f"fell from {before['command_wall_seconds']:.2f} to {after['command_wall_seconds']:.2f} s.")
    lines.extend(["", "## Exact-budget before and after", ""])
    for baseline, candidate in zip(data["profiles"]["baseline"]["cases"], data["profiles"]["candidate"]["cases"]):
        if baseline["chains"] != 128:
            continue
        old = f"{seconds(baseline.get('command_wall_seconds'))} s ({baseline['status']})"
        new = f"{seconds(candidate.get('command_wall_seconds'))} s ({candidate['status']})"
        lines.append(f"- {baseline['target'].upper()}: {old} before, {new} after. "
                     "Timeout observations are censored at the 150 s cap.")
    if data["baseline_prefix"]:
        lines.extend(["", "### Capped baseline trace prefix", "",
                      "This separate capture covers the first 75 seconds of the warmed 128×30 command.",
                      "Incomplete intervals and work outside the capture window are excluded.",
                      "", "| Target | Solver s | Replay s | H2D s | D2H s | Bounded command s |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for row in data["baseline_prefix"]:
            tr = row["trace"] or {}
            replay = sum(item["seconds"] for item in tr.get("kernels", []) if "pose_values" in item["name"])
            htod = sum(item["seconds"] for item in tr.get("copies", []) if item["copyKind"] == 1)
            dtoh = sum(item["seconds"] for item in tr.get("copies", []) if item["copyKind"] == 2)
            timings = (solver_seconds(row), replay, htod, dtoh) if row["trace"] else (None,) * 4
            lines.append(f"| {row['target']} | " + " | ".join(map(seconds, (*timings, row["command_wall_seconds"]))) + " |")
    if "candidate_plain" in data["profiles"]:
        lines.append("The uninstrumented candidate run measures the same command without Nsight Systems. "
                     "It is reported separately from the traced candidate.")
        if data.get("trace_plain_parity"):
            lines.append("The traced and uninstrumented candidate commands matched complete effort ledgers "
                         "and native artifact hashes in all four controls.")
        for row in data["profiles"]["candidate_plain"]["cases"]:
            if row["chains"] == 128:
                lines.append(f"- {row['target'].upper()} uninstrumented candidate: "
                             f"{seconds(row.get('command_wall_seconds'))} s ({row['status']}).")
    if data.get("panel_cancelled"):
        coverage = data["panel_coverage"]
        dispositions = collections.Counter(row["disposition"] for row in coverage)
        lines.extend(["", "## Partial development panel (cancelled)", "",
                      f"Slurm array #3626 was cancelled. The archive contains {len(rows)} actual terminal receipts "
                      f"from {len(coverage)} planned keys. {dispositions['interrupted_no_receipt']} in-flight keys were "
                      f"cancelled before emitting a receipt. {dispositions['cancelled_before_start']} keys never started. "
                      "Neither group counts as a docking failure or a miss. Slurm tasks 0–5 completed, "
                      "tasks 6–7 were cancelled after starting, and tasks 8–23 were cancelled before allocation.",
                      "Counts below are descriptive, paired to archived #152 on exactly the listed keys. Hit means "
                      "direct receptor-frame heavy-atom RMSD ≤2 Å. There is no full-panel efficacy estimate or "
                      "confidence interval. Held-out targets were untouched.",
                      "", "| Subset | Pairs | Archived top-1 / top-9 | S0 top-1 / top-9 |",
                      "| --- | ---: | ---: | ---: |"])
        for label, subset in (("Terminal keys, including recorded failures", rows),
                              ("Successful S0 keys", [r for r in rows if r["status"] == "success"])):
            counts = [[sum(row[arm]["hits"][k] if arm else row["hits"][k] for row in subset)
                       for k in ("top1", "top9")] for arm in ("vina_profile", None)]
            lines.append(f"| {label} | {len(subset)} | {counts[0][0]} / {counts[0][1]} | "
                         f"{counts[1][0]} / {counts[1][1]} |")
        statuses = collections.Counter(row["status"] for row in rows)
        reasons = collections.Counter(row["reason"] for row in rows if row["status"] != "success")
        lines.append("")
        lines.append("S0 terminal status counts are " + ", ".join(f"{k} {v}" for k, v in sorted(statuses.items())) + ".")
        if reasons:
            lines.append("Recorded non-success reasons are " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) + ".")
        lines.extend(["", "| Target | Terminal receipt seeds | Active cancelled seeds | Other seeds without receipts |",
                      "| --- | --- | --- | --- |"])
        for target in targets:
            local = [row for row in coverage if row["target"] == target]
            columns = [", ".join(str(row["seed"]) for row in local if row["disposition"] == kind) or "—"
                       for kind in ("terminal_receipt", "interrupted_no_receipt", "cancelled_before_start")]
            lines.append(f"| {target} | " + " | ".join(columns) + " |")
    elif rows:
        lines.extend(["", "## Conditional development panel", "",
                      "All 240 planned keys are included. RMSD is direct receptor-frame heavy-atom RMSD ≤2 Å.",
                      "Failures, timeouts and unsupported chemistry contribute zero hits.",
                      "Paired 95% intervals resample 24 whole targets and retain their ten seed keys",
                      "using 10,000 draws with seed 20261209. Vina-profile data are archived #152 resident CUDA MC.",
                      "The different profile, controller and work accounting prevent matched-effort or causal",
                      "scoring claims. Held-out targets were untouched.",
                      "", "| Endpoint | Archived hits /240 | S0 hits /240 | Paired Δ pp [95% CI] |",
                      "| --- | ---: | ---: | ---: |"])
        for endpoint in ("top1", "top9"):
            a, b, delta, lo, hi = paired(rows, targets, endpoint)
            lines.append(f"| {endpoint} | {a} | {b} | {delta:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        statuses = collections.Counter(row["status"] for row in rows)
        failures = collections.Counter(row.get("reason") for row in rows if row["status"] != "success")
        lines.extend(["", "S0 status counts are " + ", ".join(f"{k} {v}" for k, v in sorted(statuses.items())) + "."])
        if failures:
            lines.append("S0 non-success reasons are " + ", ".join(f"{k} {v}" for k, v in failures.items()) + ".")
        for arm in ("S0", "Vina profile"):
            sample = rows if arm == "S0" else [row["vina_profile"] for row in rows]
            elapsed = [row["wall_seconds"] for row in sample if row.get("wall_seconds") is not None]
            if elapsed:
                lines.append(f"{arm} median observed command time is {statistics.median(elapsed):.4f} s ({len(elapsed)} observations).")
        lines.extend(["", "| Receipt | Native effort field | Median | Range | Ledgers |",
                      "| --- | --- | ---: | ---: | ---: |"])
        for arm, keys, sample in (("S0", EFFORT, rows),
                                  ("Vina profile", VINA_EFFORT, [row["vina_profile"] for row in rows])):
            for key in keys:
                values = [row["effort"][key] for row in sample if key in (row.get("effort") or {})]
                if values:
                    lines.append(f"| {arm} | `{key}` | {statistics.median(values):g} | "
                                 f"{min(values)}–{max(values)} | {len(values)} |")
        lines.extend(["", "| Target | Archived top-1 / top-9 | S0 top-1 / top-9 | S0 successful / planned |",
                      "| --- | ---: | ---: | ---: |"])
        for target in targets:
            subset = [row for row in rows if row["target"] == target]
            old = [sum(row["vina_profile"]["hits"][k] for row in subset) for k in ("top1", "top9")]
            new = [sum(row["hits"][k] for row in subset) for k in ("top1", "top9")]
            lines.append(f"| {target} | {old[0]} / {old[1]} | {new[0]} / {new[1]} | "
                         f"{sum(row['status'] == 'success' for row in subset)} / {len(subset)} |")
    else:
        lines.extend(["", data.get("panel_note", "The post-fix pilots did not both finish within the cap. The conditional development panel was not run.")])
    if data.get("checks"):
        lines.extend(["", "## Verification", ""])
        if "cpu" in data["checks"]:
            cpu = data["checks"]["cpu"]
            workspace = cpu["workspace_tests"]
            example = cpu["optimizer-example_tests"]
            lines.append("CPU gate passed formatting, all-target workspace Clippy with warnings denied, "
                         f"locked offline workspace tests ({workspace['passed']} passed and "
                         f"{workspace['ignored']} ignored), the optimizer example ({example['passed']} passed), "
                         "and release status and help.")
        if "gpu" in data["checks"]:
            gpu = data["checks"]["gpu"]
            lines.append(f"Live S0 CUDA integration passed {gpu['cuda']['passed']} tests. The CLI CPU FP64 "
                         f"replay comparison passed {gpu['cli']['passed']} test. "
                         "The launch-shape fallback is covered by the CPU workspace tests.")
    lines.extend(["", "## Reproduction", ""])
    for phase, data_set in data["profiles"].items():
        job_ids = sorted({str(record.get("array_job") or record["job"]) for record in data_set["environment"]})
        lines.append(f"- {phase.replace('_', ' ').capitalize()} Slurm array " + ", ".join(job_ids) + ".")
    if data["baseline_prefix"]:
        lines.append("- Warm baseline prefix Slurm array 3622.")
    if data.get("panel_environment"):
        lines.append("- Development panel Slurm array " + ", ".join(
            sorted({str(record["job"]) for record in data["panel_environment"]})) + ".")
    lines.extend(["",
                  "Profile rows retain per-target job IDs and executable hashes. Panel environments retain their array",
                  "job ID, binary seal and prepared-panel manifest hash. Reproduce with the profile launcher and the",
                  "existing S0 panel worker on an assigned compatible GPU. The generator consumes sealed scalar",
                  "receipts. It archives neither raw traces nor molecular coordinates.",
                  f"The baseline revision is `{BASE_REVISION}`."
                  + (f" The measured driver patch SHA-256 is `{data['candidate_patch_sha256']}`."
                     if data.get("candidate_patch_sha256") else ""),
                  "", "[Profile launcher](profile.sbatch) · [Profile worker](profile_worker.py) · [S0 panel worker](../ferrumscore_vs_vina_dev_2026-12-09/s0_worker.py) · [Archived Vina-profile baseline](../cuda_budget_sweep_2026-12-09/RESULTS.md)",
                  "", "## Conclusion", "",
                  "1. The CUDA opt00 solver dominated the completed traces after cold module loading.",
                  "2. Replay kernels and memory transfers contributed little to measured device activity.",
                  "3. Stream API wait overlaps kernel execution. It is not an independent host cost.",
                  "4. Both 16×5 controls retained exact effort and artifacts. Both traced 128×30"
                  " candidates completed within the cap." if all(
                      row["status"] == "success" for row in data["profiles"]["candidate"]["cases"] if row["chains"] == 128)
                  else "4. Completed 16×5 controls provide exact effort and artifact checks; capped runs have no settled ledger.",
                  "5. The interrupted panel supplies descriptive counts for terminal keys only." if data.get("panel_cancelled") else
                  "5. The separate development comparison is bounded by the studied paths and hardware." if rows else
                  "5. No development-panel docking efficacy comparison was established.",
                  "", "[Environment and provenance](environment.json) · [Scalar measurements](measurements.json) · [Scalar attempts](attempts.jsonl.xz) · [Checksums](SHA256SUMS)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--cancelled-panel", action="store_true")
    parser.add_argument("--panel-key-ledger", type=Path)
    parser.add_argument("--panel-scheduler-receipt", type=Path)
    parser.add_argument("--cancelled-key", action="append", default=[], metavar="TARGET:SEED")
    parser.add_argument("--candidate-plain", type=Path)
    parser.add_argument("--baseline-prefix", type=Path)
    parser.add_argument("--cpu-check", type=Path)
    parser.add_argument("--gpu-check", type=Path)
    parser.add_argument("--candidate-patch", type=Path)
    parser.add_argument("--build-logs", type=Path)
    parser.add_argument("--candidate-source-seal", type=Path)
    args = parser.parse_args()
    profiles = {label: profile(root) for label, root in (("baseline", args.baseline), ("candidate", args.candidate))}
    trace_plain_parity = False
    if args.candidate_plain:
        profiles["candidate_plain"] = profile(args.candidate_plain)
        trace_plain_parity = all(
            before["status"] == after["status"] == "success" and before["effort"] == after["effort"]
            and before["artifacts"] == after["artifacts"]
            for before, after in zip(profiles["candidate"]["cases"], profiles["candidate_plain"]["cases"]))
        for traced, plain in zip(profiles["candidate"]["environment"], profiles["candidate_plain"]["environment"]):
            if (traced["target"], traced["binary_sha256"], traced["input_sha256"]) != (
                    plain["target"], plain["binary_sha256"], plain["input_sha256"]):
                raise ValueError("plain and traced candidate input or executable mismatch")
    for before, after in zip(profiles["baseline"]["environment"], profiles["candidate"]["environment"]):
        if before["target"] != after["target"] or before["input_sha256"] != after["input_sha256"]:
            raise ValueError("profile environment input mismatch")
        for key in ("name", "driver", "compute_capability"):
            if before["device"][key] != after["device"][key]:
                raise ValueError("profile CUDA environment mismatch")
    def exact_pass(row):
        return (row["status"] == "success" and row["command_wall_seconds"] <= 150
                and row["effort"]["initialized_chains"] == 128 and row["effort"]["proposals_attempted"] == 3840)

    should_run_panel = any(all(exact_pass(row) for row in profiles[phase]["cases"] if row["chains"] == 128)
                           for phase in profiles if phase != "baseline")
    if bool(args.panel) != should_run_panel:
        raise ValueError("provide a complete panel exactly when both candidate pilots completed")
    parity = []
    for a, b in zip(profiles["baseline"]["cases"], profiles["candidate"]["cases"]):
        comparable = a["status"] == b["status"] == "success"
        if a["chains"] == 16 and (not comparable or a["effort"] != b["effort"]
                                  or a["artifacts"] != b["artifacts"]):
            raise ValueError("required 16×5 effort and artifact parity failed")
        parity.append(dict(**keep(a, ("target", "chains", "steps")), comparable=comparable,
                           effort_exact=(a["effort"] == b["effort"]) if comparable else None,
                           artifacts_exact=(a["artifacts"] == b["artifacts"]) if comparable else None))
    if (args.cancelled_panel and not args.panel) or (args.cancelled_key and not args.cancelled_panel):
        raise ValueError("cancelled-panel flags require panel receipts")
    cancelled = {(t, int(seed)) for t, seed in (value.split(":") for value in args.cancelled_key)}
    rows, targets, envs, coverage = (panel(args.panel, profiles["candidate"],
        cancelled if args.cancelled_panel else None) if args.panel else ([], [], [], []))
    if args.cancelled_panel and not (args.panel_key_ledger and args.panel_scheduler_receipt):
        raise ValueError("cancelled mode requires the frozen key and scheduler receipts")
    cancellation = (cancellation_evidence(args.panel, coverage, args.panel_key_ledger,
                                         args.panel_scheduler_receipt) if args.cancelled_panel else None)
    prefix = baseline_prefix(args.baseline_prefix, profiles["baseline"]) if args.baseline_prefix else []
    data = dict(profiles=profiles, parity=parity, panel_environment=envs, baseline_prefix=prefix,
                panel_cancelled=args.cancelled_panel, panel_coverage=coverage,
                panel_scheduler=cancellation,
                trace_plain_parity=trace_plain_parity,
                checks=checks(args.cpu_check, args.gpu_check), baseline_revision=BASE_REVISION,
                candidate_patch_sha256=sha(args.candidate_patch) if args.candidate_patch else None)
    environment_data = environment_report(data, args.build_logs, args.candidate_source_seal)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir
    (output / "RESULTS.md").write_text(render(data, rows, targets), encoding="utf-8")
    (output / "measurements.json").write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "environment.json").write_text(json.dumps(environment_data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    archived = [dict(phase=phase, stage="profile", **row)
                for phase, values in profiles.items() for row in values["cases"]]
    archived.extend(dict(stage="baseline_trace_prefix", **row) for row in prefix)
    archived.extend(dict(stage="development_panel", **row) for row in rows)
    with lzma.open(output / "attempts.jsonl.xz", "wt", encoding="utf-8") as stream:
        for row in archived:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    (output / "SHA256SUMS").write_text("".join(f"{sha(output / name)}  {name}\n" for name in
        ("RESULTS.md", "measurements.json", "attempts.jsonl.xz", "environment.json")))


if __name__ == "__main__":
    main()
