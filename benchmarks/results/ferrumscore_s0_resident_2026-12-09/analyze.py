"""Generate the resident S0 pilot report from terminal private scalar receipts."""
import argparse
import hashlib
import itertools
import json
import lzma
from pathlib import Path
import re

MODELS = {"5070": "NVIDIA GeForce RTX 5070 Ti", "4070": "NVIDIA GeForce RTX 4070 Ti SUPER"}
TARGETS = ("10gs", "1stp")
PRESETS = ((16, 5), (128, 30))
ARMS = ("host", "resident")
WORK = ("initialized_chains", "initialization_attempts", "proposals_attempted",
        "joint_evaluations", "replay_evaluations", "proposals_accepted", "local_iterations")
ARCHIVE = "03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208"
ARM_FIELDS = (
    "status", "reason", "failure_stage", "exit_code", "wall_seconds", "search_seconds",
    "cuda_cache_state", "rank_in_run", "effort", "stop_reason", "pose_count",
    "direct_rmsd_by_rank", "top1_direct", "top9_direct", "native_rank_scores",
    "manifest_sha256", "observed_coordinate_payload_sha256", "artifacts", "prepared_digests",
    "device_memory_sample_count", "device_memory_sampled_peak_mib",
    "device_workspace_bytes", "resident_stage_ms",
)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keep(row, fields):
    return {key: row[key] for key in fields if key in row}


def gpu(row):
    return keep(row, ("name", "driver", "compute_capability", "memory_mib", "binding_method"))


def provenance(root):
    paths = [root / name for name in ("candidate-d-result-3661", "candidate-d-repeat-result-3663")]
    names = ("fd_cuda_kernels.ptx", "manifest.json")
    hashes = [[digest(path / name) for name in names] for path in paths]
    if hashes[0] != hashes[1]:
        raise ValueError("deterministic Preview D artifact mismatch")
    manifest = read(paths[0] / "manifest.json")
    if manifest["ptx_sha256"] != hashes[0][0]:
        raise ValueError("Preview D PTX manifest mismatch")
    resource_text = (paths[0] / "sm75-resource-usage.txt").read_text()
    resources = {}
    for name, reg, stack, shared, local in re.findall(
            r"Function (fd_ferrum_s0_mc_\w+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", resource_text):
        resources[name] = dict(registers=int(reg), stack_bytes=int(stack),
                               shared_bytes=int(shared), local_bytes=int(local))
    return dict(**keep(manifest, ("ptx_sha256", "source_sha256", "cuda_rust_commit", "target",
                                  "rustc_version", "ptx_version")),
                manifest_sha256=hashes[0][1], build_jobs=[3661, 3663], assembled_resource_sm75=resources)


def gates(root, ptx):
    result = {}
    for job, model in ((3669, "5070"), (3670, "4070")):
        here = root / f"smoke-{job}"
        hardware = read(here / "gpu.json")
        manifest = read(here / "dock/manifest.json")
        if hardware["gpu"]["name"] != MODELS[model] or manifest["device_name"] != MODELS[model]:
            raise ValueError("smoke device identity mismatch")
        if (manifest["ptx_sha256"], manifest["execution"], manifest["chains"], manifest["mc_steps"]) != (
                ptx, "resident-mc", 2, 1):
            raise ValueError("smoke configuration mismatch")
        if "ERROR SUMMARY: 0 errors" not in (here / "memcheck.log").read_text():
            raise ValueError("missing zero-error sanitizer receipt")
        if "1 passed; 0 failed; 0 ignored" not in (here / "cli-test.log").read_text():
            raise ValueError("missing live CLI test receipt")
        result[f"smoke_{job}"] = dict(job=job, gpu=gpu(hardware["gpu"]), cli_tests_passed=1,
                                      memcheck_errors=0, memcheck_chains=2, memcheck_steps=1)
    qual = root / "preview-d-qualification"
    preflight = qual / "pilot"
    preflight_logs = sorted(preflight.glob("*.err"))
    if (len(preflight_logs) != 4 or any("ValueError: binary_seal_mismatch" not in f.read_text()
                                        for f in preflight_logs) or any(preflight.rglob("receipt.json"))):
        raise ValueError("unexpected binary-seal preflight evidence")
    result["preflight"] = dict(jobs=[3671, 3673], failed_shards=4, docking_attempts=0,
                               error_log_sha256=[digest(path) for path in preflight_logs])
    cpu_fields = ("fmt", "clippy", "workspace", "optimizer-example")
    gpu_fields = ("fd-cuda", "cli-resident", "cli-fp64")
    for kind, path, fields, job in (
            ("cpu", qual / "gate-status.tsv", cpu_fields, 3668),
            ("gpu", qual / "full-gpu-3678/status.tsv", gpu_fields, 3678)):
        codes = dict(line.split("\t") for line in path.read_text().splitlines()) if path.exists() else {}
        state = ("failed" if any(code != "0" for code in codes.values()) else
                 "passed" if set(codes) == set(fields) else "unconfirmed")
        result[kind] = dict(job=job, state=state, stages=codes)
        if kind == "cpu" and codes.get("workspace") not in (None, "0"):
            workspace = (qual / "workspace.log").read_text()
            log_lines = workspace.splitlines()
            result[kind]["failed_workspace_tests"] = [
                row[5:-11] for row in log_lines if row.startswith("test ") and row.endswith(" ... FAILED")
            ]
            found = re.search(r"unexpected FP64 opcode at PTX line (\d+): ([a-z0-9.]+)", workspace)
            if found:
                result[kind]["first_unexpected_fp64"] = dict(line=int(found[1]), opcode=found[2])
    corrected = root / "d-final-gates"
    original_seal = qual / "input.sha256"
    corrected_seal = corrected / "input.sha256"

    def contents(seal):
        return {filename: sha for sha, filename in
                (line.split("  ", 1) for line in seal.read_text().splitlines())}

    before, after = contents(original_seal), contents(corrected_seal)
    changed = sorted(name for name in before.keys() & after.keys() if before[name] != after[name])
    if before.keys() != after.keys() or changed != ["crates/fd-cuda/tests/cuda_rust_cr01_pair_poc.rs"]:
        raise ValueError("unexpected corrected qualification source changes")
    result["corrected_source"] = dict(input_sha256=digest(corrected_seal), changed_paths=changed,
                                      measured_runtime_unchanged=True)
    for kind, path, fields, job, logs in (
            ("cpu", corrected / "gate-status.tsv", cpu_fields, 3680, ("workspace", "optimizer-example")),
            ("gpu", corrected / "full-gpu-3681/status.tsv", (*gpu_fields, "cli-integration"), 3681,
             (*gpu_fields, "cli-integration"))):
        codes = dict(line.split("\t") for line in path.read_text().splitlines()) if path.exists() else {}
        state = ("failed" if any(code != "0" for code in codes.values()) else
                 "passed" if set(codes) == set(fields) else "unconfirmed")
        tests = {}
        for name in logs:
            if codes.get(name) != "0":
                continue
            summaries = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored",
                                   (path.parent / f"{name}.log").read_text())
            if not summaries:
                raise ValueError(f"missing test summary for {name}")
            tests[name] = dict(zip(("passed", "failed", "ignored"),
                                   (sum(map(int, values)) for values in zip(*summaries))))
        result[f"corrected_{kind}"] = dict(job=job, state=state, stages=codes, tests=tests)
    return result


def pilot(raw, ptx):
    environments, pairs = [], []
    for model, target in itertools.product(MODELS, TARGETS):
        location = raw / model / target
        env = read(location / "environment.json")
        if (env["target"], env["seed"], env["gpu"]["name"], env["ptx_sha256"],
                env["archive_sha256"], env["allocated_logical_cpus"]) != (
                target, 42, MODELS[model], ptx, ARCHIVE, 1):
            raise ValueError("pilot environment mismatch")
        environments.append(dict(**keep(env, ("target", "seed", "job", "binary_sha256", "worker_sha256",
                                               "input_sha256", "ptx_sha256", "rm_profiling_admin_only")),
                                 gpu=gpu(env["gpu"])))
        for chains, steps in PRESETS:
            case = location / f"c{chains}-s{steps}"
            rows = {}
            for arm in ARMS:
                row = read(case / arm / "receipt.json")
                if (row["target"], row["seed"], row["chains"], row["steps"], row["arm"],
                        row["binary_sha256"], row["ptx_sha256"], row["device_model"], row["timeout_seconds"]) != (
                        target, 42, chains, steps, arm, env["binary_sha256"], ptx, MODELS[model], 150):
                    raise ValueError("attempt identity mismatch")
                if row["status"] not in ("success", "timeout", "failure"):
                    raise ValueError("invalid attempt terminal status")
                if row["status"] == "success" and not row["full_atom_identity_verified"]:
                    raise ValueError("unverified pose identity")
                rows[arm] = dict(receipt_sha256=digest(case / arm / "receipt.json"), **keep(row, ARM_FIELDS))
            before, after = (rows[arm] for arm in ARMS)
            complete = before["status"] == after["status"] == "success"
            identity = complete and before["prepared_digests"] == after["prepared_digests"]
            diff = {field: after["effort"][field] - before["effort"][field] for field in WORK} if all(
                "effort" in row for row in rows.values()) else None
            consumed = diff is not None and all(diff[key] == 0 for key in WORK[:5])
            full = diff is not None and all(value == 0 for value in diff.values())
            source = read(case / "comparison.json")
            gate = bool(complete and identity and consumed)
            if (source["scientific_effort_gate"], source["full_ledger_equal"]) != (gate, full):
                raise ValueError("comparison receipt disagrees with native arm receipts")
            same_pose = (before["observed_coordinate_payload_sha256"] ==
                         after["observed_coordinate_payload_sha256"]) if complete else None
            if same_pose != source["ordered_heavy_pose_hash_equal"]:
                raise ValueError("ranked pose hashes disagree with comparison receipt")
            energy_fields = ("physical_kcal_mol", "box_penalty", "search_objective")
            same_ranked_energies = ([tuple(row[k] for k in energy_fields) for row in before["native_rank_scores"]] ==
                                     [tuple(row[k] for k in energy_fields) for row in after["native_rank_scores"]]
                                     if complete else None)
            pairs.append(dict(model=model, target=target, chains=chains, steps=steps, seed=42, attempts=rows,
                              consumed_ledger_equal=consumed, same_prepared_identity=identity,
                              full_ledger_equal=full, strict_gate=gate, effort_delta_resident_minus_host=diff,
                              same_ranked_pose_hash=same_pose, same_ranked_energies=same_ranked_energies,
                              arm_order=source["arm_order"]))
    for field in ("binary_sha256", "worker_sha256"):
        if len({env[field] for env in environments}) != 1:
            raise ValueError(f"pilot {field} mismatch")
    for target in TARGETS:
        matches = [env["input_sha256"] for env in environments if env["target"] == target]
        if matches[0] != matches[1]:
            raise ValueError("cross-device input mismatch")
    return environments, pairs


def fmt(value, precision=3):
    return "—" if value is None else f"{value:.{precision}f}"


def report(env, pairs):
    lines = [
        "# Resident CUDA FerrumScore S0 pilot",
        "",
        "The paired pilot used frozen #152 inputs for 10GS and 1STP, seed 42, and two budgets, 16×5 and 128×30.",
        "Both paths used the same sealed optimized-host/resident binary, the same assigned GPU and one pinned",
        "host CPU per target, direct S0, opt00, a 128-joint-evaluation local cap plus separate replay, up to nine",
        "poses, and a 150-second command cap. The fixed physical score combines intermolecular LJ repulsion",
        "and attraction, an intermolecular steric barrier, and intraligand LJ repulsion and attraction.",
        "",
        "Initial pilot jobs #3671/#3673 stopped at the binary-seal path comparison before docking. The replacement",
        "jobs #3675/#3677 verified the same SHA and file identity across path aliases.",
        "",
        "## Timing and observed memory",
        "",
        "Each cell lists host/resident in that order. Command time covers launch through exit or timeout.",
        "The first 16×5 command can pay a fresh CUDA cache cost. Both 128×30 commands reuse that target's cache.",
        "Arm order alternates across targets and budgets. Timing is descriptive, with no repeats or confidence",
        "intervals. Sampled MiB is device-wide, includes other allocations and can miss brief peaks. A value with",
        "zero samples is unavailable. Achieved occupancy and hardware counters were unmeasured.",
        "",
        "| GPU | Target | Budget | Status | Command s | Search s | Peak MiB | Samples | Resident workspace bytes |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in pairs:
        h, r = (p["attempts"][arm] for arm in ARMS)
        pair = lambda field, precision: " / ".join(fmt(a.get(field), precision) for a in (h, r))
        lines.append(f"| {p['model']} | {p['target']} | {p['chains']}×{p['steps']} | {h['status']} / {r['status']} | "
                     f"{pair('wall_seconds', 3)} | {pair('search_seconds', 3)} | "
                     f"{pair('device_memory_sampled_peak_mib', 0)} | {pair('device_memory_sample_count', 0)} | "
                     f"{fmt(r.get('device_workspace_bytes'), 0)} |")
    lines.extend(["", "The warm 128×30 command ratios below divide optimized host wall time by resident wall time",
                  "only for successful pairs with exact consumed work. Each ratio uses one paired seed."])
    for p in pairs:
        if p["chains"] == 128 and p["strict_gate"]:
            h, r = (p["attempts"][arm] for arm in ARMS)
            if h["cuda_cache_state"] == r["cuda_cache_state"] == "reused":
                lines.append(f"- {p['model']} {p['target']}: {h['wall_seconds'] / r['wall_seconds']:.2f}×.")
    lines.extend(["", "Resident stages are native timings, separate from command latency.",
                  "", "| GPU | Target | Budget | Upload ms | Search kernel ms | Bank kernel ms | Download ms |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
    for p in pairs:
        stages = p["attempts"]["resident"].get("resident_stage_ms") or {}
        lines.append(f"| {p['model']} | {p['target']} | {p['chains']}×{p['steps']} | " +
                     " | ".join(fmt(stages.get(key)) for key in ("upload", "search_kernel", "bank_kernel", "download")) + " |")
    lines.extend(["", "## Scientific work gate", "",
                  "Deltas are resident minus optimized host. The first five columns describe consumed work.",
                  "Acceptances and iterations are retained separately as full-ledger diagnostics.",
                  "", "| GPU | Target | Budget | Initialized | Init attempts | Proposals | Joint evals | Replays | Accepted | Iterations | Exact consumed | Exact full |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"])
    for p in pairs:
        delta = p["effort_delta_resident_minus_host"] or {}
        lines.append(f"| {p['model']} | {p['target']} | {p['chains']}×{p['steps']} | "
                     + " | ".join(fmt(delta.get(key), 0) for key in WORK)
                     + f" | {p['consumed_ledger_equal']} | {p['full_ledger_equal']} |")
    lines.extend(["", "## Poses and energies", "",
                  "RMSD is direct receptor-frame heavy-atom RMSD to the frozen crystal. Physical S0, the",
                  "confinement penalty and search objective are distinct native quantities. Each score is evaluated",
                  "on the pose reported by its own arm. A single seed estimates neither equivalence nor uncertainty.",
                  "", "| GPU | Target | Budget | Top-1 Å H/R | Best of ≤9 Å H/R | Rank-1 physical H/R | Box H/R | Objective H/R |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for p in pairs:
        h, r = (p["attempts"][arm] for arm in ARMS)
        rmsd = [" / ".join(fmt(a.get(key)) for a in (h, r)) for key in ("top1_direct", "top9_direct")]
        scores = [(a.get("native_rank_scores") or [{}])[0] for a in (h, r)]
        energy = [" / ".join(fmt(a.get(key)) for a in scores)
                  for key in ("physical_kcal_mol", "box_penalty", "search_objective")]
        lines.append(f"| {p['model']} | {p['target']} | {p['chains']}×{p['steps']} | "
                     + " | ".join(rmsd + energy) + " |")
    lines.extend(["", f"Ordered heavy-pose hashes matched in {sum(bool(p['same_ranked_pose_hash']) for p in pairs)}/{len(pairs)} "
                  f"pairs. All ranked physical, box and search-objective scores matched exactly in "
                  f"{sum(bool(p['same_ranked_energies']) for p in pairs)}/{len(pairs)} pairs at recorded precision."])
    non_success = [(p, arm, row) for p in pairs for arm, row in p["attempts"].items() if row["status"] != "success"]
    lines.extend(["", f"Terminal non-success attempts: {len(non_success)}/{2 * len(pairs)}."])
    for p, arm, row in non_success:
        lines.append(f"- {p['model']} {p['target']} {p['chains']}×{p['steps']} {arm}: "
                     f"{row['status']} ({row.get('reason') or 'unavailable reason'}).")
    artifact = env["ptx"]
    lines.extend(["", "## Verification and provenance", "",
                  f"Isolated generation jobs #3661/#3663 reproduced identical Preview D PTX and manifest bytes. "
                  f"Bundled PTX SHA-256 is `{artifact['ptx_sha256']}`.",
                  "Offline sm_75 assembler resource fields are archived as static build evidence. They do not measure live occupancy.",
                  "Live CLI 16×5 and resident 2×1 compute-sanitizer memchecks passed on both GPU models "
                  "in #3669/#3670, with zero memcheck errors.",
                  f"Original full workspace gate #3668: {env['gates']['cpu']['state']}.",
                  f"Original full CUDA and CLI FP64 gate #3678: {env['gates']['gpu']['state']}.",
                  "The original CPU and GPU suites hit the static FP64 instruction allowlist. "
                  "Among the sealed qualification inputs, only that test changed for the reruns. "
                  "The measured runtime source and bundled PTX stayed identical. "
                  "The integrated host optimization is present at `4eab0e6` (#163).",
                  f"Corrected full workspace gate #3680: {env['gates']['corrected_cpu']['state']}.",
                  f"Corrected full CUDA and single-GPU CLI gate #3681: {env['gates']['corrected_gpu']['state']}."])
    for kind in ("cpu", "gpu"):
        for stage, counts in env["gates"][f"corrected_{kind}"]["tests"].items():
            lines.append(f"- `{stage}`: {counts['passed']} passed, {counts['failed']} failed, {counts['ignored']} ignored.")
    lines.append("The single-GPU CLI integration gate skips the explicit two-GPU screen test.")
    for kernel, fields in artifact["assembled_resource_sm75"].items():
        lines.append(f"- Offline `{kernel}`: {fields['registers']} registers, {fields['stack_bytes']} stack bytes, "
                     f"{fields['shared_bytes']} shared bytes, {fields['local_bytes']} reported local bytes.")
    failed_tests = env["gates"]["cpu"].get("failed_workspace_tests", [])
    if failed_tests:
        lines.append("Workspace failure: " + ", ".join(f"`{name}`" for name in failed_tests) + ".")
    first_opcode = env["gates"]["cpu"].get("first_unexpected_fp64")
    if first_opcode:
        lines.append(f"The allowlist rejected `{first_opcode['opcode']}` at PTX line {first_opcode['line']}.")
    passed = sum(p["strict_gate"] for p in pairs)
    decision = (f"{passed}/{len(pairs)} pairs passed the strict consumed-work gate; "
                "the 24×10 panel was not launched from this pilot." if passed != len(pairs) else
                "The pilot consumed-work gate passed. The workspace or full CUDA verification gate "
                "was still open, so no development-panel result is attached here."
                if any(env["gates"][key]["state"] != "passed" for key in ("corrected_cpu", "corrected_gpu")) else
                "The pilot consumed-work gate passed; no development panel results are attached here.")
    lines.extend(["", "## Conclusion", "",
                  f"1. Both S0 paths were attempted in {len(pairs)} paired configurations.",
                  "2. Command timings and memory are descriptive observations on the assigned devices.",
                  f"3. {decision}",
                  "4. Pose recovery and native energy values describe the paired pilot only.",
                  "5. No full-panel claim or estimate follows from this pilot.",
                  "", "[Pilot protocol](PILOT.md) · [Environment](environment.json) · [Scalar attempts](attempts.jsonl.xz) · [Checksums](SHA256SUMS)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    artifact = provenance(args.toolchain_root)
    raw = args.toolchain_root / "preview-d-qualification/pilot-v2"
    records, pairs = pilot(raw, artifact["ptx_sha256"])
    env = dict(schema_version="fd-s0-resident-pilot-v1", ptx=artifact, source_seal_sha256=digest(raw / "source.sha256"),
               qualification_source_seal_sha256=digest(raw.parent / "input.sha256"), rust_host_toolchain="1.85.1",
               integrated_host_revision="4eab0e6",
               archived_input_reference_sha256=ARCHIVE,
               pilot_jobs=[3675, 3677], preflight_jobs=[3671, 3673], attempts=records,
               gates=gates(args.toolchain_root, artifact["ptx_sha256"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "RESULTS.md").write_text(report(env, pairs), encoding="utf-8")
    (args.out_dir / "environment.json").write_text(json.dumps(env, sort_keys=True, indent=2, allow_nan=False) + "\n")
    with lzma.open(args.out_dir / "attempts.jsonl.xz", "wt", encoding="utf-8") as stream:
        for row in pairs:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    names = ("RESULTS.md", "environment.json", "attempts.jsonl.xz")
    (args.out_dir / "SHA256SUMS").write_text("".join(f"{digest(args.out_dir / name)}  {name}\n" for name in names))


if __name__ == "__main__":
    main()
