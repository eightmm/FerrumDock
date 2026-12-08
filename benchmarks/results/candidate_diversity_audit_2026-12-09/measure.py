#!/usr/bin/env python3
"""Capture private host-candidate traces for the frozen CUDA 128×30 replay."""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
SWEEP = HERE.parent / "cuda_budget_sweep_2026-12-09"
sys.path.insert(0, str(SWEEP))
from sweep_worker import TIMEOUT, command, execution, full, native_scores, prior, require


CHAINS = 128
STEPS = 30
PRESET = "c128-s30"
PREFIX = b"FD_RESIDENT_MC_AUDIT\t"
MAX_TRACE_BYTES = 64 * 1024 * 1024
MAX_EVENT_BYTES = 1024 * 1024


def archived_attempts(targets):
    spec = importlib.util.spec_from_file_location("sweep_analysis", SWEEP / "analyze.py")
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    archive, digest = sweep.verify_archive(SWEEP, "attempts.jsonl.xz")
    expected = {(target, seed) for target in targets for seed in full.SEEDS}
    rows = {}
    for row in sweep.full.diagnostic.read_jsonl(archive):
        if row["engine"] != "fd-cuda" or row["preset"] != PRESET:
            continue
        key = row["target"], row["seed"]
        require(key in expected and key not in rows, "invalid_archived_attempt")
        require(row["status"] == "success" and row["chains"] == CHAINS and row["steps"] == STEPS,
                "invalid_archived_budget")
        rows[key] = row
    require(rows.keys() == expected, "incomplete_archived_setting")
    return rows, digest


def collect_events(source, destination):
    payload = bytearray()
    kinds = []
    control = {}
    reason = None
    with source.open("rb") as stream:
        for line in stream:
            if not line.startswith(PREFIX):
                continue
            data = line[len(PREFIX):].rstrip(b"\r\n")
            if len(data) > MAX_EVENT_BYTES or len(payload) + len(data) + 1 > MAX_TRACE_BYTES:
                reason = "candidate_trace_exceeds_limit"
                break
            try:
                event = json.loads(data)
            except (ValueError, UnicodeError):
                reason = "invalid_candidate_trace_event"
                break
            if not isinstance(event, dict) or event.get("kind") not in ("header", "candidate", "chunk", "final"):
                reason = "invalid_candidate_trace_event"
                break
            kind = event["kind"]
            kinds.append(kind)
            if kind != "candidate":
                control.setdefault(kind, []).append(event)
            payload.extend(data + b"\n")
    if payload:
        full.publish(destination, payload)
    return kinds, control, reason


def replay_parity(archived, measured):
    rmsds = measured["direct_rmsd_by_rank"]
    original = archived["direct_rmsd_by_rank"]
    result = {
        "heavy_coordinates": measured["observed_coordinate_payload_sha256"]
        == archived["observed_coordinate_payload_sha256"],
        "rmsd": len(rmsds) == len(original) and all(
            math.isclose(a, b, abs_tol=1e-10, rel_tol=0) for a, b in zip(rmsds, original)
        ),
        "effort": measured["effort"] == archived["effort"],
    }
    return result | {"exact": all(result.values())}


def measure(binary, case, archived, archive_digest, seed, output):
    compare = full.cmp
    row = dict(
        schema="fd-resident-mc-candidate-audit-v1", target=archived["target"], seed=seed,
        engine="fd-cuda", preset=PRESET, chains=CHAINS, steps=STEPS,
        status="failure", reason=None, exit_code=None, wall_seconds=None,
        timeout_seconds=TIMEOUT, trace_present=False, trace_event_count=0,
        events_sha256=None, pose_file_sha256=None, pose_count=0, direct_rmsd_by_rank=[],
        top1_direct=None, top9_direct=None, source_archive_sha256=archive_digest,
        binary_sha256=compare.digest(binary), input_sha256=archived["input_sha256"],
        archived={name: archived[name] for name in (
            "observed_coordinate_payload_sha256", "direct_rmsd_by_rank", "effort", "wall_seconds",
            "binary_sha256", "pose_count", "top1_direct", "top9_direct",
        )},
        parity=dict(heavy_coordinates=None, rmsd=None, effort=None, exact=False),
    )
    args = SimpleNamespace(ferrumdock=binary, chains=CHAINS, steps=STEPS)
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        argv, pose = command(args, case, scratch, seed)
        argv.append("--audit-resident-mc-candidates")
        stderr = scratch / "stderr"
        with stderr.open("wb") as stream:
            start = time.monotonic()
            try:
                proc = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=stream, timeout=TIMEOUT, check=False)
                row["exit_code"] = proc.returncode
                if proc.returncode:
                    row["reason"] = f"subprocess_exit_{proc.returncode}"
            except subprocess.TimeoutExpired:
                row.update(status="timeout", reason="timeout")
            except OSError:
                row["reason"] = "subprocess_launch_failed"
            finally:
                row["wall_seconds"] = time.monotonic() - start
        try:
            events = output / "events.jsonl"
            kinds, control, trace_error = collect_events(stderr, events)
            if trace_error:
                row["trace_error"] = trace_error
            if kinds:
                row.update(trace_present=True, trace_event_count=len(kinds), events_sha256=compare.digest(events))
            if row["exit_code"] == 0:
                out = pose.parent
                manifest = json.loads((out / "manifest.json").read_text())
                row.update(execution(manifest, CHAINS, STEPS, seed))
                config = manifest["configuration"]
                require(config["rmsd_metric"] == "direct" and config["rmsd_cutoff_angstrom"] == 2,
                        "rmsd_selection_policy_mismatch")
                row["configuration"].update(rmsd_metric="direct", rmsd_cutoff_angstrom=2)
                poses = compare.parse_poses(pose)
                metrics = full.pose_metrics(poses, case)
                require(row["effort"]["num_modes_written"] == len(poses), "pose_count_mismatch")
                native = native_scores(out / "scores.tsv", poses)
                retained = output / "poses.pdbqt"
                full.publish(retained, pose.read_bytes())
                row.update(**metrics, native_reported_score_by_rank=native,
                           pose_file_sha256=compare.digest(retained))
                row["parity"] = replay_parity(archived, row)
                require(not trace_error, trace_error)
                require(kinds, "missing_candidate_trace")
                require(kinds[0] == "header" and kinds[-1] == "final"
                        and kinds.count("header") == kinds.count("final") == 1,
                        "incomplete_candidate_trace")
                header, final = control["header"][0], control["final"][0]
                serials = header["heavy_serials"]
                require(header["version"] == 1 and len(serials) == len(case[3])
                        and set(serials) == set(case[3]), "candidate_trace_heavy_identity_mismatch")
                require([chunk["steps"] for chunk in control.get("chunk", [])] == [1, 1, 28],
                        "candidate_trace_snapshot_schedule_mismatch")
                require((final["cutoff"], final["capacity"], final["energy_window"], final["max_modes"],
                         len(final["kept_ids"])) == (2, 64, None, 9, len(poses)),
                        "candidate_trace_final_policy_mismatch")
                row["status"] = "success"
        except (OSError, KeyError, TypeError, ValueError) as exc:
            if row["reason"] is None:
                row["reason"] = prior.error_label(exc)
    full.publish(output / "receipt.json", (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--ferrumdock", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=full.SEEDS, action="append")
    args = parser.parse_args()
    os.umask(0o077)
    targets = (prior.STAGE / "targets.txt").read_text().split()
    if len(set(targets)) != len(targets) or len(targets) != 24 or args.target not in targets:
        parser.error("expected a target in the frozen 24-target roster")
    seeds = args.seed or full.SEEDS
    if len(seeds) != len(set(seeds)):
        parser.error("duplicate seed")
    panel = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"]
    files = panel[args.target]["files"]
    require(panel[args.target]["split"] == "dev", "target_not_development")
    case = prior.checked_case(args.data_dir / "targets" / args.target, files)
    rows, digest = archived_attempts(targets)
    inputs = {path.name: files[path.name]["sha256"] for path in case[0].values()}
    binary = args.ferrumdock.resolve(strict=True)
    for seed in seeds:
        archived = rows[args.target, seed]
        require(archived["input_sha256"] == inputs, "original_input_mismatch")
        output = args.private / args.target / str(seed)
        output.mkdir(parents=True, exist_ok=False)
        measure(binary, case, archived, digest, seed, output)


if __name__ == "__main__":
    main()
