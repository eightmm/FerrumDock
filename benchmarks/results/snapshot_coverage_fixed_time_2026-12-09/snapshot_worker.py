#!/usr/bin/env python3
"""Capture a one-proposal diagnostic stream alongside unchanged native selection."""

import argparse
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import time
from types import SimpleNamespace

from prepare import PRIOR, cohort


AUDIT = runpy.run_path(str(PRIOR / "measure.py"))
REPLAY = runpy.run_path(str(PRIOR / "analyze.py"))
full = AUDIT["full"]
prior = AUDIT["prior"]
require = AUDIT["require"]
PREFIX = AUDIT["PREFIX"]
TRACE_LIMIT = AUDIT["MAX_TRACE_BYTES"]
EVENT_LIMIT = AUDIT["MAX_EVENT_BYTES"]
TIMEOUT = AUDIT["TIMEOUT"]


def collect_trace(source, destination):
    data = bytearray()
    events = []
    reason = None
    with source.open("rb") as stream:
        for line in stream:
            if not line.startswith(PREFIX):
                continue
            payload = line[len(PREFIX):].rstrip(b"\r\n")
            if len(payload) > EVENT_LIMIT or len(data) + len(payload) + 1 > TRACE_LIMIT:
                reason = "snapshot_trace_exceeds_limit"
                break
            try:
                event = json.loads(payload)
                require(isinstance(event, dict) and event.get("kind") in {
                    "header", "candidate", "chunk", "final", "observation", "observed_step",
                }, "invalid_snapshot_event")
            except (ValueError, UnicodeError):
                reason = "invalid_snapshot_event"
                break
            data.extend(payload + b"\n")
            events.append(event)
    if data:
        full.publish(destination, data)
    return events, reason


def observation_summary(events, reference, serials):
    crystal = [reference[serial] for serial in serials]
    steps = []
    count = 0
    near = {}
    best = None
    for event in events:
        kind = event["kind"]
        if kind not in {"observed_step", "observation"}:
            continue
        step = len(steps)
        require(type(event["step"]) is int and event["step"] == step and step <= 30,
                "unexpected_snapshot_boundary")
        if kind == "observed_step":
            steps.append(step)
            continue
        require(event["role"] in {"current", "best"} and type(event["chain_id"]) is int
                and 0 <= event["chain_id"] < 128 and type(event["proposal_index"]) is int,
                "invalid_observation_identity")
        require(math.isfinite(event["objective"]), "invalid_observation_objective")
        positions = event["heavy_coords"]
        require(len(positions) == len(crystal) and all(len(position) == 3 and
                all(math.isfinite(value) for value in position) for position in positions),
                "invalid_observation_coordinates")
        rounded = [tuple(round(value, 3) for value in position) for position in positions]
        rmsd = REPLAY["direct_rmsd"](rounded, crystal)
        best = rmsd if best is None else min(best, rmsd)
        count += 1
        if rmsd <= 2:
            near[step] = near.get(step, 0) + 1
    require(steps == list(range(31)) and count > 0, "incomplete_fine_snapshot_trace")
    return dict(observed_steps=steps, observations=count, near_native_observations=sum(near.values()),
                near_native_by_step=near, first_near_native_step=min(near, default=None),
                best_observed_direct_rmsd_angstrom=best)


def measure(binary, case, original, coarse_original, cohort_row, archive_digest, cohort_digest, output):
    row = dict(schema="fd-resident-mc-snapshots-v1", **cohort_row, engine="fd-cuda",
               preset="c128-s30", chains=128, steps=30, status="failure", reason=None,
               exit_code=None, wall_seconds=None, timeout_seconds=TIMEOUT,
               source_archive_sha256=archive_digest, cohort_sha256=cohort_digest,
               binary_sha256=full.cmp.digest(binary), events_sha256=None, trace_event_count=0,
               pose_file_sha256=None, source_ranked_pose_sha256=original["observed_coordinate_payload_sha256"],
               source_effort=original["effort"], source_coarse_ingress_sha256=coarse_original["shared_ingress_sha256"],
               source_coarse_near_native_count=coarse_original["ingress_near_native_count"])
    with tempfile.TemporaryDirectory() as scratch:
        args = SimpleNamespace(ferrumdock=binary, chains=128, steps=30)
        argv, pose = AUDIT["command"](args, case, Path(scratch), row["seed"])
        argv += ["--audit-resident-mc-candidates", "--audit-resident-mc-every-step"]
        stderr = Path(scratch) / "stderr"
        with stderr.open("wb") as stream:
            start = time.monotonic()
            try:
                proc = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=stream,
                                      timeout=TIMEOUT, check=False)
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
            events_path = output / "events.jsonl"
            events, trace_error = collect_trace(stderr, events_path)
            if events:
                row.update(trace_event_count=len(events), events_sha256=full.cmp.digest(events_path))
            if trace_error:
                row["trace_error"] = trace_error
            if row["exit_code"] == 0:
                require(not trace_error, trace_error)
                manifest = json.loads((pose.parent / "manifest.json").read_text())
                row.update(AUDIT["execution"](manifest, 128, 30, row["seed"]))
                cfg = manifest["configuration"]
                require(cfg["rmsd_metric"] == "direct" and cfg["rmsd_cutoff_angstrom"] == 2,
                        "rmsd_selection_policy_mismatch")
                require(cfg["rng_policy"] == "pcg32-device-splitmix-v1", "rng_policy_mismatch")
                row["configuration"]["rng_policy"] = cfg["rng_policy"]
                poses = full.cmp.parse_poses(pose)
                row.update(full.pose_metrics(poses, case))
                require(row["effort"]["num_modes_written"] == len(poses), "pose_count_mismatch")
                retained = output / "poses.pdbqt"
                full.publish(retained, pose.read_bytes())
                row["pose_file_sha256"] = full.cmp.digest(retained)
                row["parity"] = AUDIT["replay_parity"](original, row)
                row["top1_heavy_coordinate_payload_sha256"] = prior.identity_hash(
                    prior.encoded([poses[0][0][serial][1] for serial in case[3]]))
                coarse = [event for event in events if event["kind"] not in {"observation", "observed_step"}]
                require(events and events[0]["kind"] == "header" and events[-1]["kind"] == "final",
                        "missing_snapshot_trace_envelope")
                result = REPLAY["replay"](coarse, case[4])
                REPLAY["verify_native_matches_trace"](retained, case, row, result)
                row.update(coarse_ingress_sha256=result["shared_ingress_sha256"],
                           coarse_ingress_near_native_count=result["ingress_near_native_count"],
                           coarse_ingress_match=result["shared_ingress_sha256"] == row["source_coarse_ingress_sha256"])
                row.update(observation_summary(events, case[4], result["header_serials"]))
                row["status"] = "success"
        except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
            if row["reason"] is None:
                row["reason"] = prior.error_label(exc)
    full.publish(output / "receipt.json", (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--ferrumdock", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    payload = args.cohort.read_bytes()
    selection = json.loads(payload)
    require(selection == cohort(), "cohort_does_not_match_frozen_sampling")
    require(args.target in selection["target_order"], "target_not_development")
    archived, digest = AUDIT["archived_attempts"](selection["target_order"])
    with lzma.open(PRIOR / "live_attempts.jsonl.xz", "rt") as stream:
        previous = {}
        for line in stream:
            row = json.loads(line)
            previous[row["target"], row["seed"]] = row
    files = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"][args.target]
    require(files["split"] == "dev", "target_not_development")
    case = prior.checked_case(args.data_dir / "targets" / args.target, files["files"])
    inputs = {path.name: files["files"][path.name]["sha256"] for path in case[0].values()}
    binary = args.ferrumdock.resolve(strict=True)
    cohort_digest = hashlib.sha256(payload).hexdigest()
    for selected in selection["attempts"]:
        if selected["target"] != args.target:
            continue
        key = args.target, selected["seed"]
        original = archived[key]
        require(original["input_sha256"] == inputs, "original_input_mismatch")
        require(original["observed_coordinate_payload_sha256"] == previous[key]["archive_ordered_pose_sha256"]
                and original["effort"] == previous[key]["effort"], "historical_archive_mismatch")
        output = args.private / args.target / str(selected["seed"])
        output.mkdir(parents=True, exist_ok=False)
        measure(binary, case, original, previous[key], selected, digest, cohort_digest, output)


if __name__ == "__main__":
    main()
