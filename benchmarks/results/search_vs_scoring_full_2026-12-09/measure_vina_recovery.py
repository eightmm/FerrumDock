"""Recover an archived Vina success after its primary replay timed out, using a separate 210 s run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import measure as full

PRIMARY_CAP = 150
RECOVERY_CAP = 210


def eligible(primary, original, key):
    full.require(all(primary[k] == key[k] == original[k] for k in key), "wrong_primary_key")
    full.require(original["success"] and original["reference_verified"]
                 and original["pose_verification"]["worker_checks_passed"], "original_not_verified")
    archived = original["pose_verification"]["coordinate_payload_sha256"]
    full.require(archived and primary["archived_coordinate_payload_sha256"] == archived
                 and primary["archived_success"] is True, "primary_archive_mismatch")
    full.require(primary["type"] == "dock" and primary["status"] == primary["reason"] == "timeout"
                 and primary["timeout_seconds"] == original["timeout_seconds"] == PRIMARY_CAP
                 and primary["pose_file_sha256"] is None, "ineligible_primary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--seed", type=int, choices=full.SEEDS, required=True)
    for name in ("data-dir", "ferrumdock", "vina", "private-root", "primary-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.engine = "vina"
    recovery = args.private_root.resolve()
    primary_root = args.primary_root.resolve()
    full.require(not recovery.is_relative_to(primary_root) and not primary_root.is_relative_to(recovery),
                 "overlapping_receipt_roots")
    targets = json.loads((full.prior.BENCH / "panel_v1/manifest.json").read_text())["targets"]
    full.require(targets.get(args.target, {}).get("split") == "dev", "registered_dev_target_required")
    key = dict(target=args.target, engine="vina", preset="high", seed=args.seed)
    original = full.archive_rows(args.target, "vina")[args.seed]
    primary_bytes = (primary_root / "dock" / args.target / "vina" / f"{args.seed}.json").read_bytes()
    primary = json.loads(primary_bytes)
    eligible(primary, original, key)
    recovery_meta = dict(primary_dock_sha256=hashlib.sha256(primary_bytes).hexdigest(),
                         primary_status="timeout", primary_timeout_seconds=PRIMARY_CAP,
                         archived_timeout_seconds=PRIMARY_CAP, recovery_timeout_seconds=RECOVERY_CAP)
    case = full.prior.checked_case(args.data_dir / "targets" / args.target, targets[args.target]["files"])
    policy = dict(scoring="vina", backend="cpu", precision="fp64", mode="direct", optimizer="opt00",
                  objective="search_objective", local_evals=full.prior.BUDGET, binary_sha256=full.cmp.digest(args.ferrumdock),
                  inputs={p.name: full.cmp.digest(p) for p in case[0].values()})
    full.require(primary["input_sha256"] == policy["inputs"] == original["inputs"], "primary_inputs_mismatch")
    full.require(primary["binary_sha256"] == full.cmp.digest(args.vina) == original["tools"]["vina"]["sha256"],
                 "primary_vina_binary_mismatch")
    for stage in ("dock", "probe"):
        full.require(not full.receipt_path(args, stage, args.seed).exists(), "recovery_receipt_already_exists")
    for stage in ("dock", "probe"):
        row = dict(**key, **recovery_meta, type=stage, status="failure", reason=None)
        with tempfile.TemporaryDirectory() as scratch:
            try:
                if stage == "dock":
                    row.update(full.new_dock(original), timeout_seconds=RECOVERY_CAP)
                    full.dock(args, case, policy, original, row, Path(scratch))
                    row["archived_heavy_hash_matched"] = (
                        row["observed_coordinate_payload_sha256"] == row["archived_coordinate_payload_sha256"])
                else:
                    full.probe(args, case, policy, row, Path(scratch))
            except subprocess.TimeoutExpired:
                row.update(status="timeout", reason="timeout")
            except (OSError, KeyError, ValueError, TypeError) as exc:
                row.update(status="failure", reason=full.prior.error_label(exc))
        if stage == "dock" and "argv" in row:
            full.require(row["argv"] == primary["argv"], "recovery_command_mismatch")
        full.publish(full.receipt_path(args, stage, args.seed),
                     (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
