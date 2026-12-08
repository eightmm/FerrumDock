"""Collect verified scalar provenance for the frozen-candidate CPU probes."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

from prepare_bundles import SOURCES


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent / "external_comparator_2026-12-08"
spec = spec_from_file_location("full_environment", HERE.parent /
                              "search_vs_scoring_full_2026-12-09/collect_environment.py")
full = module_from_spec(spec)
spec.loader.exec_module(full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build = json.loads((args.build / "environment.json").read_text())
    if len(build.pop("affinity")) != 1:
        raise ValueError("build was not pinned to one CPU")
    build_job = build["slurm_job_id"]
    host = build.pop("host")
    rows = full.accounting([build_job, args.job], host)
    targets = (STAGE / "targets.txt").read_text().splitlines()
    expected = {f"{args.job}_{index}" for index in range(len(targets))}
    if set(rows) != expected | {build_job} or any(row["allocated_gpus"] for row in rows.values()):
        raise ValueError("accounting differs from the planned CPU-only shards")
    workers = []
    for index, target in enumerate(targets):
        key = f"{args.job}_{index}"
        env = json.loads((args.private / "environment" / f"{key}.json").read_text())
        if ((env["target"], env["slurm_array_job_id"], env["slurm_array_task_id"]) != (target, args.job, str(index))
                or env["bound_logical_cpus"] != 1 or env["ferrumdock_sha256"] != build["ferrumdock_sha256"]):
            raise ValueError(f"{key}: CPU worker environment differs from the plan")
        workers.append({**env, **rows[key]})
    archives = {name: json.loads(path.read_text())["private_evidence_bundle"] for name, path in SOURCES.items()}
    record = {
        "schema": "fd-frozen-rerank-environment-v1",
        "build": {**build, **rows[build_job]},
        "probe": {"slurm_array_job_id": args.job, "placement_matches_build": True,
                  "workers_at_once_limit": 6, "cpu_bind": "threads", "shards": workers},
        "source_private_candidate_bundles": archives,
        "frozen_panel_v2_manifest_sha256": full.PANEL_V2_SHA256,
        "submit_source_sha256": full.receipt_hashes(args.seal),
        "minimization": {"scoring": "vina", "backend": "cpu", "precision": "fp64", "mode": "direct",
                         "optimizer": "opt00", "local_evals": 128,
                         "ranking_energy": "final_score.intermolecular"},
    }
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
