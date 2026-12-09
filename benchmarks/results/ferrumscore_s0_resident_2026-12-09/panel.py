"""Run one target of the frozen development panel with resident CUDA S0."""
import argparse
import json
import os
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
PILOT = runpy.run_path(str(HERE / "pilot.py"))
S0, full, prior, require = (PILOT[k] for k in ("S0", "full", "prior", "require"))
GPU = "NVIDIA GeForce RTX 5070 Ti"
SEEDS = tuple(range(42, 52))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(24), required=True)
    parser.add_argument("--ptx-sha256", required=True)
    for name in ("ferrumdock", "binary-seal", "panel", "output", "source-seal"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    digest = PILOT["digest"]
    require(re.fullmatch("[0-9a-f]{64}", args.ptx_sha256), "invalid_expected_ptx")
    require(args.ferrumdock.is_absolute() and os.access(args.ferrumdock, os.X_OK), "invalid_ferrumdock")
    binary_sha = digest(args.ferrumdock)
    require(PILOT["matches_binary_seal"](args.binary_seal, args.ferrumdock, binary_sha), "binary_seal_mismatch")
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get("SLURM_CPUS_PER_TASK") == "1",
            "one_slurm_bound_cpu_required")
    require(os.environ.get("CUDA_CACHE_PATH"), "dedicated_cuda_cache_required")
    gpu = S0["assigned_gpu"]()
    require(gpu["name"] == GPU and gpu["compute_capability"] == "12.0", "wrong_assigned_gpu")
    targets = (prior.STAGE / "targets.txt").read_text().split()
    require(len(targets) == len(set(targets)) == 24, "invalid_archived_target_count")
    args.target = target = targets[args.shard]
    meta = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"][target]
    require(meta["split"] == "dev", "not_development_target")
    case = prior.checked_case(args.panel / "targets" / target, meta["files"])
    inputs = {path.name: digest(path) for path in case[0].values()}
    audit = runpy.run_path(str(HERE.parent / "candidate_diversity_audit_2026-12-09/measure.py"))
    archived, archive_sha = audit["archived_attempts"](targets)
    require(archive_sha == PILOT["ARCHIVE"] and all(archived[target, seed]["input_sha256"] == inputs
            for seed in SEEDS), "archived_panel_input_mismatch")
    root = args.output / target
    root.mkdir(parents=True, exist_ok=False)
    policy = dict(target=target, shard=args.shard, seeds=list(SEEDS), job=os.environ["SLURM_ARRAY_JOB_ID"],
                  gpu={k: gpu[k] for k in ("name", "driver", "compute_capability", "memory_mib", "binding_method")},
                  allocated_logical_cpus=1, binary_sha256=binary_sha, ptx_sha256=args.ptx_sha256,
                  input_sha256=inputs, reference_archive_sha256=archive_sha, source_seal_sha256=digest(args.source_seal),
                  panel_manifest_sha256=digest(args.panel / "panel_v2_manifest.json"),
                  rm_profiling_admin_only=PILOT["profiling_admin_only"]())
    publish = S0["write_json"]
    publish(root / "environment.json", policy)
    for rank, seed in enumerate(SEEDS):
        dest = root / str(seed)
        dest.mkdir()
        PILOT["measured"](args, case, "resident", 128, 30, rank, gpu, binary_sha, dest,
                          seed=seed, cache_state="fresh" if rank == 0 else "reused")



if __name__ == "__main__":
    main()
