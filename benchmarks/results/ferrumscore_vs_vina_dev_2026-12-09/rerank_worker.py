"""Rank the unchanged #153 c128-s30 development candidates by direct CPU FerrumScore S0."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import lzma
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("full_measure", HERE.parent / "search_vs_scoring_full_2026-12-09/measure.py")
full = module_from_spec(spec)
spec.loader.exec_module(full)
prior, cmp, require = full.prior, full.cmp, full.require
PROFILE = "ferrum-s0-eff-ff-2.2-v1"
TERMS = ("inter_lj_repulsive", "inter_lj_attractive", "inter_steric_barrier",
         "intra_lj_repulsive", "intra_lj_attractive")
SETTING = "c128-s30"
SOURCES = {
    "152": ("cuda_budget_sweep_2026-12-09", "03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208"),
    "153": ("frozen_candidate_rerank_2026-12-09", "23c8ea67c764a9d8e48322158528e356843ed818d0b4df1a63f8b7f01bd4ff60"),
}


def archive(source, target):
    name, digest = SOURCES[source]
    path = HERE.parent / name / "attempts.jsonl.xz"
    require(cmp.digest(path) == digest, "wrong_archive_digest")
    with lzma.open(path, "rt") as stream:
        rows = [r for line in stream if (r := json.loads(line))["target"] == target
                and r["engine"] == "fd-cuda" and r["preset"] == SETTING]
    require(sorted(r["seed"] for r in rows) == list(full.SEEDS), "invalid_archive_shard")
    return {r["seed"]: r for r in rows}


def publish(path, row):
    full.publish(path, (json.dumps(row, allow_nan=False, sort_keys=True) + "\n").encode())


def score(binary, receptor, ligand):
    argv = [binary, "score-complex", "--backend", "cpu", "--mode", "direct", "--scoring", "ferrum-s0",
            "--receptor", receptor, "--ligand", ligand]
    p = subprocess.run(argv, capture_output=True, text=True, timeout=150)
    if p.returncode:
        unsupported = ("unsupported prepared element or metal", "unsupported heavy element")
        raise ValueError("unsupported_s0_element" if any(s in p.stderr for s in unsupported)
                         else f"score_exit_{p.returncode}")
    fields = dict(line.split(" = ", 1) for line in p.stdout.splitlines() if " = " in line)
    require(all(fields[k] == v for k, v in dict(scoring="ferrum-s0", profile_id=PROFILE,
                evaluation_mode="direct", pose="identity", energy_unit="kcal/mol",
                score_direction="lower_is_better").items()), "wrong_score_policy")
    values = {k: float(fields[k]) for k in (*TERMS, "ferrum_physical_score")}
    require(all(math.isfinite(v) for v in values.values()), "nonfinite_score")
    require(math.isclose(sum(values[k] for k in TERMS), values["ferrum_physical_score"],
                         abs_tol=4e-12, rel_tol=1e-14), "inconsistent_s0_terms")
    return values


def measure(args, case, row, archived, reranked, directory):
    target, seed = args.target, row["seed"]
    relative = Path(target) / "fd-cuda"
    receipt = args.source_root / "dock" / relative / f"{seed}.json"
    pose = args.source_root / "poses" / relative / f"{seed}.pdbqt"
    require(cmp.digest(receipt) == archived["dock_receipt_sha256"], "wrong_dock_receipt")
    dock = json.loads(receipt.read_text())
    require(all((r["target"], r["seed"], r["engine"], r["preset"]) == (target, seed, "fd-cuda", SETTING)
                for r in (dock, archived, reranked)), "wrong_frozen_tuple")
    require(dock["status"] == archived["status"] == reranked["archived_dock_status"] == "success" and
            reranked["arm"] == SETTING and reranked["source"] == "152", "wrong_source_status")
    require(row["input_sha256"] == dock["input_sha256"] == archived["input_sha256"], "wrong_prepared_input")
    digest = cmp.digest(pose)
    require(all(r["pose_file_sha256"] == digest for r in (archived, reranked, dock)), "wrong_pose_digest")
    poses = cmp.parse_poses(pose)
    metrics = full.pose_metrics(poses, case)
    for key in ("observed_coordinate_payload_sha256", "full_atom_payload_sha256"):
        require(all(r[key] == metrics[key] for r in (archived, reranked, dock)), "wrong_ranked_payload")
    require(metrics["direct_rmsd_by_rank"] == dock["direct_rmsd_by_rank"] == archived["direct_rmsd_by_rank"]
            == reranked["original_ranked_direct_rmsd"], "wrong_ranked_rmsds")
    row.update(**metrics, pose_file_sha256=digest, dock_receipt_sha256=archived["dock_receipt_sha256"])
    ranks = []
    ids = sorted(case[2])
    for rank, (atoms, _) in enumerate(poses, 1):
        folder = directory / str(rank)
        folder.mkdir()
        ligand = prior.materialize(case, atoms, folder)
        values = score(args.binary, case[0]["receptor_manifest"], ligand)
        heavy_sha = prior.identity_hash(prior.encoded([atoms[i][1] for i in case[3]]))
        full_sha = prior.identity_hash(prior.encoded([[i, *atoms[i][0], *atoms[i][1]] for i in ids]))
        ranks.append(dict(rank=rank, direct_rmsd=metrics["direct_rmsd_by_rank"][rank-1],
                          heavy_coordinate_sha256=heavy_sha, full_atom_payload_sha256=full_sha, **values))
    ordered = sorted(ranks, key=lambda r: (r["ferrum_physical_score"], r["rank"]))
    row.update(ranks=ranks, rank_order=[r["rank"] for r in ordered], status="measured")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--seed", type=int, choices=full.SEEDS)
    for name in ("data-dir", "binary", "private-root", "source-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    targets = json.loads((prior.BENCH / "panel_v1/manifest.json").read_text())["targets"]
    require(targets.get(args.target, {}).get("split") == "dev", "unregistered_target")
    case = prior.checked_case(args.data_dir / "targets" / args.target, targets[args.target]["files"])
    old, frozen = archive("152", args.target), archive("153", args.target)
    policy = dict(scoring="ferrum-s0", profile_id=PROFILE, backend="cpu", precision="fp64", mode="direct",
                  objective="ferrum_physical_score", binary_sha256=cmp.digest(args.binary),
                  input_sha256={p.name: cmp.digest(p) for p in case[0].values()},
                  source_152_sha256=SOURCES["152"][1], source_153_sha256=SOURCES["153"][1])
    if "SLURM_JOB_ID" in os.environ:
        require(len(os.sched_getaffinity(0)) == 1 and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
                "cpu_affinity_or_visibility")
        job = os.environ["SLURM_JOB_ID"]
        env = dict(target=args.target, job_id=job, array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID"),
                   task_id=os.environ.get("SLURM_ARRAY_TASK_ID"), cpu_threads=1, cuda_visible_devices="",
                   cpu_model=next(line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text()
                                  .splitlines() if line.startswith("model name")),
                   platform=platform.platform(), python=platform.python_version(), worker_sha256=cmp.digest(Path(__file__)),
                   panel_manifest_sha256=cmp.digest(args.data_dir / "panel_v2_manifest.json"), **policy)
        publish(args.private_root / "environment/rerank" / f"{args.target}-{job}.json", env)
    for seed in [args.seed] if args.seed is not None else full.SEEDS:
        dest = args.private_root / "rerank" / args.target / f"{seed}.json"
        require(not dest.exists(), "existing_terminal_receipt")
        row = dict(target=args.target, seed=seed, preset=SETTING, ranks=[], rank_order=[],
                   status="failure", reason=None, **policy)
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                measure(args, case, row, old[seed], frozen[seed], Path(tmp))
            except subprocess.TimeoutExpired:
                row.update(status="timeout", reason="score_timeout")
            except (OSError, TypeError, ValueError, KeyError) as exc:
                row["reason"] = prior.error_label(exc)
        row["wall_seconds"] = time.monotonic() - start
        publish(dest, row)


if __name__ == "__main__":
    main()
