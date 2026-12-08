"""Measure prepared dev poses with a common CPU direct Vina objective (scalar receipts only)."""

import argparse
import hashlib
import json
import lzma
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
STAGE = HERE.parent / "external_comparator_2026-12-08"
sys.path.insert(0, str(STAGE))
import run_stage1
from collect_stage1 import encoded, identity_hash

cmp = run_stage1.comparator
ANCHORS = ("10gs", "1hsg", "1stp", "3ptb")
SENTINELS = {"1k1i", "1tlp", "10gs", "1elb", "1h1p"}
BUDGET = 128
COMMON = ["--scoring", "vina", "--backend", "cpu", "--mode", "direct"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def run(command, timeout=150):
    result = subprocess.run(command, capture_output=True, timeout=timeout)
    require(result.returncode == 0, f"subprocess_exit_{result.returncode}")
    return result.stdout.decode()


def checked_case(directory, files):
    case = cmp.load_case(directory)
    for path in case[0].values():
        require(cmp.digest(path) == files[path.name]["sha256"], "input_digest_mismatch")
    return case


def validate_atoms(atoms, template):
    require(atoms.keys() == template.keys(), "retained_serials_differ")
    require(all(atom[0] == template[i][0] for i, atom in atoms.items()), "retained_name_or_type_differs")


def rmsd(atoms, heavy, reference):
    return math.sqrt(sum(math.dist(reference[i], atoms[i][1]) ** 2 for i in heavy) / len(heavy))


def materialize(case, atoms, directory):
    """Keep prepared chemistry, source order and torsion graph, replacing only coordinates."""
    paths, _, template, _, _ = case
    validate_atoms(atoms, template)
    lines = paths["ligand"].read_text().splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.startswith(("ATOM  ", "HETATM")):
            coords = "".join(f"{v:8.3f}" for v in atoms[int(line[6:11])][1])
            require(len(coords) == 24, "coordinate_field_overflow")
            lines[index] = line[:30] + coords + line[54:]
    ligand = directory / "ligand.pdbqt"
    ligand.write_text("".join(lines))
    require(cmp.parse_poses(ligand)[0][0] == atoms, "transplant_coordinate_mismatch")
    manifest = paths["ligand_manifest"].read_text()
    require(re.findall(r"(?m)^pdbqt (.+)$", manifest) == ["ligand.pdbqt"], "unexpected_ligand_path")
    original = cmp.digest(paths["ligand"])
    require(manifest.count(f"input_sha256 {original}") == 1, "unexpected_source_digest")
    dest = directory / "ligand.fdmol"
    dest.write_text(manifest.replace(f"input_sha256 {original}", f"input_sha256 {cmp.digest(ligand)}"))
    return dest


def measure(fd, case, atoms, directory, rank):
    paths, box, _, heavy, reference = case
    directory.mkdir()
    ligand = materialize(case, atoms, directory) if rank else paths["ligand_manifest"]
    base = ["--receptor", paths["receptor_manifest"], "--ligand", ligand, *COMMON]
    box_args = [v for field in ("center", "size") for v in
                (f"--{field}", ",".join(map(str, box[field])))]
    fixed = dict(line.split(" = ", 1) for line in run([fd, "score-complex", *base, *box_args]).splitlines()
                 if " = " in line)
    out = directory / "minimum"
    run([fd, "minimize", *base, "--box-json", paths["box"], "--optimizer", "opt00",
         "--local-evals", str(BUDGET), "--out-dir", out])
    m = json.loads((out / "manifest.json").read_text())
    require((m["backend"], m["scoring"], m["precision"], m["evaluation_mode"], m["optimizer"],
             m["local_evaluation_limit"]) == ("cpu", "vina", "fp64", "direct", "opt00", BUDGET),
            "objective_configuration_mismatch")
    require(m["box"]["center_angstrom"] == box["center"] and m["box"]["size_angstrom"] == box["size"],
            "objective_box_mismatch")
    for key in ("initial_score", "final_score"):
        require(all(math.isfinite(v) for v in m[key].values()), "nonfinite_energy")
    for field, value in m["initial_score"].items():
        require(abs(float(fixed[field]) - value) <= 1e-9, "fixed_score_initial_mismatch")
    poses = cmp.parse_poses(out / "poses.pdbqt")
    require(len(poses) == 1, "invalid_minimized_pose_count")
    validate_atoms(poses[0][0], case[2])
    return dict(rank=rank, direct_rmsd=rmsd(atoms, heavy, reference),
                minimized_direct_rmsd=rmsd(poses[0][0], heavy, reference),
                feasible=m["final_pose"]["feasible"],
                max_box_violation_angstrom=m["final_pose"]["max_box_violation_angstrom"],
                **{k: m[k] for k in ("initial_score", "final_score", "termination", "local_joint_evaluations",
                                     "local_iterations", "total_evaluations")})


def anchor(target, fd):
    fixtures = BENCH.parent / "fixtures/pdb_complexes"
    files = json.loads((fixtures / "manifest.json").read_text())["complexes"][target]["files"]
    directory = fixtures / target
    case = checked_case(directory, files)
    ref = directory / "vina_reference.json"
    require(cmp.digest(ref) == files[ref.name]["sha256"], "anchor_reference_digest_mismatch")
    upstream = json.loads(ref.read_text())
    require(upstream["vina_version"] == "1.2.7" and upstream["sf_name"] == "vina", "invalid_anchor")
    with tempfile.TemporaryDirectory() as scratch:
        receipt = measure(fd, case, case[2], Path(scratch) / "crystal", 0)
    fields = ("reported_score", "intermolecular", "intramolecular")
    expected = dict(zip(fields, [upstream["score_only"][i] for i in (0, 1, 5)]))
    return dict(type="anchor", target=target, status="measured", ferrumdock_sha256=cmp.digest(fd),
                vina_reference_sha256=cmp.digest(ref), vina_score_only=expected, measurement=receipt,
                fd_minus_vina={k: receipt["initial_score"][k] - v for k, v in expected.items()})


def replay(args, case, original, crystal, signature, directory, row):
    paths, box, template, heavy, reference = case
    engine = row["engine"]
    exe = args.vina if engine == "vina" else args.ferrumdock
    archived = original["pose_verification"]["coordinate_payload_sha256"]
    row["archived_coordinate_payload_sha256"] = archived
    require(original["success"] and original["reference_verified"] and archived
            and original["pose_verification"]["worker_checks_passed"], "original_not_verified")
    require({p.name: cmp.digest(p) for p in paths.values()} == original["inputs"], "original_input_mismatch")
    actual_exe = cmp.digest(exe)
    row.update(replay_binary_sha256=actual_exe, original_binary_sha256=original["tools"][engine]["sha256"])
    if engine == "vina":
        require(actual_exe == row["original_binary_sha256"] and run_stage1.vina_127(run([exe, "--version"]).encode()),
                "vina_binary_mismatch")
    argv, pose = run_stage1.command(engine, exe, paths, box, directory, row["seed"], row["preset"])
    run(argv, original["timeout_seconds"])
    poses = cmp.parse_poses(pose)
    for atoms, _ in poses:
        validate_atoms(atoms, template)
    observed = identity_hash(encoded([[atoms[i][1] for i in heavy] for atoms, _ in poses]))
    row["observed_coordinate_payload_sha256"] = observed
    if observed != archived:
        row["status"] = "hash_mismatch"
        return
    require(len(poses) == original["pose_count"] == len(original["direct_rmsd_by_rank"]), "rank_count_mismatch")
    ranks = []
    for rank, (atoms, _) in enumerate(poses, 1):
        require(abs(rmsd(atoms, heavy, reference) - original["direct_rmsd_by_rank"][rank-1]) < 1e-10,
                "archived_rmsd_mismatch")
        ranks.append(measure(args.ferrumdock, case, atoms, directory / f"rank-{rank}", rank))
    best = min(ranks, key=lambda r: r["final_score"]["search_objective"])
    row.update(status="matched", objective_sha256=signature, ranks=ranks, found_best_rank=best["rank"],
               found_minimized=best["final_score"]["search_objective"],
               crystal_minimized=crystal["final_score"]["search_objective"],
               crystal_minimized_direct_rmsd=crystal["minimized_direct_rmsd"])


def error_label(exc):
    if isinstance(exc, ValueError) and re.fullmatch(r"[a-z0-9_-]+", str(exc)):
        return str(exc)
    return type(exc).__name__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--anchors", action="store_true")
    mode.add_argument("--target")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ferrumdock", required=True, type=Path)
    parser.add_argument("--vina", type=Path)
    parser.add_argument("--replay", action="append", default=[])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    mode_args = set(args.replay)
    if len(mode_args) != len(args.replay) or (mode_args and (args.target not in SENTINELS or
            not mode_args <= {"fd-cpu:low:42", "fd-cpu:high:42", "vina:high:42"})):
        parser.error("requested replay outside predeclared cohort")
    with args.out.open("x") as output:
        def emit(row):
            output.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            output.flush()
        if args.anchors:
            for target in ANCHORS:
                emit(anchor(target, args.ferrumdock))
            return
        manifest = json.loads((BENCH / "panel_v1/manifest.json").read_text())
        target = manifest["targets"].get(args.target, {})
        if target.get("split") != "dev" or not args.data_dir:
            parser.error("registered development target and panel directory required")
        case = checked_case(args.data_dir / "targets" / args.target, target["files"])
        policy = dict(scoring="vina", backend="cpu", precision="fp64", mode="direct", optimizer="opt00",
                      objective="search_objective", local_evals=BUDGET, binary_sha256=cmp.digest(args.ferrumdock),
                      inputs={p.name: cmp.digest(p) for p in case[0].values()})
        signature = identity_hash(encoded(policy))
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            crystal = measure(args.ferrumdock, case, case[2], directory / "crystal", 0)
            emit(dict(type="crystal", target=args.target, status="measured", objective_sha256=signature,
                      policy=policy, measurement=crystal))
            if not args.replay:
                return
            with lzma.open(STAGE / "measure-cpu/runs.jsonl.xz", "rt") as source:
                originals = {(r["engine"], r["preset"], r["seed"]): r for line in source
                             if (r := json.loads(line))["target"] == args.target}
            for selection in args.replay:
                engine, preset, seed = selection.split(":")
                row = dict(type="attempt", target=args.target, engine=engine, preset=preset,
                           seed=int(seed), status="unavailable")
                dest = directory / selection
                dest.mkdir()
                try:
                    replay(args, case, originals[engine, preset, int(seed)], crystal, signature, dest, row)
                except (ValueError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
                    row["reason"] = error_label(exc)
                emit(row)


if __name__ == "__main__":
    main()
