#!/usr/bin/env python3
"""Run canonical PoseBusters v2 docking and evaluate RMSD + PoseBusters redock validity.

Reads a prepared_manifest.json (308 planned targets), preserves every planned
target x seed row in official denominators (including prep_failed, missing_source,
dock_failed, and timeout), reuses benchmarks/run_external_panel.py symmetry RMSD
helpers (never calling compare_engines.load_case since ligand_start_conf differs
from crystal reference coords), reconstructs full-bond-order predicted SDF poses
from ligand_graph_map.json, and runs PoseBusters(config='redock') via a persistent
worker so import overhead is paid once per invocation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import datetime
import fcntl
import hashlib
import json
import lzma
from numbers import Integral, Real
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
import compare_engines as ce  # noqa: E402
import run_external_panel as rep  # noqa: E402

RMSD_THRESHOLD = 2.0
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def _torsion_stratum(row: dict) -> str:
    return str(row.get("torsion_stratum") or "unknown")


def _load_target_geometry(target_dir: Path) -> tuple[dict, list[int], dict[int, tuple[float, float, float]], dict]:
    """Load template atoms, heavy serials, reference crystal coords, and graph map without crystal start check."""
    lig_poses = ce.parse_poses(target_dir / "ligand.pdbqt")
    if len(lig_poses) != 1:
        raise ValueError(f"expected one starting pose in {target_dir / 'ligand.pdbqt'}")
    template = lig_poses[0][0]
    ref_rows = json.loads((target_dir / "crystal_ligand_heavy.json").read_text(encoding="utf-8"))
    heavy = sorted(int(r["serial"]) for r in ref_rows)
    reference = {int(r["serial"]): tuple(float(v) for v in r["coords"]) for r in ref_rows}
    graph_map = json.loads((target_dir / "ligand_graph_map.json").read_text(encoding="utf-8"))
    return template, heavy, reference, graph_map


def _build_pred_sdf(
    poses_pdbqt: Path,
    graph_map: dict,
    out_sdf: Path,
    max_modes: int = 9,
) -> int:
    """Transfer docked heavy-atom coordinates onto the reference bond/formal-charge scaffold and re-add Hs."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    ref_mol = Chem.MolFromMolFile(graph_map["ref_sdf"], sanitize=True, removeHs=False)
    if ref_mol is None:
        raise ValueError(f"cannot read reference SDF {graph_map['ref_sdf']}")
    ref_heavy_template = Chem.RemoveHs(ref_mol)
    # Map full ref_mol atom index -> index in Chem.RemoveHs(ref_mol).
    full_to_heavy_idx = {}
    heavy_pos = 0
    for idx, atom in enumerate(ref_mol.GetAtoms()):
        if atom.GetAtomicNum() > 1:
            full_to_heavy_idx[idx] = heavy_pos
            heavy_pos += 1
    serial_to_heavy_idx = {
        int(serial): full_to_heavy_idx[int(ref_idx)]
        for serial, ref_idx in graph_map["heavy_serial_to_ref_atom_idx"].items()
    }

    poses = ce.parse_poses(poses_pdbqt)[:max_modes]
    writer = Chem.SDWriter(str(out_sdf))
    written = 0
    try:
        for atoms, _score in poses:
            mol_copy = Chem.Mol(ref_heavy_template)
            conf = mol_copy.GetConformer()
            for serial, h_idx in serial_to_heavy_idx.items():
                _, xyz = atoms[serial]
                conf.SetAtomPosition(h_idx, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
            mol_h = Chem.AddHs(mol_copy, addCoords=True)
            writer.write(mol_h)
            written += 1
    finally:
        writer.close()
    return written


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binary_check(value) -> bool | None:
    """Never treat a missing/NaN/string result as a successful binary check."""
    if isinstance(value, bool):
        return value
    cls = type(value)
    if cls.__module__ == "numpy" and cls.__name__ in ("bool_", "bool"):
        return bool(value)
    if isinstance(value, Real) and value in (0, 1):
        return bool(value)
    return None


def _required_pb_columns(pb) -> tuple[list[str], str]:
    # The installed redock config declares chosen binary outputs. Use its
    # rename/suffix contract rather than a stale hand-maintained column list.
    # See upstream PoseBusters._make_table and _collect_in_table.
    checks = []
    rmsd = []
    for module in pb.config["modules"]:
        for key in module.get("chosen_binary_test_output", []):
            name = module.get("rename_outputs", {}).get(
                key, key + module.get("rename_suffix", "")
            ).lower().replace(" ", "_")
            (rmsd if module["function"] == "rmsd" else checks).append(name)
    if not checks or len(set(checks)) != len(checks) or len(rmsd) != 1 or rmsd[0] in checks:
        raise ValueError("unexpected PoseBusters redock binary-check contract")
    return checks, rmsd[0]


def _evaluate_pb_df(pb, pred_sdf: Path, ref_sdf: Path, rec_pdb: Path) -> list[dict]:
    required, rmsd_column = _required_pb_columns(pb)
    df = pb.bust(str(pred_sdf), str(ref_sdf), str(rec_pdb))
    if len(set(df.columns)) != len(df.columns):
        raise ValueError("duplicate PoseBusters output columns")
    indexed = {}
    for index, ser in df.iterrows():
        if not isinstance(index, tuple) or not isinstance(index[-1], Integral):
            raise ValueError("PoseBusters output must identify the SDF pose position")
        position = int(index[-1])
        if position < 0 or position in indexed:
            raise ValueError("invalid or duplicate PoseBusters pose position")
        checks = {str(col): _binary_check(val) for col, val in ser.items()}
        failed = sorted(k for k in required if checks.get(k) is not True)
        missing = sorted(k for k in required if checks.get(k) is None)
        indexed[position] = {
            "pb_valid": not failed,
            "pb_rmsd_le_2": checks.get(rmsd_column),
            "pb_failed_checks": failed,
            "pb_missing_checks": missing,
        }
    if sorted(indexed) != list(range(len(indexed))):
        raise ValueError("non-contiguous PoseBusters pose positions")
    return [indexed[i] for i in range(len(indexed))]


class PoseBustersWorker:
    """Persistent PoseBusters(config='redock') evaluator (in-process or isolated pb-venv subprocess)."""

    def __init__(self, pb_python: Path | None):
        self.pb = None
        self.proc: subprocess.Popen | None = None
        self.pb_version: str | None = None
        if pb_python is None:
            return
        try:
            if pb_python.resolve() == Path(sys.executable).resolve():
                import posebusters
                from posebusters import PoseBusters
                self.pb = PoseBusters(config="redock")
                self.pb_version = posebusters.__version__
                return
        except ImportError:
            pass
        self.proc = subprocess.Popen(
            [str(pb_python), str(Path(__file__).resolve()), "--pb-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        hello = json.loads(self.proc.stdout.readline())
        self.pb_version = hello["posebusters_version"]

    def bust(self, poses_pdbqt: Path, graph_map: dict, tmp_sdf: Path) -> list[dict] | None:
        if self.pb is None and self.proc is None:
            return None
        if self.pb is not None:
            _build_pred_sdf(poses_pdbqt, graph_map, tmp_sdf)
            return _evaluate_pb_df(self.pb, tmp_sdf, Path(graph_map["ref_sdf"]), Path(graph_map["rec_pdb"]))
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        req = {"poses_pdbqt": str(poses_pdbqt), "graph_map": graph_map, "tmp_sdf": str(tmp_sdf)}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"PoseBusters worker exited unexpectedly: {err[:300]}")
        resp = json.loads(line)
        if not resp["ok"]:
            raise RuntimeError(resp["error"])
        return resp["rows"]

    def close(self) -> None:
        if self.proc is not None:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=10)
            self.proc = None


def _run_pb_worker_loop() -> None:
    import posebusters
    from posebusters import PoseBusters

    pb = PoseBusters(config="redock")
    sys.stdout.write(json.dumps({"posebusters_version": posebusters.__version__}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            tmp_sdf = Path(req["tmp_sdf"])
            _build_pred_sdf(Path(req["poses_pdbqt"]), req["graph_map"], tmp_sdf)
            rows = _evaluate_pb_df(pb, tmp_sdf, Path(req["graph_map"]["ref_sdf"]), Path(req["graph_map"]["rec_pdb"]))
            sys.stdout.write(json.dumps({"ok": True, "rows": rows}) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")
        sys.stdout.flush()


@contextlib.contextmanager
def _optional_lock(lock_path: Path | None):
    if lock_path is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _read_manifest_metrics(manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        return {}
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    timing = doc.get("timing_ms") or {}
    search_ms = timing.get("search_ms")
    return {
        "search_seconds": round(float(search_ms) / 1000.0, 5) if isinstance(search_ms, (int, float)) else None,
        "execution": doc.get("execution"),
        "ptx_sha256": doc.get("ptx_sha256") or doc.get("kernel_sha256"),
        "search_precision": doc.get("search_precision"),
        "evaluations": doc.get("evaluations"),
    }


def summarize_records(records: list[dict], expected_pb: bool = True) -> dict:
    """Aggregate planned-denominator endpoints (joint Top-1/Top-9 RMSD+PB-valid, RMSD-only, PB-only, timing)."""
    n_planned = len(records)
    completed = [r for r in records if r["status"] == "completed"]
    by_target: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_target[r["target_id"]].append(r)

    def rate_stats(pred_fn) -> dict:
        hits = sum(1 for r in records if r["status"] == "completed" and pred_fn(r))
        target_rates = [
            (sum(1 for rr in trows if rr["status"] == "completed" and pred_fn(rr)), len(trows))
            for trows in by_target.values()
        ]
        ci = rep.bootstrap_target_cluster_ci(target_rates)
        pct = round(100.0 * hits / n_planned, 2) if n_planned else None
        return {"hits": hits, "planned": n_planned, "pct": pct, "ci95_pct": list(ci) if ci else None}

    walls = [float(r["wall_seconds"]) for r in records if isinstance(r.get("wall_seconds"), (int, float))]
    searches = [float(r["search_seconds"]) for r in completed if isinstance(r.get("search_seconds"), (int, float))]
    pb_fail_counts = Counter()
    for r in completed:
        for chk in r.get("top1_pb_failed_checks") or ():
            pb_fail_counts[chk] += 1

    out = {
        "n_targets": len(by_target),
        "n_planned": n_planned,
        "n_completed": len(completed),
        "n_failed": n_planned - len(completed),
        "status_counts": dict(Counter(r["status"] for r in records)),
        "top1_sym_le_2": rate_stats(lambda r: isinstance(r.get("top1_sym_rmsd"), (int, float)) and r["top1_sym_rmsd"] <= RMSD_THRESHOLD),
        "top9_sym_le_2": rate_stats(lambda r: isinstance(r.get("top9_sym_rmsd"), (int, float)) and r["top9_sym_rmsd"] <= RMSD_THRESHOLD),
        "top1_direct_le_2": rate_stats(lambda r: isinstance(r.get("top1_direct_rmsd"), (int, float)) and r["top1_direct_rmsd"] <= RMSD_THRESHOLD),
        "top1_pb_valid": rate_stats(lambda r: r.get("top1_pb_valid") is True) if expected_pb else None,
        "top1_joint": rate_stats(
            lambda r: isinstance(r.get("top1_sym_rmsd"), (int, float))
            and r["top1_sym_rmsd"] <= RMSD_THRESHOLD
            and r.get("top1_pb_valid") is True
        ) if expected_pb else None,
        "top9_joint": rate_stats(lambda r: r.get("top9_joint") is True) if expected_pb else None,
        "wall_median_s": round(statistics.median(walls), 4) if walls else None,
        "wall_p90_s": round(rep.percentile(walls, 0.90), 4) if walls else None,
        "search_median_s": round(statistics.median(searches), 4) if searches else None,
        "top1_pb_failed_checks": dict(pb_fail_counts.most_common()),
    }
    return out


def aggregate_all(records: list[dict], expected_pb: bool = True) -> dict:
    """Compute overall, non-overlap subset, completed-only subset, and torsion strata summaries."""
    return {
        "overall": summarize_records(records, expected_pb=expected_pb),
        "exact_pdb_nonoverlap": summarize_records(
            [r for r in records if not r.get("exact_pdb_overlap", False)], expected_pb=expected_pb
        ),
        "prepared_only": summarize_records(
            [r for r in records if r["status"] in ("completed", "dock_failed")], expected_pb=expected_pb
        ),
        "by_torsion_stratum": {
            st: summarize_records([r for r in records if r.get("torsion_stratum") == st], expected_pb=expected_pb)
            for st in ("0-2", "3-6", "7-12", "13+", "unknown")
            if any(r.get("torsion_stratum") == st for r in records)
        },
    }


def _evaluate_run_result(
    poses_path: Path,
    template: dict,
    heavy: list[int],
    reference: dict[int, tuple[float, float, float]],
    sym_perms: list[tuple[int, ...]],
    graph_map: dict,
    pb_worker: PoseBustersWorker,
    tmp_sdf: Path,
) -> dict:
    """Evaluate RMSD + PoseBusters redock validity across Top-1..Top-9 without RMSD oracle reranking."""
    measured = rep.evaluate_pdbqt_poses(poses_path, template, heavy, reference, sym_perms)
    # Also compute per-pose symmetry RMSD so Top-9 joint checks require the SAME pose to pass both.
    poses = ce.parse_poses(poses_path)[:9]
    ref_xyz = [reference[s] for s in heavy]
    expected_heavy_set = set(heavy)
    pb_rows = pb_worker.bust(poses_path, graph_map, tmp_sdf)
    if pb_rows is not None and len(pb_rows) != len(poses):
        raise ValueError("PoseBusters row count differs from evaluated pose count")

    top9_joint = False
    top1_pb_valid = pb_rows[0]["pb_valid"] if pb_rows else None
    top1_pb_failed = pb_rows[0]["pb_failed_checks"] if pb_rows else None
    if pb_rows:
        for idx, (atoms, _score) in enumerate(poses):
            if idx >= len(pb_rows):
                break
            out_heavy_serials = [i for i, _ in sorted(atoms.items()) if i in expected_heavy_set]
            if len(out_heavy_serials) != len(heavy):
                continue
            pose_xyz = [atoms[s][1] for s in heavy]
            sym = min(
                sum((ref_xyz[a][k] - pose_xyz[b][k]) ** 2 for a, b in enumerate(perm) for k in range(3))
                for perm in sym_perms
            )
            sym_rmsd = (sym / len(heavy)) ** 0.5
            if sym_rmsd <= RMSD_THRESHOLD and pb_rows[idx]["pb_valid"]:
                top9_joint = True
                break

    measured["top1_pb_valid"] = top1_pb_valid
    measured["top1_pb_failed_checks"] = top1_pb_failed
    measured["pb_pose_checks"] = pb_rows
    measured["top9_joint"] = top9_joint if pb_rows is not None else None
    return measured


def run_benchmark(args: argparse.Namespace) -> dict:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema") != "fd-posebusters-v2-prepared-v1":
        raise ValueError(f"unexpected prepared manifest schema: {manifest.get('schema')!r}")

    targets = manifest["targets"]
    ids = [row["target_id"] for row in targets]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate target IDs in prepared manifest")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be nonempty and unique")
    if not 1 <= args.num_modes <= 9 or args.max_targets < 0:
        raise ValueError("require 1..9 output modes and nonnegative max-targets")
    scope = "smoke" if args.smoke or args.max_targets > 0 else "full_cohort"
    if scope == "full_cohort" and (
        len(targets) != 308 or tuple(args.seeds) != DEFAULT_SEEDS
        or args.skip_pb or args.num_modes != 9
    ):
        raise ValueError("full cohort requires 308 targets, seeds 42..46, nine modes and PB; use --smoke for diagnostics")
    if args.max_targets > 0:
        targets = targets[:args.max_targets]
    if not targets:
        raise ValueError("no selected targets")
    binary_sha256 = _sha256(args.ferrumdock)
    manifest_sha256 = _sha256(args.manifest)

    pb_python = None if args.skip_pb else args.pb_python.resolve()
    records: list[dict] = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "runs.jsonl.xz"
    summary_path = args.out_dir / "summary.json"
    if jsonl_path.exists() or summary_path.exists():
        raise FileExistsError("benchmark receipts already exist; choose a fresh output directory")
    pb_worker = PoseBustersWorker(pb_python)

    try:
        with tempfile.TemporaryDirectory(prefix="fd-pb-run-") as tmp_root:
            tmp_dir = Path(tmp_root)
            for idx, row in enumerate(targets, 1):
                tid = row["target_id"]
                stratum = _torsion_stratum(row)
                prep_status = row["prep_status"]
                input_error = None
                if prep_status == "prepared":
                    try:
                        tdir = Path(row["target_dir"])
                        for name in ("receptor.pdbqt", "receptor.fdmol", "ligand.pdbqt",
                                     "ligand.fdmol", "box.json"):
                            if _sha256(tdir / name) != row["prepared_sha256"][name]:
                                raise ValueError(f"prepared SHA-256 mismatch: {name}")
                        template, heavy, reference, graph_map = _load_target_geometry(tdir)
                        sym_perms, symmetry_status = rep.rdkit_symmetry_permutations(tdir, heavy, reference)
                    except Exception as exc:
                        input_error = str(exc)

                for seed in args.seeds:
                    base = {
                        "target_id": tid,
                        "pdb_id": row["pdb_id"],
                        "ccd_id": row["ccd_id"],
                        "seed": seed,
                        "exact_pdb_overlap": bool(row.get("exact_pdb_overlap", False)),
                        "active_torsions": row.get("active_torsions"),
                        "torsion_stratum": stratum,
                        "prep_status": prep_status,
                        "backend": args.backend,
                        "scoring": args.scoring,
                        "optimizer": args.optimizer,
                        "prepared_sha256": row.get("prepared_sha256"),
                    }
                    if prep_status != "prepared":
                        base["status"] = prep_status
                        base["failure_reason"] = row.get("rejection_reason")
                        records.append(base)
                        continue

                    if input_error is not None:
                        base["status"] = "input_failed"
                        base["failure_reason"] = input_error
                        records.append(base)
                        continue
                    base["symmetry_status"] = symmetry_status
                    run_dir = tmp_dir / f"{tid}_s{seed}"
                    if run_dir.exists():
                        shutil.rmtree(run_dir)
                    cmd = [
                        str(args.ferrumdock.resolve()), "dock",
                        "--backend", args.backend,
                        "--scoring", args.scoring,
                        "--optimizer", args.optimizer,
                        "--receptor", str(tdir / "receptor.fdmol"),
                        "--ligand", str(tdir / "ligand.fdmol"),
                        "--box-json", str(tdir / "box.json"),
                        "--out-dir", str(run_dir),
                        "--seed", str(seed),
                        "--num-modes", str(args.num_modes),
                    ]
                    if args.backend == "cuda" and args.resident_mc:
                        cmd.append("--resident-mc")
                    if args.exhaustiveness:
                        cmd.extend(["--exhaustiveness", str(args.exhaustiveness)])
                    if args.mc_steps:
                        cmd.extend(["--mc-steps", str(args.mc_steps)])
                    if args.local_evals:
                        cmd.extend(["--local-evals", str(args.local_evals)])

                    lock = args.gpu_lock if args.backend == "cuda" else None
                    t0 = time.monotonic()
                    try:
                        with _optional_lock(lock):
                            proc = subprocess.run(
                                cmd, capture_output=True, text=True, timeout=args.timeout_s
                            )
                        wall_s = round(time.monotonic() - t0, 5)
                    except subprocess.TimeoutExpired:
                        base["status"] = "timeout"
                        base["wall_seconds"] = round(time.monotonic() - t0, 5)
                        base["failure_reason"] = f"timeout after {args.timeout_s}s"
                        records.append(base)
                        continue

                    base["wall_seconds"] = wall_s
                    if proc.returncode != 0 or not (run_dir / "poses.pdbqt").is_file():
                        base["status"] = "dock_failed"
                        base["failure_reason"] = (proc.stderr or proc.stdout).strip()[-240:] or f"rc={proc.returncode}"
                        records.append(base)
                        continue

                    try:
                        run_manifest = run_dir / "manifest.json"
                        base["run_manifest_sha256"] = _sha256(run_manifest)
                        base.update(_read_manifest_metrics(run_manifest))
                        tmp_sdf = tmp_dir / f"{tid}_s{seed}_pred.sdf"
                        measured = _evaluate_run_result(
                            run_dir / "poses.pdbqt", template, heavy, reference,
                            sym_perms, graph_map, pb_worker, tmp_sdf,
                        )
                        if tmp_sdf.exists():
                            tmp_sdf.unlink()
                        base.update(measured)
                        base["status"] = "completed"
                    except Exception as exc:
                        base["status"] = "eval_failed"
                        base["failure_reason"] = str(exc)
                    shutil.rmtree(run_dir, ignore_errors=True)
                    records.append(base)
                if idx % 20 == 0 or idx == len(targets):
                    done_ok = sum(1 for r in records if r["status"] == "completed")
                    print(f"[{idx}/{len(targets)}] rows={len(records)} completed={done_ok}", flush=True)
    finally:
        pb_version = pb_worker.pb_version
        pb_worker.close()

    with lzma.open(jsonl_path, "xt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    agg = aggregate_all(records, expected_pb=(pb_python is not None))
    summary = {
        "schema": "fd-posebusters-v2-summary-v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_path": str(args.manifest),
        "manifest_sha256": manifest_sha256,
        "ferrumdock_bin_sha256": binary_sha256,
        "run_scope": scope,
        "selected_target_count": len(targets),
        "full_cohort_target_count": 308,
        "requested_exhaustiveness": args.exhaustiveness,
        "requested_mc_steps": args.mc_steps,
        "requested_local_evals": args.local_evals,
        "num_modes": args.num_modes,
        "timeout_s": args.timeout_s,
        "prep_arm": manifest.get("prep_arm"),
        "ferrumdock_bin": str(args.ferrumdock.resolve()),
        "backend": args.backend,
        "scoring": args.scoring,
        "optimizer": args.optimizer,
        "resident_mc": bool(args.backend == "cuda" and args.resident_mc),
        "seeds": list(args.seeds),
        "posebusters_version": pb_version,
        "aggregates": agg,
    }
    with summary_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    if "--pb-worker" in sys.argv:
        _run_pb_worker_loop()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ferrumdock", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--scoring", choices=("vina", "vinardo", "ad4"), default="vina")
    parser.add_argument("--optimizer", default="opt00")
    parser.add_argument("--no-resident-mc", action="store_true")
    parser.add_argument("--exhaustiveness", type=int, default=0)
    parser.add_argument("--mc-steps", type=int, default=0)
    parser.add_argument("--local-evals", type=int, default=0)
    parser.add_argument("--num-modes", type=int, default=9)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-targets", type=int, default=0, help="limit targets; implies smoke scope")
    parser.add_argument("--smoke", action="store_true", help="label partial/diagnostic runs explicitly")
    parser.add_argument("--timeout-s", type=int, default=180)
    parser.add_argument("--pb-python", type=Path, default=REPO_ROOT / "data/local/pb-venv/bin/python")
    parser.add_argument("--skip-pb", action="store_true")
    parser.add_argument("--gpu-lock", type=Path, default=Path("/tmp/fd-gpu-bench.lock"))
    args = parser.parse_args()
    args.resident_mc = not args.no_resident_mc

    summary = run_benchmark(args)
    print(json.dumps(summary["aggregates"]["overall"], indent=2))


if __name__ == "__main__":
    main()
