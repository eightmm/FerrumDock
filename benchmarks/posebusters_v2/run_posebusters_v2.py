#!/usr/bin/env python3
"""Run canonical PoseBusters v2 docking and evaluate RMSD + PoseBusters redock validity.

Reads a prepared_manifest.json (308 planned targets), preserves every planned
target x seed row in official denominators (including prep_failed, missing_source,
dock_failed, and timeout), reuses benchmarks/run_external_panel.py symmetry RMSD
helpers, supports independent prepared conformers with optional graph verification,
reconstructs full-bond-order predicted SDF poses
from ligand_graph_map.json, and runs PoseBusters(config='redock') via a persistent
worker so import overhead is paid once per invocation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import datetime
import fcntl
import functools
import hashlib
import json
import lzma
import math
import os
from numbers import Integral, Real
from pathlib import Path
import re
import selectors
import stat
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

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from freeze_sources import ID_RE as ROSTER_ID_RE, parse_roster  # noqa: E402
import run_journal as RJ  # noqa: E402

RMSD_THRESHOLD = 2.0
TORSION_STRATA = ("0-2", "3-6", "7-12", "13+", "unknown")
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
FULL_COHORT_TARGETS = 308
PREPARED_FILES = ("receptor.pdbqt", "receptor.fdmol", "ligand.pdbqt", "ligand.fdmol", "box.json")
# Statuses of rows whose preparation succeeded (legacy rows without prep_status).
_PREPARED_ROW_STATUSES = frozenset({"completed", "dock_failed", "timeout", "eval_failed", "input_failed"})


# Smoke fixtures may use any id that is safe as a single scratch-file path component.
_SAFE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)


def _safe_target_id(value) -> bool:
    return isinstance(value, str) and bool(_SAFE_ID_RE.fullmatch(value)) and ".." not in value


def _is_prepared_row(row: dict) -> bool:
    prep = row.get("prep_status")
    if prep is not None:
        return prep == "prepared"
    return row.get("status") in _PREPARED_ROW_STATUSES


def plan_coverage(all_targets: list[dict], seeds: list[int], max_targets: int = 0) -> dict:
    """Describe the planned row set. Row-count coverage only; says nothing about the published source."""
    selected = all_targets[:max_targets] if max_targets > 0 else all_targets
    ids = [t.get("target_id") if isinstance(t, dict) else None for t in selected]
    # Full runs use the frozen roster grammar on the raw value (no coercion/strip/case-fold).
    roster_ids = [i for i in ids if isinstance(i, str) and ROSTER_ID_RE.fullmatch(i)]
    unique_ids = set(roster_ids)
    unsafe = sum(1 for i in ids if not _safe_target_id(i))
    seed_list = list(seeds)
    truncated = len(selected) < len(all_targets)
    planned_rows = len(selected) * len(seed_list)
    full_size = (
        not truncated
        and len(selected) == FULL_COHORT_TARGETS
        and len(unique_ids) == FULL_COHORT_TARGETS
        and len(roster_ids) == len(ids)
        and len(ids) == len(unique_ids)
        and bool(seed_list)
        and len(set(seed_list)) == len(seed_list)
        and planned_rows == FULL_COHORT_TARGETS * len(seed_list)
    )
    return {
        "coverage": "full-size" if full_size else "partial",
        "full_size": full_size,
        "expected_full_targets": FULL_COHORT_TARGETS,
        "manifest_targets": len(all_targets),
        "selected_targets": len(selected),
        "unique_target_ids": len(unique_ids),
        "empty_target_ids": sum(1 for i in ids if not (isinstance(i, str) and i.strip())),
        "invalid_target_ids": len(ids) - len(roster_ids),
        "unsafe_target_ids": unsafe,
        "truncated": truncated,
        "max_targets": max_targets,
        "n_seeds": len(seed_list),
        "unique_seeds": len(set(seed_list)),
        "planned_rows": planned_rows,
    }


def validate_full_cohort(cov: dict) -> None:
    """Raise ValueError if the plan is not a full-size row set; call before any side effect."""
    problems = []
    if cov["truncated"]:
        problems.append(f"truncated by --max-targets {cov['max_targets']} ({cov['selected_targets']}/{cov['manifest_targets']})")
    if cov["selected_targets"] != FULL_COHORT_TARGETS:
        problems.append(f"{cov['selected_targets']} targets, expected {FULL_COHORT_TARGETS}")
    if cov["empty_target_ids"]:
        problems.append(f"{cov['empty_target_ids']} empty target_id values")
    if cov["invalid_target_ids"]:
        problems.append(f"{cov['invalid_target_ids']} target_id values not matching the roster ID grammar")
    if cov["unique_target_ids"] != cov["selected_targets"] - cov["invalid_target_ids"]:
        problems.append("duplicate target_id values")
    elif cov["unique_target_ids"] != FULL_COHORT_TARGETS:
        problems.append(f"{cov['unique_target_ids']} unique nonempty target_ids, expected {FULL_COHORT_TARGETS}")
    if cov["n_seeds"] == 0:
        problems.append("empty seed set")
    elif cov["unique_seeds"] != cov["n_seeds"]:
        problems.append("duplicate seeds")
    if cov["planned_rows"] != FULL_COHORT_TARGETS * cov["unique_seeds"]:
        problems.append(f"planned rows {cov['planned_rows']} != {FULL_COHORT_TARGETS} x {cov['unique_seeds']} unique seeds")
    if problems:
        raise ValueError("not a full-size PoseBusters v2 plan: " + "; ".join(problems))


def _validate_plan(args, manifest: dict) -> tuple[list[dict], dict, str, dict | None]:
    all_targets = manifest["targets"]
    if not isinstance(all_targets, list) or not all_targets:
        raise ValueError("prepared manifest requires a nonempty target list")
    coverage = plan_coverage(all_targets, list(args.seeds), args.max_targets)
    ids = [row.get("target_id") for row in all_targets if isinstance(row, dict)]
    if (len(ids) != len(all_targets) or any(not _safe_target_id(tid) for tid in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("target IDs must be unique safe filename components")
    if any(row.get("prep_status") not in ("prepared", "prep_failed", "missing_source") for row in all_targets):
        raise ValueError("unsupported prepared-manifest prep_status")
    if (not args.seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in args.seeds)
            or len(set(args.seeds)) != len(args.seeds)):
        raise ValueError("seeds must be nonempty unique integers")
    smoke = bool(getattr(args, "smoke", False) or args.max_targets > 0)
    if getattr(args, "require_full_cohort", False) and smoke:
        raise ValueError("--require-full-cohort conflicts with --smoke and --max-targets")
    if not 1 <= args.num_modes <= 9 or args.max_targets < 0 or args.timeout_s <= 0:
        raise ValueError("require 1..9 modes, nonnegative max-targets and positive timeout")
    if any(getattr(args, key) < 0 for key in ("exhaustiveness", "mc_steps", "local_evals")):
        raise ValueError("requested search budgets must be nonnegative (zero uses engine defaults)")
    coverage["enforced"] = not smoke
    if not smoke:
        validate_full_cohort(coverage)
        if tuple(args.seeds) != DEFAULT_SEEDS or args.skip_pb or args.num_modes != 9:
            raise ValueError("full cohort requires seeds 42..46, nine modes and PB; use --smoke for diagnostics")
    roster_receipt = None
    roster = getattr(args, "expected_roster", None)
    targets = all_targets[:args.max_targets] if args.max_targets > 0 else all_targets
    exact_roster = False
    if roster is not None:
        roster_bytes = roster.read_bytes()
        expected = set(parse_roster(roster_bytes))
        if (not smoke and set(ids) != expected) or not set(ids) <= expected:
            raise ValueError("prepared manifest target IDs differ from expected roster")
        exact_roster = {row["target_id"] for row in targets} == expected
        roster_receipt = {"name": roster.name, "sha256": hashlib.sha256(roster_bytes).hexdigest(),
                          "count": len(expected)}
    elif not smoke:
        raise ValueError("full cohort requires --expected-roster with the frozen author roster")
    coverage["roster_membership_checked"] = roster_receipt is not None
    coverage["exact_roster_checked"] = exact_roster
    return targets, coverage, "smoke" if smoke else "full_cohort", roster_receipt


def _validate_records(records: list[dict], targets: list[dict], seeds: list[int]) -> None:
    expected = Counter((row["target_id"], seed) for row in targets for seed in seeds)
    actual = Counter((row["target_id"], row["seed"]) for row in records)
    terminals = {"completed", "prep_failed", "missing_source", "input_failed", "dock_failed", "timeout", "eval_failed"}
    if actual != expected or any(row.get("status") not in terminals for row in records):
        raise RuntimeError("terminal records differ from the exact planned target/seed set")


def _torsion_stratum(row: dict) -> str:
    st = row.get("torsion_stratum", "unknown")
    if st not in TORSION_STRATA:
        raise ValueError("invalid torsion stratum")
    return st


def _overlap(row: dict) -> bool | None:
    if "exact_pdb_overlap" in row and type(row["exact_pdb_overlap"]) is not bool:
        raise ValueError("invalid exact PDB overlap flag")
    return row.get("exact_pdb_overlap")


def _load_target_geometry(
    target_dir: Path, *, verify_reference_graph: bool = False,
) -> tuple[dict, list[int], dict[int, tuple[float, float, float]], dict]:
    """Validate prepared heavy-atom identity and crystal mapping before evaluation."""
    lig_poses = ce.parse_poses(target_dir / "ligand.pdbqt")
    if len(lig_poses) != 1:
        raise ValueError(f"expected one starting pose in {target_dir / 'ligand.pdbqt'}")
    template = lig_poses[0][0]
    ref_rows = json.loads((target_dir / "crystal_ligand_heavy.json").read_text(encoding="utf-8"))
    graph_map = json.loads((target_dir / "ligand_graph_map.json").read_text(encoding="utf-8"))
    elements = {serial: ce.ad_type_element(identity[1])
                for serial, (identity, _) in template.items()}
    if any(element is None for element in elements.values()):
        raise ValueError("unknown prepared ligand atom type")
    heavy = sorted(serial for serial, element in elements.items() if element != "H")
    if not isinstance(ref_rows, list) or not heavy or len(ref_rows) != len(heavy):
        raise ValueError("reference heavy atom count differs from prepared ligand")
    reference = {}
    mapping = {}
    for serial, row in zip(heavy, ref_rows, strict=True):
        if type(row["serial"]) is not int or row["serial"] != serial:
            raise ValueError("reference heavy serials or order differ from prepared ligand")
        if row["element"].strip().upper() != elements[serial]:
            raise ValueError("reference element differs from prepared ligand")
        coords = row["coords"]
        if (not isinstance(coords, list) or len(coords) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in coords)):
            raise ValueError("invalid reference coordinates")
        reference[serial] = tuple(coords)
        idx = row["ref_atom_idx"]
        if type(idx) is not int or idx < 0:
            raise ValueError("invalid reference atom index")
        mapping[str(serial)] = idx
    declared = graph_map["heavy_serial_to_ref_atom_idx"]
    if (not isinstance(declared, dict) or any(type(v) is not int for v in declared.values())
            or declared != mapping or len(set(mapping.values())) != len(heavy)
            or type(graph_map["ref_heavy_count"]) is not int
            or graph_map["ref_heavy_count"] != len(heavy)):
        raise ValueError("reference graph map is not a consistent heavy-atom bijection")

    # The independent conformer cannot be checked against crystal coordinates.
    # Bind the serial/index mapping to the actual evaluation reference instead.
    if verify_reference_graph:
        from rdkit import Chem

        mol = Chem.MolFromMolFile(graph_map["ref_sdf"], sanitize=True, removeHs=False)
        if mol is None or mol.GetNumConformers() != 1:
            raise ValueError("invalid crystal reference SDF")
        ref_heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
        if set(mapping.values()) != ref_heavy:
            raise ValueError("reference atom indices differ from crystal SDF")
        prepared_edges = set()
        for line in (target_dir / "ligand.fdmol").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts and parts[0] == "bond":
                a, b = parts[1:3]
                if a in mapping and b in mapping:
                    prepared_edges.add(tuple(sorted((mapping[a], mapping[b]))))
        ref_edges = {tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
                     for bond in mol.GetBonds()
                     if bond.GetBeginAtomIdx() in ref_heavy and bond.GetEndAtomIdx() in ref_heavy}
        if prepared_edges != ref_edges:
            raise ValueError("prepared heavy-atom connectivity differs from crystal SDF mapping")
        conf = mol.GetConformer()
        for serial in heavy:
            idx = mapping[str(serial)]
            if mol.GetAtomWithIdx(idx).GetSymbol().upper() != elements[serial]:
                raise ValueError("reference element differs from crystal SDF")
            xyz = tuple(conf.GetAtomPosition(idx))
            if not all(math.isfinite(v) for v in xyz) or math.dist(xyz, reference[serial]) > 1e-5:
                raise ValueError("reference coordinates differ from crystal SDF")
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
        if (not isinstance(index, tuple) or not index or isinstance(index[-1], bool)
                or not isinstance(index[-1], Integral)):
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
            "pb_checks": {key: checks.get(key) for key in required},
            "pb_failed_checks": failed,
            "pb_missing_checks": missing,
        }
    if sorted(indexed) != list(range(len(indexed))):
        raise ValueError("non-contiguous PoseBusters pose positions")
    return [indexed[i] for i in range(len(indexed))]


def _lexical_abspath(path: str | os.PathLike) -> Path:
    """Absolute path without following symlinks: a venv's python symlink must keep its venv."""
    return Path(os.path.abspath(os.fspath(path)))


class PoseBustersTransportError(RuntimeError):
    """The helper was reaped; another attempt requires a new helper."""


class PoseBustersWorker:
    """Persistent PoseBusters(config='redock') evaluator (in-process or isolated pb-venv subprocess)."""

    def __init__(self, pb_python: Path | None, timeout_s: float = 180):
        self.pb = None
        self.proc: subprocess.Popen | None = None
        self.pb_version: str | None = None
        self.enabled = pb_python is not None
        self.timeout_s = timeout_s
        self._response_buffer = b""
        if pb_python is None:
            return
        try:
            if _lexical_abspath(pb_python) == _lexical_abspath(sys.executable):
                import posebusters
                from posebusters import PoseBusters
                self.pb = PoseBusters(config="redock")
                self.pb_version = posebusters.__version__
                return
        except ImportError:
            pass
        self.proc = subprocess.Popen(
            [str(_lexical_abspath(pb_python)), str(Path(__file__).resolve()), "--pb-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            line = self._readline()
            if not line:
                raise RuntimeError("PoseBusters worker failed to start")
            hello = json.loads(line)
            if not isinstance(hello, dict) or not isinstance(hello.get("posebusters_version"), str):
                raise ValueError("malformed PoseBusters worker hello")
            self.pb_version = hello["posebusters_version"]
        except BaseException:
            self._kill()
            raise

    def _readline(self) -> str:
        assert self.proc is not None and self.proc.stdout is not None
        deadline = time.monotonic() + self.timeout_s
        with selectors.DefaultSelector() as selector:
            selector.register(self.proc.stdout, selectors.EVENT_READ)
            while b"\n" not in self._response_buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("PoseBusters worker response timed out")
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError("PoseBusters worker closed its response pipe")
                self._response_buffer += chunk
                if len(self._response_buffer) > 4 * 1024 * 1024:
                    raise ValueError("PoseBusters worker response exceeds 4 MiB")
        line, self._response_buffer = self._response_buffer.split(b"\n", 1)
        return line.decode("utf-8")

    def _kill(self) -> None:
        proc = self.proc
        self._response_buffer = b""
        if proc is None:
            return
        try:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            finally:
                # Also reap if kill failed (for example, the child already exited).
                proc.wait(timeout=5)
                self.proc = None
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream:
                    with contextlib.suppress(OSError, ValueError):
                        stream.close()

    def bust(self, poses_pdbqt: Path, graph_map: dict, tmp_sdf: Path) -> list[dict] | None:
        if self.pb is None and self.proc is None:
            if self.enabled:
                raise PoseBustersTransportError("requested PoseBusters worker is unavailable")
            return None
        if self.pb is not None:
            _build_pred_sdf(poses_pdbqt, graph_map, tmp_sdf)
            return _evaluate_pb_df(self.pb, tmp_sdf, Path(graph_map["ref_sdf"]), Path(graph_map["rec_pdb"]))
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        req = {"poses_pdbqt": str(poses_pdbqt), "graph_map": graph_map, "tmp_sdf": str(tmp_sdf)}
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            resp = json.loads(self._readline())
            if (not isinstance(resp, dict) or type(resp.get("ok")) is not bool
                    or (resp["ok"] and (not isinstance(resp.get("rows"), list)
                                        or any(not isinstance(row, dict) for row in resp["rows"])))
                    or (not resp["ok"] and not isinstance(resp.get("error"), str))):
                raise ValueError("malformed PoseBusters worker response")
        except BaseException as exc:
            self._kill()
            if isinstance(exc, Exception):
                raise PoseBustersTransportError("PoseBusters worker transport failed") from exc
            raise
        if not resp["ok"]:
            raise RuntimeError(resp["error"])
        return resp["rows"]

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except BaseException as exc:
                self._kill()
                if not isinstance(exc, (subprocess.TimeoutExpired, OSError)):
                    raise
            finally:
                if self.proc is not None:
                    for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                        if stream:
                            with contextlib.suppress(OSError, ValueError):
                                stream.close()
                # A failed reap retains the process handle for the caller's cleanup retry.
            if self.proc is not None:
                self.proc = None
            self._response_buffer = b""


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


DOCK_RUN_SCHEMA = "fd-dock-run-v1"
AD4_DOCK_SCHEMA = "fd-ad4-dock-v1"
# Row metrics an engine schema does not serialize: always None, written and replayed alike.
# fd-dock-run-v1 serializes a total count but no search label, search precision (it records
# refine_precision only) or joint count; AD4 reports joint (energy+gradient) and energy-only
# counts but no total.
_SCHEMA_ABSENT_METRICS = {
    DOCK_RUN_SCHEMA: ("search_label", "search_precision", "joint_evaluations"),
    AD4_DOCK_SCHEMA: ("total_evaluations",),
}
MEASURED_SYMMETRY_METHOD = "rdkit_chiral_substruct"
METRICS_VERSION = "fd-posebusters-v2-metrics-v2"


def _resolve_resident_mc(backend: str, scoring: str, requested: bool) -> dict:
    """Resolve the --resident-mc flag; `dock --scoring ad4` rejects it on every backend."""
    if not requested:
        resolved, reason = False, "not-requested"
    elif backend != "cuda":
        resolved, reason = False, "cpu-backend"
    elif scoring == "ad4":
        resolved, reason = False, "unsupported-by-ad4-dock"
    else:
        resolved, reason = True, "requested"
    return {"requested": bool(requested), "resolved": resolved, "reason": reason}


def build_dock_command(args: argparse.Namespace, tdir: Path, run_dir: Path, seed: int,
                       resident_mc: bool) -> list[str]:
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
    if resident_mc:
        cmd.append("--resident-mc")
    if args.exhaustiveness:
        cmd.extend(["--exhaustiveness", str(args.exhaustiveness)])
    if args.mc_steps:
        cmd.extend(["--mc-steps", str(args.mc_steps)])
    if args.local_evals:
        cmd.extend(["--local-evals", str(args.local_evals)])
    return cmd


def _field(obj, *path):
    """Return the value at `path`, or None when any level is absent or JSON null."""
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def _opt_number(value, label: str):
    if value is None:
        return None
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"engine manifest {label} is not a finite nonnegative number")
    return value


def _opt_count(value, label: str):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"engine manifest {label} is not a nonnegative integer")
    return value


def _opt_str(value, label: str):
    if value is not None and not isinstance(value, str):
        raise ValueError(f"engine manifest {label} is not a string")
    return value


def _manifest_doc(data: bytes) -> dict:
    doc = json.loads(data.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("engine manifest is not a JSON object")
    return doc


def _read_manifest_metrics(manifest_path: Path) -> dict:
    return _metrics_from_doc(_manifest_doc(manifest_path.read_bytes()))


def _metrics_from_doc(doc: dict) -> dict:
    """Map an engine manifest onto row metrics; a quantity the schema does not report stays None."""
    schema = doc.get("schema_version")
    for key in ("timing_ms", "configuration", "effort"):
        if doc.get(key) is not None and not isinstance(doc[key], dict):
            raise ValueError(f"engine manifest {key} is neither an object nor null")
    cuda = doc.get("cuda_execution")
    if cuda is not None and not isinstance(cuda, dict):
        raise ValueError("engine manifest cuda_execution is neither an object nor null")
    if schema == DOCK_RUN_SCHEMA:
        search_ms = _opt_number(_field(doc, "timing_ms", "search_ms"), "timing_ms.search_ms")
        out = {
            "search_execution": _opt_str(_field(doc, "configuration", "search_execution"),
                                         "configuration.search_execution"),
            "total_evaluations": _opt_count(_field(doc, "effort", "total_evaluations"),
                                            "effort.total_evaluations"),
            "energy_only_evaluations": _opt_count(_field(doc, "effort", "energy_only_evaluations"),
                                                  "effort.energy_only_evaluations"),
        }
    elif schema == AD4_DOCK_SCHEMA:
        search_ms = _opt_number(_field(doc, "timing_ms", "search"), "timing_ms.search")
        out = {
            # Execution is serialized only inside cuda_execution; the CPU path names no execution.
            "search_execution": _opt_str(_field(cuda, "execution"), "cuda_execution.execution"),
            "search_label": _opt_str(doc.get("search"), "search"),
            "search_precision": _opt_str(doc.get("search_precision"), "search_precision"),
            "joint_evaluations": _opt_count(doc.get("joint_evaluations"), "joint_evaluations"),
            "energy_only_evaluations": _opt_count(doc.get("energy_only_evaluations"),
                                                  "energy_only_evaluations"),
        }
    else:
        raise ValueError(f"unsupported engine manifest schema_version {schema!r}")
    return {
        "engine_schema": schema,
        "search_seconds": round(float(search_ms) / 1000.0, 5) if search_ms is not None else None,
        "ptx_sha256": _opt_str(_field(cuda, "ptx_sha256"), "cuda_execution.ptx_sha256"),
        **out,
        **dict.fromkeys(_SCHEMA_ABSENT_METRICS[schema]),
    }


_ENGINE_EXIT_BY_STATUS = {"completed": 0, "no_valid_pose": 1}  # crates/fd-cli/src/manifest.rs RunStatus
_UNAVAILABLE_METRICS = {
    "engine_schema": None, "search_seconds": None, "ptx_sha256": None, "search_execution": None,
    "search_label": None, "search_precision": None, "total_evaluations": None,
    "joint_evaluations": None, "energy_only_evaluations": None,
}


def _failure_receipt(manifest_path: Path, returncode: int) -> dict:
    """Engine status, digest and stored work for a failed dock row; unavailable (None) is never zero.

    Expected manifest faults (unreadable, malformed, unrepresentable) do not raise; no subprocess output
    is kept. The row status stays the caller's `dock_failed`.
    Digest, parse and metrics all derive from one read of the manifest bytes.
    """
    unavailable = {"engine_receipt": "absent", "engine_status": None, "engine_exit_code": None,
                   "run_manifest_sha256": None, "engine_inconsistency": [], **_UNAVAILABLE_METRICS}
    try:
        if not manifest_path.is_file():
            return unavailable
        data = manifest_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        doc = _manifest_doc(data)
        metrics = _metrics_from_doc(doc)
        status, code = doc.get("status"), doc.get("exit_code")
        if not isinstance(status, str) or status not in _ENGINE_EXIT_BY_STATUS:
            raise ValueError("engine manifest status is not a known RunStatus")
        if metrics["engine_schema"] == DOCK_RUN_SCHEMA and (isinstance(code, bool) or not isinstance(code, int)):
            raise ValueError("engine manifest exit_code is not an integer")
        if metrics["engine_schema"] != DOCK_RUN_SCHEMA:
            code = None  # fd-ad4-dock-v1 declares no exit code
    # ValueError covers JSON/UTF-8 decode; deep nesting recurses and a huge integer overflows float().
    except (OSError, ValueError, OverflowError, RecursionError):
        return {**unavailable, "engine_receipt": "invalid"}
    return {"engine_receipt": "valid", "engine_status": status, "engine_exit_code": code,
            "run_manifest_sha256": digest,
            "engine_inconsistency": _engine_inconsistency(status, code, returncode), **metrics}


def _engine_inconsistency(status: str, code: int | None, returncode: int) -> list[str]:
    """Ordered disagreements of a valid failed-row receipt; written and replayed alike."""
    problems = []
    if code is not None and _ENGINE_EXIT_BY_STATUS[status] != code:
        problems.append("declared_status_exit_code_mismatch")
    if code is not None and code != returncode:
        problems.append("declared_exit_code_differs_from_process_returncode")
    if status == "completed":
        problems.append("completed_manifest_on_failed_row")
    return problems


# Summaries repeat identical bootstrap inputs (equal groupings, metrics and resumed runs). The helper is a
# pure function of its ordered (hits, total) pairs and its own defaults, so equal keys reuse the exact result.
_CI_CACHE_ENTRIES = 128
_CI_CACHE_MAX_PAIRS = 1024


@functools.lru_cache(maxsize=_CI_CACHE_ENTRIES)
def _cached_cluster_ci(helper, target_rates: tuple[tuple[int, int], ...]):
    return helper(list(target_rates))


def _target_cluster_ci(target_rates: list[tuple[int, int]]):
    helper = rep.bootstrap_target_cluster_ci
    if not target_rates or len(target_rates) > _CI_CACHE_MAX_PAIRS:
        return helper(target_rates)
    return _cached_cluster_ci(helper, tuple(target_rates))


def summarize_records(records: list[dict], expected_pb: bool = True) -> dict:
    """Aggregate planned-denominator endpoints (joint Top-1/Top-9 RMSD+PB-valid, RMSD-only, PB-only, timing)."""
    n_planned = len(records)
    completed = [r for r in records if r["status"] == "completed"]
    by_target: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        for key in ("top1_sym_rmsd", "top9_sym_rmsd", "top1_direct_rmsd", "wall_seconds", "search_seconds"):
            value = r.get(key)
            if value is None:
                continue
            try:
                valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"invalid nonnegative measurement: {key}")
        for key in ("top1_pb_valid", "top9_joint"):
            if r.get(key) is not None and type(r[key]) is not bool:
                raise ValueError(f"invalid boolean endpoint: {key}")
        by_target[r["target_id"]].append(r)

    def rate_stats(pred_fn, measured_fn=None) -> dict:
        def hit(r):
            return r["status"] == "completed" and (measured_fn is None or measured_fn(r)) and pred_fn(r)
        hits = sum(1 for r in records if hit(r))
        target_rates = [(sum(1 for rr in trows if hit(rr)), len(trows)) for trows in by_target.values()]
        ci = _target_cluster_ci(target_rates)
        pct = round(100.0 * hits / n_planned, 2) if n_planned else None
        out = {"hits": hits, "planned": n_planned, "pct": pct, "ci95_pct": list(ci) if ci else None}
        if measured_fn is not None:
            # Completed rows whose endpoint could not be measured: non-hits, not measured failures.
            out["unavailable"] = sum(1 for r in completed if not measured_fn(r))
        return out

    def sym_measured(r) -> bool:
        # Legacy rows without a recorded method predate the label and are taken as measured.
        return r.get("symmetry_method", MEASURED_SYMMETRY_METHOD) == MEASURED_SYMMETRY_METHOD

    def joint_measured(r) -> bool:
        return sym_measured(r) and r.get("top1_pb_valid") is not None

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
        "top1_sym_le_2": rate_stats(
            lambda r: isinstance(r.get("top1_sym_rmsd"), (int, float)) and r["top1_sym_rmsd"] <= RMSD_THRESHOLD,
            sym_measured),
        "top9_sym_le_2": rate_stats(
            lambda r: isinstance(r.get("top9_sym_rmsd"), (int, float)) and r["top9_sym_rmsd"] <= RMSD_THRESHOLD,
            sym_measured),
        "top1_direct_le_2": rate_stats(lambda r: isinstance(r.get("top1_direct_rmsd"), (int, float)) and r["top1_direct_rmsd"] <= RMSD_THRESHOLD),
        "top1_pb_valid": rate_stats(lambda r: r.get("top1_pb_valid") is True,
                                    lambda r: r.get("top1_pb_valid") is not None) if expected_pb else None,
        "top1_joint": rate_stats(
            lambda r: isinstance(r.get("top1_sym_rmsd"), (int, float))
            and r["top1_sym_rmsd"] <= RMSD_THRESHOLD
            and r.get("top1_pb_valid") is True,
            joint_measured,
        ) if expected_pb else None,
        "top9_joint": rate_stats(lambda r: r.get("top9_joint") is True,
                                 lambda r: sym_measured(r) and r.get("top9_joint") is not None) if expected_pb else None,
        "symmetry_methods": dict(Counter(str(r.get("symmetry_method", "unrecorded")) for r in completed)),
        "wall_median_s": round(statistics.median(walls), 4) if walls else None,
        "wall_p90_s": round(rep.percentile(walls, 0.90), 4) if walls else None,
        "search_median_s": round(statistics.median(searches), 4) if searches else None,
        "search_timed": len(searches),
        "search_unavailable": len(completed) - len(searches),
        "top1_pb_failed_checks": dict(pb_fail_counts.most_common()),
    }
    return out


def aggregate_all(records: list[dict], expected_pb: bool = True) -> dict:
    """Compute overall, non-overlap, preparation-success and torsion-stratum summaries."""
    strata = {name: [] for name in TORSION_STRATA}
    by_target = {}
    for r in records:
        # Historical rows may omit metadata. Keep them in the denominator,
        # but missing overlap information cannot establish non-overlap.
        st = _torsion_stratum(r)
        metadata = (st, _overlap(r), _is_prepared_row(r))
        if by_target.setdefault(r["target_id"], metadata) != metadata:
            raise ValueError("target subgroup changed across seeds")
        strata[st].append(r)
    return {
        "overall": summarize_records(records, expected_pb=expected_pb),
        "exact_pdb_nonoverlap": summarize_records(
            [r for r in records if r.get("exact_pdb_overlap") is False], expected_pb=expected_pb
        ),
        "prepared_only": summarize_records(
            [r for r in records if _is_prepared_row(r)], expected_pb=expected_pb
        ),
        "by_torsion_stratum": {
            st: summarize_records(rows, expected_pb=expected_pb) for st, rows in strata.items() if rows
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
    symmetry_method: str | None = MEASURED_SYMMETRY_METHOD,
) -> dict:
    """Evaluate RMSD + PoseBusters redock validity across Top-1..Top-9 without RMSD oracle reranking.

    Without a measured symmetry method the direct endpoints are kept, while symmetry RMSD and
    joint endpoints are recorded as unknown (None) rather than computed from the identity only.
    """
    measured = rep.evaluate_pdbqt_poses(poses_path, template, heavy, reference, sym_perms)
    measured["symmetry_method"] = symmetry_method
    sym_known = symmetry_method == MEASURED_SYMMETRY_METHOD
    if not sym_known:
        measured["top1_sym_rmsd"] = None
        measured["top9_sym_rmsd"] = None
    poses = ce.parse_poses(poses_path)[:9]
    pb_rows = pb_worker.bust(poses_path, graph_map, tmp_sdf)
    if pb_rows is not None and len(pb_rows) != len(poses):
        raise ValueError("PoseBusters row count differs from evaluated pose count")

    top9_joint = False
    if pb_rows and sym_known:
        # Per-pose symmetry RMSD so Top-9 joint checks require the SAME pose to pass both.
        ref_xyz = [reference[s] for s in heavy]
        expected_heavy_set = set(heavy)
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

    measured["top1_pb_valid"] = pb_rows[0]["pb_valid"] if pb_rows else None
    measured["top1_pb_failed_checks"] = pb_rows[0]["pb_failed_checks"] if pb_rows else None
    measured["pb_pose_checks"] = pb_rows
    measured["top9_joint"] = top9_joint if pb_rows is not None and sym_known else None
    return measured


def _require_symmetry_evaluator() -> None:
    """Full receipts need RDKit in the outer interpreter, independently of the PB helper."""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles("C")
        if mol is None or not mol.GetSubstructMatches(mol, uniquify=False, useChirality=True, maxMatches=4096):
            raise ValueError("symmetry matching unavailable")
    except Exception as exc:
        raise RuntimeError("full cohort requires working RDKit symmetry evaluation in the outer Python; "
                           "invoke the runner with the pinned chemistry interpreter (separate from --pb-python)") from exc


def _new_row(row: dict, tid: str, seed: int, args, resident: dict, prepared_hashes: dict, input_hashes: dict) -> dict:
    return {
        "target_id": tid,
        "pdb_id": row.get("pdb_id"),
        "ccd_id": row.get("ccd_id"),
        "seed": seed,
        **({"exact_pdb_overlap": _overlap(row)} if "exact_pdb_overlap" in row else {}),
        "active_torsions": row.get("active_torsions"),
        "torsion_stratum": _torsion_stratum(row),
        "prep_status": row["prep_status"],
        "backend": args.backend,
        "scoring": args.scoring,
        "optimizer": args.optimizer,
        "resident_mc": resident["resolved"],
        "prepared_sha256": dict(prepared_hashes),
        "input_sha256": dict(input_hashes),
    }


def _declared_prepared_hashes(row: dict) -> dict:
    declared = row.get("prepared_sha256")
    declared = declared if isinstance(declared, dict) else {}
    return {name: value for name in PREPARED_FILES
            if isinstance(value := declared.get(name), str) and re.fullmatch(r"[0-9a-f]{64}", value)}


def _journal_identity(args, manifest_sha256: str, binary_sha256: str, roster_receipt, resident: dict,
                      targets: list[dict], scope: str) -> dict:
    """Everything that fixes the scientific work of a run; a resumed run must reproduce it exactly."""
    try:
        import rdkit
        rdkit_version = rdkit.__version__
    except Exception:
        rdkit_version = None
    plan = [[t["target_id"], t["prep_status"], _declared_prepared_hashes(t)] for t in targets]
    # The source files actually imported: compare_engines and run_external_panel compute row
    # content (pose parsing, RMSD, symmetry); freeze_sources admits the plan and the roster
    # coverage the summary reports.
    sources = (__file__, RJ.__file__, ce.__file__, rep.__file__, sys.modules[parse_roster.__module__].__file__)
    code = {Path(source).name: _sha256(Path(source).resolve()) for source in sources}
    identity = {
        "journal_schema": RJ.SCHEMA,
        # Basenames and the selection control are published in the summary as given.
        "manifest_path": args.manifest.name,
        "ferrumdock_bin": args.ferrumdock.name,
        "max_targets": args.max_targets,
        "manifest_sha256": manifest_sha256,
        "plan_sha256": RJ.digest_of(plan),
        "expected_roster": roster_receipt,
        "ferrumdock_bin_sha256": binary_sha256,
        "backend": args.backend,
        "scoring": args.scoring,
        "optimizer": args.optimizer,
        "resident_mc_policy": resident,
        "seeds": list(args.seeds),
        "num_modes": args.num_modes,
        "requested_exhaustiveness": args.exhaustiveness,
        "requested_mc_steps": args.mc_steps,
        "requested_local_evals": args.local_evals,
        "timeout_s": args.timeout_s,
        "skip_pb": bool(args.skip_pb),
        "verify_reference_graph": bool(getattr(args, "verify_reference_graph", False)),
        "run_scope": scope,
        "metrics_version": METRICS_VERSION,
        "rdkit_version": rdkit_version,
        "code_sha256": code,
    }
    return json.loads(json.dumps(identity, allow_nan=False))


_INPUT_KEYS = PREPARED_FILES + ("ligand_graph_map.json", "crystal_ligand_heavy.json", "ref_sdf", "rec_pdb")
_EXC_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_NO_DOCK_REASON = re.escape("see rejection_reason in hashed prepared manifest")
_DOCK_EXEC_PREFIX = "dock execution: "
# failure_reason exactly as run_benchmark writes it for each failed status.
_FAILURE_REASONS = {
    "prep_failed": _NO_DOCK_REASON,
    "missing_source": _NO_DOCK_REASON,
    "input_failed": "target artifact validation: " + _EXC_NAME,
    "timeout": re.escape(_DOCK_EXEC_PREFIX + "TimeoutExpired"),
    "dock_failed": re.escape(_DOCK_EXEC_PREFIX) + _EXC_NAME + "|nonzero exit or missing poses\\.pdbqt",
    "eval_failed": "result evaluation: " + _EXC_NAME,
}
_RECEIPT_KEYS = ("engine_receipt", "engine_status", "engine_exit_code", "run_manifest_sha256",
                 "engine_inconsistency")
_ENGINE_INCONSISTENCIES = ("declared_status_exit_code_mismatch",
                           "declared_exit_code_differs_from_process_returncode",
                           "completed_manifest_on_failed_row")
_PB_POSE_KEYS = {"pb_valid", "pb_rmsd_le_2", "pb_checks", "pb_failed_checks", "pb_missing_checks"}


def _hex64(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value, re.ASCII) is not None


def _finite(value, nonnegative: bool = True) -> bool:
    """A finite float, as the runner rounds every measured quantity (never a bool or int)."""
    return type(value) is float and math.isfinite(value) and (not nonnegative or value >= 0)


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _opt(check):
    return lambda value: value is None or check(value)


def _strs(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _flag(value) -> bool:
    return type(value) is bool


_METRIC_CHECKS = {
    "engine_schema": lambda v: v in (DOCK_RUN_SCHEMA, AD4_DOCK_SCHEMA),
    "search_seconds": _opt(_finite),
    "ptx_sha256": _opt(lambda v: isinstance(v, str)),
    "search_execution": _opt(lambda v: isinstance(v, str)),
    "search_label": _opt(lambda v: isinstance(v, str)),
    "search_precision": _opt(lambda v: isinstance(v, str)),
    "total_evaluations": _opt(_count),
    "joint_evaluations": _opt(_count),
    "energy_only_evaluations": _opt(_count),
}
assert set(_METRIC_CHECKS) == set(_UNAVAILABLE_METRICS)


def _pb_pose_ok(pose) -> bool:
    """One _evaluate_pb_df pose: binary checks, and the failed/missing lists derived from them."""
    if not isinstance(pose, dict) or set(pose) != _PB_POSE_KEYS:
        return False
    checks = pose["pb_checks"]
    if not isinstance(checks, dict) or not checks or any(v is not None and not _flag(v) for v in checks.values()):
        return False
    failed = sorted(k for k, v in checks.items() if v is not True)
    return (_flag(pose["pb_valid"]) and pose["pb_valid"] == (not failed)
            and (pose["pb_rmsd_le_2"] is None or _flag(pose["pb_rmsd_le_2"]))
            and _strs(pose["pb_failed_checks"]) and pose["pb_failed_checks"] == failed
            and _strs(pose["pb_missing_checks"])
            and pose["pb_missing_checks"] == sorted(k for k, v in checks.items() if v is None))


# Every key _evaluate_run_result writes on a completed row.
_MEASURED_CHECKS = {
    "pose_count": lambda v: type(v) is int and 1 <= v <= 9,
    "top1_direct_rmsd": _finite,
    "top9_direct_rmsd": _finite,
    "top1_sym_rmsd": _opt(_finite),
    "top9_sym_rmsd": _opt(_finite),
    "top1_score": _opt(lambda v: _finite(v, nonnegative=False)),
    "symmetry_method": lambda v: isinstance(v, str),
    "top1_pb_valid": _opt(_flag),
    "top1_pb_failed_checks": _opt(_strs),
    "pb_pose_checks": _opt(lambda v: isinstance(v, list) and all(_pb_pose_ok(p) for p in v)),
    "top9_joint": _opt(_flag),
}


def _input_hashes_problem(status: str, hashes, declared: dict) -> bool:
    """Input digests as the runner records them before it decides each status."""
    if not isinstance(hashes, dict) or not all(_hex64(v) for v in hashes.values()):
        return True
    if status in RJ.NO_DOCK_STATUSES - {"input_failed"}:
        return hashes != {}
    if status == "input_failed":
        # Recorded in _INPUT_KEYS order until validation stopped; only the last recorded
        # prepared file may differ from its declared digest.
        if set(hashes) != set(_INPUT_KEYS[:len(hashes)]):
            return True
        compared = [name for name in PREPARED_FILES if name in hashes]
        if len(hashes) <= len(PREPARED_FILES):
            compared = compared[:-1]
    else:
        if set(hashes) != set(_INPUT_KEYS):
            return True
        compared = list(PREPARED_FILES)
    return any(hashes[name] != declared.get(name) for name in compared)


def _schema_absent_metric(row: dict) -> str | None:
    """A metric that the row's (validated) engine schema never serializes but is not None."""
    return next((k for k in _SCHEMA_ABSENT_METRICS[row["engine_schema"]] if row[k] is not None), None)


def _pb_version_consistent(version, skip_pb: bool) -> bool:
    """A disabled helper reports no version; an enabled one has reported a nonempty version string.

    Journal-only: an unjournaled run keeps publishing whatever version string its helper reports.
    """
    return version is None if skip_pb else (isinstance(version, str) and version != "")


def _row_value_problem(row: dict, declared: dict, static_keys, skip_pb: bool) -> str | None:
    """The first field of a replayed row that its status' producer could not have written."""
    status = row["status"]
    if _input_hashes_problem(status, row.get("input_sha256"), declared):
        return "input_sha256"
    extra = set(row) - set(static_keys) - {"status"}
    reason = row.get("failure_reason")
    if status == "completed":
        if "failure_reason" in row:
            return "failure_reason"
    elif (not isinstance(reason, str) or not re.fullmatch(_FAILURE_REASONS[status], reason, re.ASCII)
          or (status == "dock_failed" and reason == _DOCK_EXEC_PREFIX + "TimeoutExpired")):
        return "failure_reason"
    if skip_pb and reason == RJ.HELPER_TRANSPORT_FAULT:
        return "failure_reason"  # a disabled helper is never started, so it cannot lose its transport
    extra.discard("failure_reason")
    if status not in RJ.NO_DOCK_STATUSES:
        if not isinstance(row.get("symmetry_status"), str):
            return "symmetry_status"
        if not _finite(row.get("wall_seconds")):
            return "wall_seconds"
        extra -= {"symmetry_status", "wall_seconds"}
        launched = not (status == "timeout"
                        or (status == "dock_failed" and reason.startswith(_DOCK_EXEC_PREFIX)))
        if launched:
            if type(row.get("exit_code")) is not int or (status != "dock_failed" and row["exit_code"] != 0):
                return "exit_code"
            extra.discard("exit_code")
        if launched and status == "dock_failed":
            extra -= set(_RECEIPT_KEYS) | set(_METRIC_CHECKS)
            receipt = row.get("engine_receipt")
            if receipt in ("absent", "invalid"):
                if (any(k not in row or row[k] is not None for k in (*_RECEIPT_KEYS[1:4], *_METRIC_CHECKS))
                        or row.get("engine_inconsistency") != []):
                    return "engine_receipt"
            elif receipt == "valid":
                status_ok = isinstance(row.get("engine_status"), str) and row["engine_status"] in _ENGINE_EXIT_BY_STATUS
                problems = row.get("engine_inconsistency")
                if (not status_ok or "engine_exit_code" not in row
                        or not _opt(lambda v: type(v) is int)(row["engine_exit_code"])
                        or not _hex64(row.get("run_manifest_sha256"))
                        or not _strs(problems) or any(p not in _ENGINE_INCONSISTENCIES for p in problems)):
                    return "engine_receipt"
                bad = next((k for k, check in _METRIC_CHECKS.items() if k not in row or not check(row[k])), None)
                if bad or (bad := _schema_absent_metric(row)):
                    return bad
                # Only fd-dock-run-v1 declares an exit code; the disagreements derive from these fields.
                if (row["engine_exit_code"] is None) != (row["engine_schema"] != DOCK_RUN_SCHEMA):
                    return "engine_exit_code"
                if problems != _engine_inconsistency(row["engine_status"], row["engine_exit_code"], row["exit_code"]):
                    return "engine_inconsistency"
            else:
                return "engine_receipt"
        elif launched:
            # Written in this order until evaluation stopped; a completed row has every stage.
            stages = (("poses_sha256", _hex64), ("run_manifest_sha256", _hex64), *_METRIC_CHECKS.items())
            present = [k for k, _ in stages if k in row]
            if present != [k for k, _ in stages][:len(present)] or (
                    status == "completed" and len(present) != len(stages)) or (
                    0 < len(present) - 2 < len(_METRIC_CHECKS)):
                return "evaluation stages"
            bad = next((k for k, check in stages if k in row and not check(row[k])), None)
            if bad or ("engine_schema" in row and (bad := _schema_absent_metric(row))):
                return bad
            extra -= set(present)
            if status == "completed":
                bad = next((k for k, check in _MEASURED_CHECKS.items() if k not in row or not check(row[k])), None)
                if bad:
                    return bad
                extra -= set(_MEASURED_CHECKS)
                problem = _measured_consistency_problem(row, skip_pb)
                if problem:
                    return problem
    return f"unexpected fields {sorted(extra)}" if extra else None


def _measured_consistency_problem(row: dict, skip_pb: bool) -> str | None:
    """Cross-field relations _evaluate_run_result guarantees on a completed row."""
    if row["symmetry_method"] != row["symmetry_status"]:
        return "symmetry_method"
    sym_known = row["symmetry_method"] == MEASURED_SYMMETRY_METHOD
    if any((row[k] is None) == sym_known for k in ("top1_sym_rmsd", "top9_sym_rmsd")):
        return "symmetry RMSD"
    # A Top-9 RMSD is the minimum of the identically rounded per-pose values, Top-1 included.
    for top1, top9 in (("top1_direct_rmsd", "top9_direct_rmsd"), ("top1_sym_rmsd", "top9_sym_rmsd")):
        if row[top1] is not None and (row[top9] > row[top1] or (row["pose_count"] == 1 and row[top9] != row[top1])):
            return f"{top9} ordering"
    # Each pose stores round(min(sym, direct), 5) beside round(direct, 5); rounding is monotone,
    # so neither symmetry value (nor the minimum over poses) can exceed its direct counterpart.
    if sym_known and any(row[f"{top}_sym_rmsd"] > row[f"{top}_direct_rmsd"] for top in ("top1", "top9")):
        return "symmetry RMSD above direct"
    poses = row["pb_pose_checks"]
    # A disabled helper evaluates nothing; an enabled one returns one frame per pose or raises.
    if (poses is None) != bool(skip_pb) or (poses is not None and len(poses) != row["pose_count"]):
        return "pb_pose_checks"
    first = poses[0] if poses else None
    if (RJ.canonical(row["top1_pb_valid"]) != RJ.canonical(first["pb_valid"] if first else None)
            or RJ.canonical(row["top1_pb_failed_checks"])
            != RJ.canonical(first["pb_failed_checks"] if first else None)):
        return "top-1 PoseBusters fields"
    if (row["top9_joint"] is None) != (poses is None or not sym_known):
        return "top9_joint"
    # A Top-9 joint hit is one pose that passes every PoseBusters check. Its RMSD is not compared
    # with the stored ones in either direction: the joint test uses the unrounded value of a
    # separately summed RMSD over pose atoms looked up by template serial, while the stored values
    # are rounded and may come from the renumbered-serial fallback. A joint hit beside a stored
    # top9_sym_rmsd above 2.0, and a single valid pose stored at 2.0 without a joint hit, are both
    # producible.
    if row["top9_joint"] is True and not any(pose["pb_valid"] for pose in poses):
        return "top9_joint"
    return None


def _check_replayed_rows(replayed: dict, targets: list[dict], args, resident: dict) -> None:
    """Journaled rows must carry exactly the planned static identity fields (no foreign/edited rows)
    and dynamic values their status' producer could have written, consistently per target."""
    by_id = {t["target_id"]: t for t in targets}
    per_target: dict[str, bytes] = {}
    for (tid, seed), got in replayed.items():
        expected = _new_row(by_id[tid], tid, seed, args, resident, _declared_prepared_hashes(by_id[tid]), {})
        expected.pop("input_sha256")
        if not set(expected) <= set(got):  # a JSON null field is still written
            raise RJ.JournalError("foreign_row", f"{tid} seed {seed} lacks a static field")
        # Canonical bytes, not ==: 1, true and 1.0 are different static row values.
        if RJ.canonical({k: got.get(k) for k in expected}) != RJ.canonical(expected):
            raise RJ.JournalError("foreign_row", f"{tid} seed {seed} differs from its planned identity")
        planned_status = by_id[tid]["prep_status"]
        if planned_status != "prepared" and got.get("status") != planned_status:
            raise RJ.JournalError("foreign_row", f"{tid} seed {seed} status differs from its preparation status")
        if planned_status == "prepared" and got.get("status") in ("prep_failed", "missing_source"):
            raise RJ.JournalError("foreign_row", f"{tid} seed {seed} status differs from its preparation status")
        problem = _row_value_problem(got, expected["prepared_sha256"], [*expected, "input_sha256"],
                                     bool(args.skip_pb))
        if problem:
            raise RJ.JournalError("foreign_row", f"{tid} seed {seed} has an invalid committed {problem}")
        # One validation of a target's inputs decides every seed of it.
        shared = RJ.canonical([got["input_sha256"], got["status"] == "input_failed",
                               got.get("failure_reason") if got["status"] == "input_failed" else None,
                               got.get("symmetry_status")])
        if per_target.setdefault(tid, shared) != shared:
            raise RJ.JournalError("foreign_row", f"{tid} seed {seed} disagrees with its target's other rows")


def _records_text(records: list[dict]) -> str:
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in records)


def _fsync_path(path: Path, directory: bool = False) -> None:
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _stage_records(path: Path, text: str) -> None:
    with lzma.open(path, "xt", encoding="utf-8") as rows_stream:
        rows_stream.write(text)
    _fsync_path(path)


def _summary_body(args, manifest: dict, manifest_sha256: str, binary_sha256: str, roster_receipt,
                  scope: str, targets: list[dict], resident: dict, coverage: dict, records: list[dict],
                  pb_version, helper_restarts: int, generated_utc: str) -> dict:
    """The summary except records_sha256, which is bound only when the records file is final."""
    return {
        "schema": "fd-posebusters-v2-summary-v1",
        "metrics_version": METRICS_VERSION,
        "generated_utc": generated_utc,
        "manifest_path": args.manifest.name,
        "manifest_sha256": manifest_sha256,
        "ferrumdock_bin": args.ferrumdock.name,
        "ferrumdock_bin_sha256": binary_sha256,
        "records_sha256": None,
        "expected_roster": roster_receipt,
        "run_scope": scope,
        "full_cohort_target_count": FULL_COHORT_TARGETS,
        "selected_target_count": len(targets),
        "prep_arm": manifest.get("prep_arm"),
        "verify_reference_graph": bool(getattr(args, "verify_reference_graph", False)),
        "backend": args.backend,
        "scoring": args.scoring,
        "optimizer": args.optimizer,
        "requested_exhaustiveness": args.exhaustiveness,
        "requested_mc_steps": args.mc_steps,
        "requested_local_evals": args.local_evals,
        "num_modes": args.num_modes,
        "timeout_s": args.timeout_s,
        "resident_mc": resident["resolved"],
        "resident_mc_policy": resident,
        "seeds": list(args.seeds),
        "plan_coverage": {**coverage, "records": len(records)},
        "posebusters_version": pb_version,
        "posebusters_helper_restarts": helper_restarts,
        "aggregates": aggregate_all(records, expected_pb=not args.skip_pb),
    }


def _publish(staging: Path, summary: dict, jsonl_path: Path, summary_path: Path, link_records: bool) -> None:
    """No-replace links: records first, summary (the completion marker) last.

    Each file is fsynced before it is linked and the directory entry is fsynced before the next
    step, so a visible completion marker implies durable records after power loss.
    """
    staged_summary = staging / summary_path.name
    with open(staged_summary, "x", encoding="utf-8") as stream:
        stream.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    out_dir = summary_path.parent
    if link_records:
        os.link(staging / jsonl_path.name, jsonl_path)
    else:
        _fsync_path(jsonl_path)  # adopted records may have been linked but never flushed
    _fsync_path(out_dir, directory=True)
    # summary.json is the completion marker and is never visible partially written.
    os.link(staged_summary, summary_path)
    _fsync_path(out_dir, directory=True)


def _xz_verified_sha256(path: Path, expected: bytes) -> str | None:
    """SHA-256 of exactly the bytes that stream-decode to `expected`, else None.

    One no-follow descriptor is read once: the same bytes are size-bounded, decoded as a single xz
    stream under memory and output bounds, compared and hashed, so the digest never comes from a
    second read of a path that may have been replaced in between.
    """
    if path.is_symlink():
        return None
    limit = len(expected) + (1 << 20)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        digest = hashlib.sha256()
        consumed = 0
        decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=1 << 28)
        produced = 0
        while not decoder.eof:
            data = stream.read(1 << 20) if decoder.needs_input else b""
            if decoder.needs_input and not data:
                return None
            consumed += len(data)
            if consumed > limit:
                return None
            digest.update(data)
            out = decoder.decompress(data, max_length=min(1 << 20, len(expected) - produced + 1))
            if out != expected[produced:produced + len(out)] or produced + len(out) > len(expected):
                return None
            produced += len(out)
        if produced != len(expected) or decoder.unused_data or stream.read(1):
            return None
        return digest.hexdigest()


def _recover_publication(final: dict, replay_rows: list[dict], build, staging: Path,
                         jsonl_path: Path, summary_path: Path) -> dict:
    """Finish a publication that crashed after the journal's final marker, only with exact proof.

    The journaled marker fixes the rows' content digest, the summary digest and the run-level
    values. The summary is rebuilt from journaled rows and the records file, when present, must
    decode to exactly those rows. Anything else fails closed.
    """
    text = _records_text(replay_rows)
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != final.get("records_content_sha256"):
        raise RJ.JournalError("unproven_publication", "journaled rows differ from the final marker")
    summary = build(final.get("generated_utc"), final.get("posebusters_helper_restarts"))
    if RJ.digest_of(summary) != final.get("summary_body_sha256"):
        raise RJ.JournalError("unproven_publication", "rebuilt summary differs from the final marker")
    present = os.path.lexists(jsonl_path)
    if present:
        try:
            verified_sha256 = _xz_verified_sha256(jsonl_path, text.encode("utf-8"))
        except (OSError, EOFError, lzma.LZMAError, ValueError):
            raise RJ.JournalError("unproven_publication", "existing records are unreadable") from None
        if verified_sha256 is None:
            raise RJ.JournalError("unproven_publication", "existing records differ from the journaled rows")
        summary["records_sha256"] = verified_sha256
    else:
        _stage_records(staging / jsonl_path.name, text)
        summary["records_sha256"] = _sha256(staging / jsonl_path.name)
    _publish(staging, summary, jsonl_path, summary_path, link_records=not present)
    return summary


def run_benchmark(args: argparse.Namespace) -> dict:
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema") != "fd-posebusters-v2-prepared-v1":
        raise ValueError(f"unexpected prepared manifest schema: {manifest.get('schema')!r}")
    targets, coverage, scope, roster_receipt = _validate_plan(args, manifest)
    if scope == "full_cohort":
        _require_symmetry_evaluator()
    binary_sha256 = _sha256(args.ferrumdock)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    resident = _resolve_resident_mc(args.backend, args.scoring, args.resident_mc)
    pb_python = None if args.skip_pb else _lexical_abspath(args.pb_python)
    records: list[dict] = []
    resume = bool(getattr(args, "resume", False))
    journaling = resume or bool(getattr(args, "journal", False))
    jsonl_path = args.out_dir / "runs.jsonl.xz"
    summary_path = args.out_dir / "summary.json"
    journal_path = args.out_dir / RJ.JOURNAL_NAME
    if resume:
        if not args.out_dir.is_dir():
            raise RJ.JournalError("journal_missing", "no output directory to resume")
        if os.path.lexists(summary_path):
            raise RJ.JournalError("committed_summary", "a committed summary exists; nothing to resume")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(jsonl_path) or os.path.lexists(summary_path):
            raise FileExistsError("benchmark receipts already exist; choose a fresh output directory")
        if os.path.lexists(journal_path):
            raise RJ.JournalError("journal_exists", "a run journal exists; use --resume or a fresh output directory")

    plan = [(row["target_id"], seed) for row in targets for seed in args.seeds]
    journal = None
    replayed: dict = {}
    replay = None
    if journaling:
        identity = _journal_identity(args, manifest_sha256, binary_sha256, roster_receipt, resident, targets, scope)
        if resume:
            journal, replay = RJ.RunJournal.reopen(journal_path, identity, plan)
        else:
            journal, replay = RJ.RunJournal.create(journal_path, identity, plan), RJ.Replay()
        replayed = replay.rows
        try:
            if resume and os.path.lexists(summary_path):  # published while the lock was awaited
                raise RJ.JournalError("committed_summary", "a committed summary exists; nothing to resume")
            _check_replayed_rows(replayed, targets, args, resident)
            # Before any helper starts, including complete and final-marker replays that start none.
            if replay.has_pb and not _pb_version_consistent(replay.pb_version, args.skip_pb):
                raise RJ.JournalError("corrupt", "journaled PoseBusters version is inconsistent with skip_pb")
            if resume and replay.final is None and os.path.lexists(jsonl_path):
                raise RJ.JournalError("unproven_publication", "records exist without a journaled final marker")
        except BaseException:
            journal.close()
            raise
    all_replayed = journaling and len(replayed) == len(plan)

    def build_summary(generated_utc: str, restarts: int, pb_version) -> dict:
        return _summary_body(args, manifest, manifest_sha256, binary_sha256, roster_receipt, scope, targets,
                             resident, coverage, records, pb_version, restarts, generated_utc)

    def commit(row: dict) -> None:
        if journal is not None:
            journal.append_row((row["target_id"], row["seed"]), row)
        records.append(row)

    # Publish complete files with no-replace hard links on the same filesystem.
    # Only private staging is removed on failure: final paths may belong to competitors.
    # The journal is entered first so a failed staging setup still releases its lock.
    with (journal if journal is not None else contextlib.nullcontext()), \
            tempfile.TemporaryDirectory(prefix=".fd-pb-receipts-", dir=args.out_dir) as staging:
        if replay is not None and replay.final is not None:
            records.extend(replayed[key] for key in plan)
            _validate_records(records, targets, args.seeds)
            return _recover_publication(
                replay.final, records,
                lambda generated, restarts: build_summary(generated, restarts, replay.pb_version),
                Path(staging), jsonl_path, summary_path)
        staged_records = Path(staging) / jsonl_path.name
        pb_worker = PoseBustersWorker(None if all_replayed else pb_python, timeout_s=args.timeout_s)
        # A resumed run inherits the committed restart allowance and any unrecovered transport fault.
        helper_restarts = replay.restarts if replay is not None else 0
        helper_failed = replay.helper_failed if replay is not None else False
        bound_pb_version = None  # the journal's pb frame, which every replacement helper must reproduce
        try:
            if journal is not None and not all_replayed:
                if replay.has_pb and replay.pb_version != pb_worker.pb_version:
                    raise RJ.JournalError("identity_mismatch", "PoseBusters version differs from the journaled run")
                if not replay.has_pb:
                    if not _pb_version_consistent(pb_worker.pb_version, args.skip_pb):
                        raise RJ.JournalError("identity_mismatch",
                                              "PoseBusters helper version is inconsistent with skip_pb")
                    journal.append_pb(pb_worker.pb_version)
                bound_pb_version = replay.pb_version if replay.has_pb else pb_worker.pb_version
            elif journal is not None and not replay.has_pb:
                raise RJ.JournalError("corrupt", "complete journal lacks its pb frame")
            with tempfile.TemporaryDirectory(prefix="fd-pb-run-") as tmp_root:
                tmp_dir = Path(tmp_root)
                def progress(idx: int) -> None:
                    if idx % 20 == 0 or idx == len(targets):
                        done_ok = sum(1 for r in records if r["status"] == "completed")
                        print(f"[{idx}/{len(targets)}] rows={len(records)} completed={done_ok}", flush=True)

                for idx, row in enumerate(targets, 1):
                    tid = row["target_id"]
                    prep_status = row["prep_status"]
                    if journal is not None and all((tid, s) in replayed for s in args.seeds):
                        records.extend(replayed[(tid, s)] for s in args.seeds)
                        progress(idx)
                        continue
                    input_error = None
                    input_hashes = {}
                    prepared_hashes = _declared_prepared_hashes(row)
                    if prep_status == "prepared":
                        try:
                            tdir = Path(row["target_dir"])
                            for name in PREPARED_FILES:
                                input_hashes[name] = _sha256(tdir / name)
                                if input_hashes[name] != row["prepared_sha256"][name]:
                                    raise ValueError("prepared SHA-256 mismatch: " + name)
                            for name in ("ligand_graph_map.json", "crystal_ligand_heavy.json"):
                                input_hashes[name] = _sha256(tdir / name)
                            geometry_options = ({"verify_reference_graph": True}
                                                if getattr(args, "verify_reference_graph", False) else {})
                            template, heavy, reference, graph_map = _load_target_geometry(tdir, **geometry_options)
                            for key in ("ref_sdf", "rec_pdb"):
                                input_hashes[key] = _sha256(Path(graph_map[key]))
                            sym_perms, sym_method = rep.rdkit_symmetry_permutations(tdir, heavy, reference)
                        except Exception as exc:
                            input_error = f"target artifact validation: {type(exc).__name__}"

                    for seed in args.seeds:
                        if (tid, seed) in replayed:
                            got = replayed[(tid, seed)]
                            if got.get("input_sha256") != input_hashes:
                                raise RJ.JournalError("identity_mismatch", f"{tid} inputs differ from the journaled rows")
                            if prep_status == "prepared" and (
                                    (got["status"] == "input_failed") != (input_error is not None)
                                    or (input_error is not None and got.get("failure_reason") != input_error)
                                    or (input_error is None and got.get("symmetry_status") != sym_method)):
                                raise RJ.JournalError("identity_mismatch",
                                                      f"{tid} input validation differs from the journaled rows")
                            records.append(replayed[(tid, seed)])
                            continue
                        base = _new_row(row, tid, seed, args, resident, prepared_hashes, input_hashes)
                        if prep_status != "prepared":
                            base["status"] = prep_status
                            base["failure_reason"] = "see rejection_reason in hashed prepared manifest"
                            commit(base)
                            continue
                        if input_error is not None:
                            base["status"] = "input_failed"
                            base["failure_reason"] = input_error
                            commit(base)
                            continue
                        base["symmetry_status"] = sym_method
                        if helper_failed:
                            if helper_restarts >= 1:
                                raise RuntimeError("PoseBusters helper recovery exhausted; run aborted without summary")
                            # Recovery never repeats docking for the failed/completed seed.
                            pb_worker.close()
                            pb_worker = PoseBustersWorker(pb_python, timeout_s=args.timeout_s)
                            # Before the restart is counted: the committed rows and allowance stay resumable.
                            if journal is not None and (
                                    not _pb_version_consistent(pb_worker.pb_version, args.skip_pb)
                                    or pb_worker.pb_version != bound_pb_version):
                                raise RJ.JournalError("identity_mismatch",
                                                      "replacement PoseBusters version differs from the journaled run")
                            helper_restarts += 1
                            if journal is not None:
                                journal.append_restart()
                            helper_failed = False
                        # Release scratch artifacts after every attempt, including timeouts and failures.
                        with tempfile.TemporaryDirectory(prefix=f"{tid}_s{seed}_", dir=tmp_dir) as attempt:
                            if journal is not None:
                                journal.append_start((tid, seed))
                            run_dir = Path(attempt) / "dock"
                            tmp_sdf = Path(attempt) / "pred.sdf"
                            cmd = build_dock_command(args, tdir, run_dir, seed, resident["resolved"])
                            lock = args.gpu_lock if args.backend == "cuda" else None
                            t0 = time.monotonic()
                            try:
                                with _optional_lock(lock):
                                    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                          timeout=args.timeout_s)
                            except (subprocess.TimeoutExpired, OSError) as exc:
                                base["status"] = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "dock_failed"
                                base["wall_seconds"] = round(time.monotonic() - t0, 5)
                                base["failure_reason"] = f"dock execution: {type(exc).__name__}"
                                commit(base)
                                continue
                            base["wall_seconds"] = round(time.monotonic() - t0, 5)
                            base["exit_code"] = proc.returncode
                            if proc.returncode != 0 or not (run_dir / "poses.pdbqt").is_file():
                                base["status"] = "dock_failed"
                                base.update(_failure_receipt(run_dir / "manifest.json", proc.returncode))
                                base["failure_reason"] = "nonzero exit or missing poses.pdbqt"
                                commit(base)
                                continue
                            try:
                                base["poses_sha256"] = _sha256(run_dir / "poses.pdbqt")
                                base["run_manifest_sha256"] = _sha256(run_dir / "manifest.json")
                                base.update(_read_manifest_metrics(run_dir / "manifest.json"))
                                measured = _evaluate_run_result(
                                    run_dir / "poses.pdbqt", template, heavy, reference,
                                    sym_perms, graph_map, pb_worker, tmp_sdf, symmetry_method=sym_method,
                                )
                                # Replay refuses a completed row whose helper frames fail the persisted
                                # pose checks, so such an evaluation is journaled as failed instead.
                                if journal is not None and not _MEASURED_CHECKS["pb_pose_checks"](
                                        measured["pb_pose_checks"]):
                                    raise ValueError("PoseBusters pose frame fails the persisted checks")
                                base.update(measured)
                                base["status"] = "completed"
                            except Exception as exc:
                                base["status"] = "eval_failed"
                                base["failure_reason"] = f"result evaluation: {type(exc).__name__}"
                                helper_failed = isinstance(exc, PoseBustersTransportError)
                            except BaseException:
                                # Reap before TemporaryDirectory can remove the helper's inputs.
                                pb_worker.close()
                                raise
                            commit(base)
                    progress(idx)
        finally:
            pb_version = replay.pb_version if all_replayed else pb_worker.pb_version
            pb_worker.close()
        _validate_records(records, targets, args.seeds)
        text = _records_text(records)
        _stage_records(staged_records, text)
        generated = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        summary = build_summary(generated, helper_restarts, pb_version)
        if journal is not None:
            # Durable before any publication, so a crash between the links is provably recoverable.
            journal.append_final(rows=len(records), generated_utc=generated,
                                 posebusters_helper_restarts=helper_restarts,
                                 records_content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                 summary_body_sha256=RJ.digest_of(summary))
        summary["records_sha256"] = _sha256(staged_records)
        _publish(Path(staging), summary, jsonl_path, summary_path, link_records=True)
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
    parser.add_argument("--smoke", action="store_true", help="label diagnostic runs explicitly")
    parser.add_argument("--expected-roster", type=Path, help="frozen author roster; required for full-cohort runs")
    parser.add_argument("--require-full-cohort", action="store_true",
                        help="require full scope (the default); conflicts with --smoke/--max-targets")
    parser.add_argument("--timeout-s", type=int, default=180)
    parser.add_argument("--pb-python", type=Path, default=REPO_ROOT / "data/local/pb-venv/bin/python")
    parser.add_argument("--skip-pb", action="store_true")
    parser.add_argument("--verify-reference-graph", action="store_true",
                        help="verify prepared heavy connectivity and evaluation mapping against the reference SDF with RDKit")
    journal_mode = parser.add_mutually_exclusive_group()
    journal_mode.add_argument("--journal", action="store_true",
                              help="durably journal each terminal row in a private file beside the receipts")
    journal_mode.add_argument("--resume", action="store_true",
                              help="reopen the exact terminal-row prefix of an existing private journal")
    parser.add_argument("--gpu-lock", type=Path, default=Path("/tmp/fd-gpu-bench.lock"))
    args = parser.parse_args()
    args.resident_mc = not args.no_resident_mc

    summary = run_benchmark(args)
    print(json.dumps(summary["aggregates"]["overall"], indent=2))


if __name__ == "__main__":
    main()
