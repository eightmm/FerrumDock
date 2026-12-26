"""Shared fail-closed cache and reference-graph guard for the frozen-ranking drivers.

Used by run_frozen_ablation.py, confirm_p4_heldout.py, generalization_audit.py and
run_posebusters_v2.py consumers.  Nothing here recomputes science: it only decides whether a
stored artifact may stand in for a fresh computation, and refuses (CacheError) otherwise.

* ``load_pb_runner`` / ``verified_geometry``: import the PoseBusters v2 runner from an explicit
  path and refuse a runner whose ``_load_target_geometry`` cannot enforce
  ``verify_reference_graph`` (stale copy -> TypeError "unexpected keyword argument").  There is no
  fallback to unverified geometry.
* ``validate_dock_run`` / ``stage_dock_run``: a dock run directory is a cache hit only with a
  receipt that matches identity, task, seed, binary/PTX/config/input hashes, artifact checksums and
  parsed poses/scores.  ``no_valid_pose`` is never a hit.  Runs are produced in private staging and
  promoted by one rename.
* ``write_feature_table`` / ``load_feature_table``: scorer feature TSVs with a completion sidecar
  that binds scorer binary, coordinate mode, saturation, task set, seeds, header, rows and checksum.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

DOCK_SCHEMA = "fd-dock-run-v1"
RECEIPT_SCHEMA = "fd-frozen-dock-cache-receipt-v1"
RECEIPT_NAME = "cache_receipt.json"
FEATURE_SCHEMA = "fd-frozen-feature-cache-v1"
FEATURE_META_SUFFIX = ".cache.json"
_HEX64 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_DOCK_FILES = ("poses.pdbqt", "scores.tsv")
RAW_COLS = (
    "vina_inter", "vina_intra", "vinardo_inter", "vinardo_intra", "hbond", "pi_parallel", "pi_tshaped",
    "cation_pi", "ionic_attract", "ionic_repulse", "hydrophobic_sat", "torsion_strain", "electrostatic",
    "vdw", "buried_polar", "halogen_bond",
)
_TAIL = ("hbond_count", "pi_count", "catpi_count", "ionic_count", "hydro_count", "torsion_count",
         "halogen_count", "valid", "degen_rings", "unsupported_flags", "emp_ns", "lig_heavy", "lig_rot")
FEATURE_HEADER = ("target", "seed", "cid", "orig_rank", *RAW_COLS, *_TAIL)  # run_frozen_ablation
HELDOUT_HEADER = ("target", "orig_rank", "seed", "cid", *RAW_COLS, *_TAIL)  # confirm_p4_heldout


class CacheError(RuntimeError):
    """The cache entry or runner cannot be trusted; ``reason`` is a stable short code."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest_of(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def _hex64(value) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _is_int(value) -> bool:
    return type(value) is int


def _fsync_path(path: Path, directory: bool = False) -> None:
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_text(path: Path, text: str) -> None:
    """Write `path` completely or not at all (same-directory temp file, fsync, rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        with _suppress():
            os.unlink(tmp)
        raise
    _fsync_path(path.parent, directory=True)


class _suppress:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return exc_type is not None and issubclass(exc_type, OSError)


# --------------------------------------------------------------------------------------------
# Reference-graph guard
# --------------------------------------------------------------------------------------------
def require_reference_graph_support(module) -> None:
    """Raise unless `module._load_target_geometry` accepts a `verify_reference_graph` flag."""
    func = getattr(module, "_load_target_geometry", None)
    if not callable(func):
        raise CacheError("stale_reference_graph_api", "runner has no _load_target_geometry")
    try:
        parameter = inspect.signature(func).parameters.get("verify_reference_graph")
    except (TypeError, ValueError) as exc:
        raise CacheError("stale_reference_graph_api", f"unreadable signature: {exc}") from None
    usable = (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    if parameter is None or parameter.kind not in usable:
        raise CacheError(
            "stale_reference_graph_api",
            f"{getattr(module, '__file__', module)} lacks verify_reference_graph; "
            "refusing to evaluate against an unverified crystal reference",
        )


def load_pb_runner(repo: Path):
    """Import `repo`/benchmarks/posebusters_v2/run_posebusters_v2.py by explicit path and check it."""
    path = (Path(repo) / "benchmarks/posebusters_v2/run_posebusters_v2.py").resolve()
    if not path.is_file():
        raise CacheError("runner_missing", str(path))
    existing = sys.modules.get("run_posebusters_v2")
    if existing is not None and Path(getattr(existing, "__file__", "") or "").resolve() == path:
        module = existing
    else:
        spec = importlib.util.spec_from_file_location("run_posebusters_v2", path)
        if spec is None or spec.loader is None:
            raise CacheError("runner_missing", str(path))
        module = importlib.util.module_from_spec(spec)
        previous = sys.modules.get("run_posebusters_v2")
        sys.modules["run_posebusters_v2"] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            if previous is None:
                sys.modules.pop("run_posebusters_v2", None)
            else:
                sys.modules["run_posebusters_v2"] = previous
            raise
    require_reference_graph_support(module)
    return module


def verified_geometry(pb, target_dir: Path):
    """`_load_target_geometry` with reference-graph verification forced on (never optional)."""
    require_reference_graph_support(pb)
    return pb._load_target_geometry(Path(target_dir), verify_reference_graph=True)


# --------------------------------------------------------------------------------------------
# Dock-run cache
# --------------------------------------------------------------------------------------------
def _load_json_object(path: Path, what: str) -> dict:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"),
                         parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)))
    except (OSError, ValueError, RecursionError) as exc:
        raise CacheError("unparseable", f"{what}: {type(exc).__name__}") from None
    if not isinstance(doc, dict):
        raise CacheError("unparseable", f"{what} is not a JSON object")
    return doc


def _count_pdbqt_models(path: Path) -> int:
    models = ends = 0
    inside = False
    try:
        text = path.read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError) as exc:
        raise CacheError("unparseable", f"poses.pdbqt: {type(exc).__name__}") from None
    for line in text.splitlines():
        if line.startswith("MODEL "):
            if inside:
                raise CacheError("unparseable", "poses.pdbqt nested MODEL")
            inside = True
            models += 1
        elif line.startswith("ENDMDL"):
            if not inside:
                raise CacheError("unparseable", "poses.pdbqt ENDMDL without MODEL")
            inside = False
            ends += 1
        elif inside and line.startswith(("ATOM  ", "HETATM")):
            try:
                coords = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            except ValueError:
                raise CacheError("unparseable", "poses.pdbqt atom coordinates") from None
            if not all(math.isfinite(c) for c in coords):
                raise CacheError("unparseable", "poses.pdbqt non-finite coordinate")
    if inside or models != ends or models == 0:
        raise CacheError("unparseable", "poses.pdbqt models are missing or unterminated")
    return models


def _count_score_rows(path: Path) -> int:
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream, delimiter="\t"))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise CacheError("unparseable", f"scores.tsv: {type(exc).__name__}") from None
    if len(rows) < 2 or "rank" not in rows[0] or "reported_score" not in rows[0]:
        raise CacheError("unparseable", "scores.tsv lacks header or rows")
    header = rows[0]
    rank_i, score_i = header.index("rank"), header.index("reported_score")
    for expected_rank, row in enumerate(rows[1:], 1):
        if len(row) != len(header):
            raise CacheError("unparseable", "scores.tsv ragged row")
        try:
            rank, score = int(row[rank_i]), float(row[score_i])
        except ValueError:
            raise CacheError("unparseable", "scores.tsv number") from None
        if rank != expected_rank or not math.isfinite(score):
            raise CacheError("unparseable", "scores.tsv rank order or non-finite score")
    return len(rows) - 1


def _artifact_table(run_dir: Path, manifest: dict) -> dict[str, dict]:
    listed = manifest.get("artifacts")
    if not isinstance(listed, list):
        raise CacheError("schema", "manifest artifacts")
    table = {}
    for item in listed:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise CacheError("schema", "manifest artifact entry")
        table[item["name"]] = item
    out = {}
    for name in _DOCK_FILES:
        item = table.get(name)
        path = run_dir / name
        if item is None or item.get("path") != name:
            raise CacheError("incomplete", f"manifest does not list {name}")
        if path.is_symlink() or not path.is_file():
            raise CacheError("incomplete", f"{name} missing or not a regular file")
        actual = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        if not _hex64(item.get("sha256")) or item["sha256"] != actual["sha256"] \
                or not _is_int(item.get("bytes")) or item["bytes"] != actual["bytes"]:
            raise CacheError("checksum", f"{name} differs from the manifest")
        out[name] = actual
    return out


def validate_dock_run(run_dir: Path, *, task_id: str, seed: int, binary_sha256: str,
                      backend: str = "cpu", ptx_sha256: str | None = None,
                      configuration: dict | None = None, input_sha256: dict | None = None,
                      config_sha256: str | None = None, max_poses: int | None = None,
                      requested_box: dict | None = None, scoring: str | None = None,
                      pdbqt_sha256: dict | None = None) -> dict:
    """Return the receipt of a complete, identity-matching dock run, else raise CacheError.

    `configuration` entries must equal manifest["configuration"]; `input_sha256` maps
    ``receptor``/``ligand`` to the expected .fdmol digests.
    """
    run_dir = Path(run_dir)
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise CacheError("incomplete", f"{run_dir} is not a directory")
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise CacheError("incomplete", "manifest.json missing")
    manifest = _load_json_object(manifest_path, "manifest.json")
    if manifest.get("schema_version") != DOCK_SCHEMA:
        raise CacheError("schema", f"schema_version {manifest.get('schema_version')!r}")
    status = manifest.get("status")
    if status == "no_valid_pose":
        raise CacheError("no_valid_pose", f"{task_id} produced no valid pose; not a cache hit")
    if status != "completed" or not _is_int(manifest.get("exit_code")) or manifest["exit_code"] != 0:
        raise CacheError("incomplete", f"status {status!r} exit_code {manifest.get('exit_code')!r}")
    conf = manifest.get("configuration")
    build = manifest.get("build")
    if not isinstance(conf, dict) or not isinstance(build, dict):
        raise CacheError("schema", "configuration/build objects")
    if not _is_int(seed) or not _is_int(conf.get("seed")) or conf["seed"] != seed:
        raise CacheError("seed", f"manifest seed {conf.get('seed')!r} != {seed!r}")
    if conf.get("backend") != backend:
        raise CacheError("config", f"backend {conf.get('backend')!r} != {backend!r}")
    if not _hex64(binary_sha256) or build.get("executable_sha256") != binary_sha256:
        raise CacheError("binary_hash", "manifest executable_sha256 differs from the expected binary")
    cuda = manifest.get("cuda_execution")
    if backend == "cuda" or ptx_sha256 is not None:
        if not isinstance(cuda, dict) or not _hex64(ptx_sha256) or cuda.get("ptx_sha256") != ptx_sha256:
            raise CacheError("ptx_hash", "manifest PTX digest differs from the expected one")
    elif cuda is not None:
        raise CacheError("ptx_hash", "CPU task carries unexpected CUDA execution data")
    for key, want in (configuration or {}).items():
        if key not in conf or canonical(conf[key]) != canonical(want):
            raise CacheError("config", f"configuration.{key} {conf.get(key)!r} != {want!r}")
    manifest_config_sha = conf.get("config_sha256")
    if not _hex64(manifest_config_sha) or (config_sha256 is not None and manifest_config_sha != config_sha256):
        raise CacheError("config_hash", "configuration.config_sha256 missing or differs")
    for role, want in (input_sha256 or {}).items():
        got = (manifest.get("inputs") or {}).get(role, {}).get("fdmol_sha256") \
            if isinstance(manifest.get("inputs"), dict) and isinstance(manifest["inputs"].get(role), dict) else None
        if got != want:
            raise CacheError("input_hash", f"inputs.{role}.fdmol_sha256 differs")
    if requested_box is not None:
        box = manifest.get('box')
        if not isinstance(box,dict) or box.get('source')!='box-json' or any(
                box.get(k+'_angstrom')!=requested_box[k] for k in ('center','size')):
            raise CacheError('box','physical box mismatch')
    if scoring is not None and manifest.get('objective',{}).get('scoring_profile')!=scoring:
        raise CacheError('scoring','unexpected scoring profile')
    for role,want in (pdbqt_sha256 or {}).items():
        if not _hex64(want) or manifest['inputs'][role].get('pdbqt_sha256')!=want:
            raise CacheError('input_hash',f'{role} PDBQT changed')
    artifacts = _artifact_table(run_dir, manifest)
    n_poses = _count_pdbqt_models(run_dir / "poses.pdbqt")
    n_scores = _count_score_rows(run_dir / "scores.tsv")
    effort = manifest.get("effort") if isinstance(manifest.get("effort"), dict) else {}
    poses = manifest.get("poses")
    if (n_poses != n_scores or not isinstance(poses, list) or len(poses) != n_poses
            or effort.get("num_modes_written") != n_poses
            or (max_poses is not None and n_poses > max_poses)):
        raise CacheError("tasks", "pose count differs between poses.pdbqt, scores.tsv and manifest")
    receipt = {
        "schema": RECEIPT_SCHEMA, "task_id": task_id, "seed": seed, "backend": backend,
        "binary_sha256": binary_sha256, "ptx_sha256": ptx_sha256, "config_sha256": manifest_config_sha,
        "manifest_sha256": sha256_file(manifest_path), "artifacts": artifacts, "pose_count": n_poses,
    }
    receipt['request_sha256'] = digest_of(dict(configuration=configuration,box=requested_box,
        scoring=scoring,pdbqt=pdbqt_sha256,inputs=input_sha256,limit=max_poses))
    stored_path = run_dir / RECEIPT_NAME
    if stored_path.exists():
        if stored_path.is_symlink():
            raise CacheError("identity", "receipt is a symlink")
        stored = _load_json_object(stored_path, RECEIPT_NAME)
        if canonical(stored) != canonical(receipt):
            raise CacheError("identity", "stored receipt differs from the recomputed one")
    return receipt


def stage_dock_run(final_dir: Path, produce, **expected) -> dict:
    """Return a validated cache hit, else run `produce(staging)` and promote with one rename.

    A present but invalid final directory is moved aside to ``<name>.rejected-N`` (never
    deleted, never reused); a failed or invalid production leaves no final directory.
    """
    final_dir = Path(final_dir)
    if os.path.lexists(final_dir):
        try:
            receipt = validate_dock_run(final_dir, **expected)
            if not (final_dir / RECEIPT_NAME).exists():
                raise CacheError("incomplete", "no cache receipt")
            return receipt
        except CacheError:
            n = 0
            while os.path.lexists(final_dir.with_name(f"{final_dir.name}.rejected-{n}")):
                n += 1
            os.rename(final_dir, final_dir.with_name(f"{final_dir.name}.rejected-{n}"))
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{final_dir.name}.staging-", dir=final_dir.parent))
    try:
        produce(staging)
        receipt = validate_dock_run(staging, **expected)
        text = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with (staging / RECEIPT_NAME).open("x", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        for child in staging.iterdir():
            _fsync_path(child)
        _fsync_path(staging, directory=True)
        os.rename(staging, final_dir)  # fails if a competitor created final_dir meanwhile
        _fsync_path(final_dir.parent, directory=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return receipt


# --------------------------------------------------------------------------------------------
# Feature-table cache
# --------------------------------------------------------------------------------------------
def feature_identity(*, kind: str, coord_mode: str, saturation: bool, scorer_binary_sha256: str,
                     seeds, targets, header) -> dict:
    return {"kind": kind, "coord_mode": coord_mode, "saturation": bool(saturation),
            "scorer_binary_sha256": scorer_binary_sha256, "seeds": [int(s) for s in seeds],
            "targets": sorted(targets), "header": list(header)}


def _meta_path(path: Path) -> Path:
    return path.with_name(path.name + FEATURE_META_SUFFIX)


def _scan_feature_rows(path: Path, identity: dict) -> dict:
    header = identity["header"]
    seeds, targets = set(identity["seeds"]), set(identity["targets"])
    seen_keys, per_task, invalid = set(), {}, 0
    try:
        stream = path.open(newline="", encoding="utf-8")
    except OSError as exc:
        raise CacheError("incomplete", f"feature table: {type(exc).__name__}") from None
    with stream:
        reader = csv.reader(stream, delimiter="\t")
        try:
            got_header = next(reader, None)
            if got_header != header:
                raise CacheError("schema", "feature table header differs from the expected columns")
            numeric = [i for i, name in enumerate(header)
                       if name not in ("target", "seed", "cid", "orig_rank")]
            ti, si, ci, vi = (header.index(n) for n in ("target", "seed", "cid", "valid"))
            n_rows = 0
            for row in reader:
                if len(row) != len(header):
                    raise CacheError("unparseable", "feature table ragged row")
                try:
                    seed, cid = int(row[si]), int(row[ci])
                    values = [float(row[i]) for i in numeric]
                except ValueError:
                    raise CacheError("unparseable", "feature table number") from None
                if not all(math.isfinite(v) for v in values):
                    raise CacheError("unparseable", "feature table non-finite value")
                if row[ti] not in targets or seed not in seeds:
                    raise CacheError("tasks", f"unplanned task {row[ti]}-{seed}")
                valid = float(row[vi])
                if valid not in (0.0, 1.0):
                    raise CacheError("unparseable", "valid flag must be 0 or 1")
                invalid += valid == 0.0
                key = (row[ti], seed, cid)
                if key in seen_keys:
                    raise CacheError("tasks", f"duplicate candidate {key}")
                seen_keys.add(key)
                per_task[row[ti], seed] = per_task.get((row[ti], seed), 0) + 1
                n_rows += 1
        except csv.Error as exc:
            raise CacheError("unparseable", f"feature table: {exc}") from None
    expected_tasks = {(t, s) for t in targets for s in seeds}
    if set(per_task) != expected_tasks:
        raise CacheError("tasks", f"{len(expected_tasks - set(per_task))} planned tasks have no poses "
                                  "(no_valid_pose tasks are not cacheable)")
    return {"rows": n_rows, "invalid_rows": invalid}


def write_feature_table(path: Path, staged: Path, identity: dict) -> dict:
    """Validate the already-written `staged` TSV against `identity`, then publish atomically.

    The TSV is renamed into place first and the sidecar (completion marker) last, so a crash
    leaves either nothing trusted or a complete pair.
    """
    path, staged = Path(path), Path(staged)
    scan = _scan_feature_rows(staged, identity)
    meta = {"schema": FEATURE_SCHEMA, "identity": identity, "identity_sha256": digest_of(identity),
            "tsv_sha256": sha256_file(staged), "tsv_bytes": staged.stat().st_size, **scan}
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = _meta_path(path)
    with _suppress():
        meta_path.unlink()  # the old marker must not vouch for the replacement
    _fsync_path(staged)
    os.replace(staged, path)
    _fsync_path(path.parent, directory=True)
    atomic_write_text(meta_path, json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return meta


def load_feature_table(path: Path, expected: dict) -> list[dict]:
    """Return the table's rows (dicts of strings) if it is a complete cache for `expected`."""
    path = Path(path)
    meta_path = _meta_path(path)
    if path.is_symlink() or not path.is_file() or meta_path.is_symlink() or not meta_path.is_file():
        raise CacheError("incomplete", f"{path.name} or its {FEATURE_META_SUFFIX} completion marker is missing")
    meta = _load_json_object(meta_path, meta_path.name)
    if set(meta) != {"schema", "identity", "identity_sha256", "tsv_sha256", "tsv_bytes", "rows", "invalid_rows"} \
            or meta["schema"] != FEATURE_SCHEMA:
        raise CacheError("schema", "feature cache sidecar fields")
    try:
        identity_ok = canonical(meta["identity"]) == canonical(expected) \
            and meta["identity_sha256"] == digest_of(expected)
    except (TypeError, ValueError):
        identity_ok = False
    if not identity_ok:
        diff = sorted(k for k in set(expected) | set(meta["identity"] if isinstance(meta["identity"], dict) else {})
                      if not isinstance(meta["identity"], dict)
                      or canonical(meta["identity"].get(k)) != canonical(expected.get(k)))
        raise CacheError("identity", "differs in: " + ", ".join(diff))
    if not _hex64(meta["tsv_sha256"]) or meta["tsv_sha256"] != sha256_file(path) \
            or meta["tsv_bytes"] != path.stat().st_size:
        raise CacheError("checksum", "feature table differs from its completion marker")
    scan = _scan_feature_rows(path, expected)
    if scan["rows"] != meta["rows"] or scan["invalid_rows"] != meta["invalid_rows"]:
        raise CacheError("tasks", "row counts differ from the completion marker")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))
