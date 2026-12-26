"""Replay direct CPU cooperative selection on private, paired hard-candidate traces.

First call read_selection with the prepared ligand PDBQT. It checks the archive
against the recorded lineage, selected IDs, scores and output coordinates. Only
then supply the prepared case directory to measure_hits. The v1 producer writes
each lineage and pose pair together and forbids an energy window. Coordinates
stay in the receptor frame.
The trace does not include discarded soft states or prove why a promotion failed.
"""
from dataclasses import dataclass, field
import hashlib
import json
import math
import sys

if __package__:
    from . import steric_lineage as lineage
else:
    import steric_lineage as lineage

bench = lineage.bench
_require = lineage._require
LINEAGE = b"FD_STERIC_LINEAGE"
POSE = b"FD_STERIC_HARD_POSE"
CUTOFF = 2.0


@dataclass(frozen=True)
class Selection:
    serials: tuple
    candidates: dict = field(repr=False)
    published: tuple
    suppressed_by: dict
    after_limit: tuple
    manifest_sha256: str
    stderr_sha256: str
    ligand_sha256: str


def _coordinates(points, count):
    _require(isinstance(points, (tuple, list)) and len(points) == count > 0 and all(
        isinstance(p, (tuple, list)) and len(p) == 3 and all(
            type(v) in (int, float) and -sys.float_info.max <= v <= sys.float_info.max for v in p
        ) for p in points), "invalid heavy coordinates")
    return tuple(tuple(map(float, p)) for p in points)


def _candidates(path, audit, serials):
    digest = hashlib.sha256()
    rows = {}
    pending = None
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if pending is None and not line.startswith((LINEAGE, POSE)):
                continue
            prefix = LINEAGE if pending is None else POSE
            _require(line.startswith(prefix + b"\t") and line.endswith(b"\n"),
                     "expected adjacent lineage and hard pose")
            item = json.loads(line[len(prefix) + 1:], object_pairs_hook=lineage._object)
            _require(isinstance(item, dict), "expected an object")
            if pending is None:
                pending = item
                continue
            for field in ("version", "seed", "ligand_identity_hash", "candidate_id"):
                _require(lineage._uint(item, field) == lineage._uint(pending, field),
                         f"mismatched hard pose {field}")
            ids = item.get("heavy_serials")
            _require(isinstance(ids, list) and all(type(i) is int for i in ids)
                     and tuple(ids) == serials, "wrong heavy atom identity or order")
            pending["heavy_coords"] = _coordinates(item.get("heavy_coords"), len(ids))
            rows[pending["candidate_id"]] = pending
            pending = None
    _require(digest.hexdigest() == audit["stderr_sha256"], "trace changed during replay")
    _require(pending is None and len(rows) == audit["eligible"]["candidates"],
             "incomplete hard poses")
    return rows


def _rmsd(a, b):
    # Match fd_core::Vec3::norm_sq and fd_optim::direct_rmsd summation order.
    total = 0.0
    for (x, y, z), (i, j, k) in zip(a, b, strict=True):
        u, v, w = x - i, y - j, z - k
        total += u * u + v * v + w * w
    _require(math.isfinite(total), "nonfinite RMSD")
    return math.sqrt(total / len(a))


def _select(rows, limit, *, cutoff=CUTOFF):
    _require(math.isfinite(cutoff) and cutoff > 0 and limit > 0, 'invalid selection bounds')
    # In particular, -0.0 and +0.0 compare equal before the native tie key.
    ordered = sorted(rows, key=lambda cid: (rows[cid]["search_objective"],
                                            rows[cid]["chain"], rows[cid]["proposal_index"], cid))
    kept, suppressed = [], {}
    for pos, cid in enumerate(ordered):
        for other in kept:
            if _rmsd(rows[cid]["heavy_coords"], rows[other]["heavy_coords"]) < cutoff:
                suppressed[cid] = other
                break
        else:
            kept.append(cid)
            if len(kept) == limit:
                # The engine never visited the tail. Do not label it redundant.
                return tuple(kept), suppressed, tuple(ordered[pos + 1:])
    return tuple(kept), suppressed, ()


def _checked_poses(path, sha):
    _require(bench.digest(path) == sha, "unexpected PDBQT digest")
    poses = bench.parse_poses(path)
    _require(bench.digest(path) == sha, "PDBQT changed during replay")
    return poses


def read_selection(run_dir, ligand, seed, cfg, *, exit_code):
    """Recover an unrefined CPU v1 selection or raise ValueError for bad evidence."""
    try:
        return _read(run_dir, ligand, seed, cfg, exit_code)
    except (OSError, KeyError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError(f"incomplete selection evidence ({type(exc).__name__})") from exc


def _read(run_dir, ligand, seed, cfg, exit_code):
    audit = lineage.audit_lineage(run_dir, seed, cfg, exit_code=exit_code)
    dock = run_dir / "dock"
    raw = (dock / "manifest.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == audit["manifest_sha256"], "changed manifest")
    run = json.loads(raw, object_pairs_hook=lineage._object)
    config = run["configuration"]
    _require(config.get("rmsd_metric") == "direct" and config.get("rmsd_cutoff_angstrom") == CUTOFF
             and config.get("energy_window") is None
             and config.get("refine_direct", "none") == "none"
             and type(cfg.modes) is int and 0 < cfg.modes,
             "unsupported selection policy")

    ligand_sha = run["inputs"]["ligand"]["pdbqt_sha256"]
    original = _checked_poses(ligand, ligand_sha)
    _require(len(original) == 1, "expected one input molecule")
    template = original[0][0]
    elements = {i: bench.ad_type_element(atom[0][1]) for i, atom in template.items()}
    _require(all(i > 0 and el for i, el in elements.items()), "unknown input atom")
    serials = tuple(i for i, el in elements.items() if el != "H")
    rows = _candidates(run_dir / "stderr.log", audit, serials)
    kept, suppressed, tail = _select(rows, cfg.modes)
    _require(kept == tuple(p["candidate_id"] for p in run["poses"]), "selection mismatch")

    path = dock / "poses.pdbqt"
    artifacts = [a for a in run["artifacts"] if a.get("path") == path.name]
    _require(len(artifacts) == 1 and lineage._uint(artifacts[0], "bytes") == path.stat().st_size,
             "missing or truncated poses")
    poses = _checked_poses(path, artifacts[0].get("sha256"))
    for cid, (atoms, _) in zip(kept, poses, strict=True):
        _require(list(atoms) == list(template) and all(
            atoms[i][0] == atom[0] for i, atom in template.items()), "published atom mismatch")
        for serial, point in zip(serials, rows[cid]["heavy_coords"], strict=True):
            _require(tuple(float(format(x, ".3f")) for x in point) == atoms[serial][1],
                     "published coordinates disagree with hard pose")
    return Selection(serials, rows, kept, suppressed, tail,
                     audit["manifest_sha256"], audit["stderr_sha256"], ligand_sha)


def measure_hits(selection, case_directory):
    """Validate the reference against this run's input before labeling FP64 poses."""
    try:
        ligand = case_directory / "ligand.pdbqt"
        _require(bench.digest(ligand) == selection.ligand_sha256, "reference ligand mismatch")
        paths, _, _, _, reference = bench.load_case(case_directory)
        _require(bench.digest(paths["ligand"]) == selection.ligand_sha256, "changed ligand")
        return _measure_hits(selection, reference)
    except (OSError, KeyError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError(f"incomplete reference evidence ({type(exc).__name__})") from exc


def _measure_hits(selection, reference):
    _require(all(type(i) is int for i in reference) and set(reference) == set(selection.serials),
             "reference atom mismatch")
    points = _coordinates([reference[i] for i in selection.serials], len(selection.serials))
    hits = {cid for cid, row in selection.candidates.items()
            if _rmsd(row["heavy_coords"], points) <= CUTOFF}
    ranks = [i for i, cid in enumerate(selection.published, 1) if cid in hits]
    return dict(eligible_hits=len(hits), published_hits=len(ranks),
                suppressed_hits=len(hits.intersection(selection.suppressed_by)),
                unvisited_hits=len(hits.intersection(selection.after_limit)),
                first_hit=ranks[0] if ranks else 0)
