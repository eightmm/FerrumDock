"""Offline attribution of eligible hard candidates and published CPU poses.

Use compare_engines.commands for the cooperative arm, append --audit-steric-lineage
and capture stderr.log beside dock/ in a fresh run directory. Supply that process's
exit code to audit_lineage. Keep timing experiments separate from tracing.

Roots identify independent initializations in one run. A bank restart can inherit
a promoted root. Absence from the trace says nothing about unobserved proposals,
rejected promotions or membership in the bank. No coordinates enter this audit.
"""
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter

if __package__:
    from . import compare_engines as bench
else:
    import compare_engines as bench


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _object(pairs):
    data = dict(pairs)
    _require(len(pairs) == len(data), "duplicate JSON field")
    return data


def _uint(data, key):
    value = data.get(key)
    _require(type(value) is int and 0 <= value < 2**64, f"invalid {key}")
    return value


def _check_row(row, seed, ligand, receipt):
    _require(isinstance(row, dict) and _uint(row, "version") == 1, "unknown trace version")
    _require(_uint(row, "seed") == seed and _uint(row, "ligand_identity_hash") == ligand,
             "trace from another run")
    slot, original = _uint(row, "slot"), _uint(row, "original_walker")
    level = _uint(row, "source_level")
    objective = row.get("search_objective")
    _require(slot == _uint(row, "chain") < 16 and original < 16 and level == original % 4
             and _uint(row, "promotion_generation") == int(level != 0)
             and _uint(row, "current_level") == 0
             and type(objective) in (float, int)
             and -sys.float_info.max <= objective <= sys.float_info.max,
             "invalid hard candidate")
    event, source = row.get("event"), row.get("source")
    promoted = event in ("checkpoint_promotion", "terminal_promotion")
    fresh = source in ("fresh", "fresh_fallback")
    _require((promoted or event in ("initialization", "prefix_mc", "suffix_mc", "fresh_restart"))
             and promoted == bool(slot % 4)
             and (source == "independent" or fresh or source == "bank")
             and (source == "independent" or event in ("fresh_restart", "suffix_mc"))
             and (event != "fresh_restart" or fresh)
             and (source != "fresh" or slot in receipt["fresh_slots"])
             and (source not in ("bank", "fresh_fallback") or slot in receipt["bank_slots"])
             and (source == "bank" or original == slot)
             and _uint(row, "restart_generation") == int(source != "independent"),
             "invalid event or restart source")
    cid, root = _uint(row, "candidate_id"), _uint(row, "root_id")
    proposal = _uint(row, "proposal_index")
    if event in ("initialization", "fresh_restart"):
        _require(0 < root == cid and row.get("parent_id", 0) is None
                 and row.get("source_epoch", 0) is None
                 and (proposal == 0) == (event == "initialization"), "invalid new root")
    else:
        # The v1 controller groups eight proposals per epoch. A soft parent or
        # an infeasible current state need not have an emitted row.
        _require(0 < root <= _uint(row, "parent_id") < cid and (promoted or proposal > 0)
                 and _uint(row, "source_epoch") == max(0, proposal - 1) // 8,
                 "invalid ancestry or epoch")
    return cid


def _read_trace(path, seed, ligand, receipt):
    expected = _uint(receipt, "hard_archive_entries")
    rows, owners, initial, restarts = {}, {}, {}, {}
    donors = set()
    previous = 0
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.startswith(b"FD_STERIC_LINEAGE"):
                continue
            _require(line.startswith(b"FD_STERIC_LINEAGE\t") and line.endswith(b"\n"),
                     "malformed or truncated trace")
            row = json.loads(line.split(b"\t", 1)[1], object_pairs_hook=_object)
            cid = _check_row(row, seed, ligand, receipt)
            _require(cid > previous and len(rows) < expected,
                     "duplicate, unordered or excess candidate")
            previous = cid
            root, walker = row["root_id"], row["original_walker"]
            _require(owners.setdefault(root, walker) == walker, "conflicting root owner")
            for ancestor in (root, row["parent_id"]):
                if ancestor in rows:
                    _require(rows[ancestor]["root_id"] == root, "inconsistent ancestry")
            if row["source"] == "independent":
                _require(initial.setdefault(walker, root) == root, "conflicting initial root")
            elif row["source"] == "bank":
                _require(root in donors, "unobserved bank donor root")
            elif row["event"] != "fresh_restart":
                _require(root in rows and rows[root]["event"] == "fresh_restart"
                         and rows[root]["source"] == row["source"], "unobserved fresh restart")
            if row["event"] in ("initialization", "prefix_mc", "checkpoint_promotion"):
                # Only these hard observations may supply a donor at the sole checkpoint.
                donors.add(root)
            if row["event"] in ("fresh_restart", "suffix_mc"):
                origin = row["source"], root
                _require(restarts.setdefault(row["slot"], origin) == origin, "conflicting suffix root")
            rows[cid] = row
    _require(len(rows) == expected, "incomplete hard archive")
    events = Counter(r["event"] for r in rows.values())
    for event, field in (("checkpoint_promotion", "checkpoint_promotions_qualified"),
                         ("terminal_promotion", "terminal_promotions_qualified"),
                         ("fresh_restart", "fresh_restarts_installed")):
        _require(events[event] == _uint(receipt, field), f"wrong {event} count")
    # An attempted move, or a bank restart with no feasible suffix candidates,
    # need not emit an archive entry. The observed counts are lower bounds.
    _require(events["initialization"] <= _uint(receipt, "initialization_attempts")
             and events["prefix_mc"] + events["suffix_mc"] <= _uint(receipt, "mutation_attempts"),
             "more hard observations than attempts")
    observed = Counter(source for source, _ in restarts.values())
    installed = _uint(receipt, "bank_restarts_installed")
    underfill = _uint(receipt, "bank_underfill")
    _require(observed["bank"] <= installed and observed["fresh_fallback"] <= underfill
             and installed + underfill <= len(receipt["bank_slots"]), "inconsistent bank restarts")
    return rows, digest.hexdigest()


def _published(run, rows, raw):
    scores = [a for a in run["artifacts"] if a.get("path") == "scores.tsv"]
    _require(len(scores) == 1 and _uint(scores[0], "bytes") == len(raw)
             and scores[0]["sha256"] == hashlib.sha256(raw).hexdigest(), "unbound scores.tsv")
    table = csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t")
    _require(table.fieldnames and len(set(table.fieldnames)) == len(table.fieldnames),
             "invalid scores header")
    poses = run["poses"]
    _require(0 < len(poses) == _uint(run["effort"], "num_modes_written"), "wrong pose count")
    ranked = {}
    for rank, (pose, score) in enumerate(zip(poses, table, strict=True), 1):
        _require(None not in score and None not in score.values(), "malformed scores row")
        cid = _uint(pose, "candidate_id")
        _require(cid in rows and cid not in ranked, "unknown or duplicate published candidate")
        row = rows[cid]
        for key, value in (("rank", rank), ("candidate_id", cid), ("chain_id", row["chain"]),
                           ("proposal_index", row["proposal_index"])):
            _require(_uint(pose, key) == value and score.get(key) == str(value),
                     f"published {key} mismatch")
        # Both native writers emit six digits after the decimal point.
        objective = format(row["search_objective"], ".6f")
        _require(score.get("search_objective") == objective
                 and type(pose.get("search_objective")) in (float, int)
                 and pose["search_objective"] == float(objective)
                 and pose.get("feasible") is True and score.get("feasible") == "true",
                 "published hard objective or feasibility mismatch")
        ranked[cid] = row
    return list(ranked.values())


def audit_lineage(run_dir, seed, cfg, *, exit_code):
    """Return source counts or raise ValueError for an unreadable or inconsistent run."""
    _require(type(exit_code) is int and exit_code == 0, "unsuccessful command")
    _require(type(seed) is int and type(getattr(cfg, "fd_steric_comparison_cap", None)) is int
             and getattr(cfg, "fd_chains", None) == 16 and getattr(cfg, "fd_backend", None) == "cpu",
             "expected a CPU v1 comparison")
    try:
        return _audit(run_dir, seed, cfg)
    except (KeyError, AttributeError, TypeError, OSError, csv.Error) as exc:
        raise ValueError(f"incomplete lineage evidence ({type(exc).__name__})") from exc


def _audit(run_dir, seed, cfg):
    work = bench.paired_work(run_dir, bench.COOPERATIVE_ENGINE, seed, cfg)
    dock = run_dir / "dock"
    raw = (dock / "manifest.json").read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == work["manifest_sha256"], "changed manifest")
    run = json.loads(raw, object_pairs_hook=_object)
    receipt = work["steric_cooperative"]
    for key, expected in (("fresh_slots", [0, 4]), ("bank_slots", [8, 12]),
                          ("checkpoint_fraction", [2, 3])):
        _require(receipt.get(key) == expected and all(type(x) is int for x in receipt[key]),
                 f"unexpected v1 {key}")
    levels = receipt["slot_lambdas_repeating"]
    _require(levels == [1.0, 0.8, 0.6, 0.4] and all(type(x) is float for x in levels)
             and _uint(run["effort"], "feasible_candidates_observed")
             == _uint(receipt, "hard_archive_entries"), "inconsistent v1 archive")
    sha = run["inputs"]["ligand"]["pdbqt_sha256"]
    _require(isinstance(sha, str) and re.fullmatch("[a-f0-9]{64}", sha), "invalid ligand digest")
    rows, trace_sha = _read_trace(run_dir / "stderr.log", seed, int(sha[:16], 16), receipt)
    final = _published(run, rows, (dock / "scores.tsv").read_bytes())

    def counts(group):
        return dict(candidates=len(group), roots=len({r["root_id"] for r in group}),
                    source_levels=[sum(r["source_level"] == i for r in group) for i in range(4)],
                    events=dict(Counter(r["event"] for r in group)),
                    sources=dict(Counter(r["source"] for r in group)))

    return dict(manifest_sha256=work["manifest_sha256"], stderr_sha256=trace_sha,
                seed=seed, eligible=counts(rows.values()), published=counts(final),
                top1=counts(final[:1]))
