"""Analyze fixed-coordinate FerrumScore S0 reranking of archived FerrumDock Vina poses."""

import argparse
from collections import Counter
import hashlib
import json
import lzma
import math
from pathlib import Path
import random
import re

HERE = Path(__file__).resolve().parent
SEEDS = range(42, 52)
RANKS = (1, 3, 9)
DRAWS = 10_000
BOOTSTRAP_SEED = 20261209
SOURCES = {
    "152": ("cuda_budget_sweep_2026-12-09", "03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208"),
    "153": ("frozen_candidate_rerank_2026-12-09", "23c8ea67c764a9d8e48322158528e356843ed818d0b4df1a63f8b7f01bd4ff60"),
}
TERMS = ("inter_lj_repulsive", "inter_lj_attractive", "inter_steric_barrier",
         "intra_lj_repulsive", "intra_lj_attractive", "ferrum_physical_score")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scalar(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def count(value):
    return value if type(value) is int and value >= 0 else None


def sha(value):
    return value if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) else None


def label(value):
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9 ._():+-]{1,160}", value) else None


def receipt(path):
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        return {}, "missing"
    except (OSError, UnicodeError, ValueError):
        return {}, "invalid_receipt"
    return (value, None) if isinstance(value, dict) else ({}, "invalid_receipt")


def clustered(rows, metric, draws):
    by_target = {}
    for row in rows:
        a = row["original_hits"][str(metric)]
        b = row["reranked_hits"][str(metric)]
        target = row["target"]
        num, den = by_target.get(target, (0, 0))
        by_target[target] = num + int(b) - int(a), den + 1
    samples = []
    for draw in draws:
        num = den = 0
        for target in draw:
            if target in by_target:
                x, n = by_target[target]
                num += x
                den += n
        if den:
            samples.append(100 * num / den)
    if not samples:
        return None
    samples.sort()
    value = 100 * sum(num for num, _ in by_target.values()) / len(rows)
    confidence = [samples[round((len(samples)-1)*p)] for p in (0.025, 0.975)]
    return value, *confidence


def metadata(path):
    raw, error = receipt(path)
    if error:
        return {"status": error}
    out = {}
    gpu = raw.get("gpu")
    gpu = gpu if isinstance(gpu, dict) else {}
    for field in ("target", "stage", "arm", "rustc", "cargo", "python", "device_name", "binding_method", "driver", "cpu_model",
                  "compute_capability", "profile_id", "precision", "backend"):
        value = raw.get(field, gpu.get("name" if field == "device_name" else field))
        if field in ("rustc", "cargo") and isinstance(value, str):
            version = value.partition("\n")[0]
            value = version if re.fullmatch(rf"{field} [0-9]+\.[0-9]+\.[0-9]+ \([a-f0-9]{{7,40}} [0-9-]+\)", version) else None
        if label(value) is not None:
            out[field] = value
    for field in ("binary_sha256", "ferrumdock_sha256", "source_seal_sha256", "binary_seal_sha256",
                  "source_manifest_sha256", "panel_manifest_sha256", "ptx_sha256", "worker_sha256"):
        if sha(raw.get(field)):
            out[field] = raw[field]
    for field in ("runtime_base_revision", "source_revision", "runtime_revision"):
        value = raw.get(field)
        if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{40}", value):
            out[field] = value
    for field in ("shard", "allocated_logical_cpus", "cpu_threads"):
        if count(raw.get(field)) is not None:
            out[field] = raw[field]
    return out


def environments(root):
    return sorted((metadata(path) for path in (root / "environment").rglob("*.json")),
                  key=lambda row: json.dumps(row, sort_keys=True))


def operational_evidence(path):
    value, error = receipt(path)
    stages = value.get("stages")
    if error or not isinstance(stages, list):
        raise ValueError("operational evidence requires a stages list")
    fields = {"seed", "wall_seconds", "timeout_seconds", "attempts", "chains", "mc_steps", "local_evals",
              "joint_evaluations", "proposals_attempted"}
    result = []
    for stage in stages:
        if not isinstance(stage, dict) or not label(stage.get("stage")) or not label(stage.get("status")):
            raise ValueError("invalid operational evidence stage")
        record = {key: stage[key] for key in ("stage", "status", "target", "job_id") if label(stage.get(key))}
        for key in fields:
            number = scalar(stage.get(key))
            if number is not None and number >= 0:
                record[key] = number
        note = stage.get("note")
        if note is not None:
            if not isinstance(note, str) or not re.fullmatch(r"[A-Za-z0-9 .,_:;()+'%-]{1,500}", note):
                raise ValueError("operational evidence note must be bounded, sanitized prose")
            record["note"] = note
        result.append(record)
    return result


def historical(expected):
    indices = {}
    for pr, (directory, pinned) in SOURCES.items():
        path = HERE.parent / directory / "attempts.jsonl.xz"
        if digest(path) != pinned:
            raise ValueError(f"archive #{pr} digest mismatch")
        index = {}
        with lzma.open(path, "rt") as stream:
            for row in map(json.loads, stream):
                if row.get("preset") != "c128-s30" or row.get("engine") != "fd-cuda":
                    continue
                key = row["target"], row["seed"]
                if key in index or key not in expected:
                    raise ValueError(f"invalid #{pr} archive key {key}")
                index[key] = row
        if set(index) != expected:
            raise ValueError(f"incomplete #{pr} cohort")
        indices[pr] = index
    out = {}
    for key in expected:
        baseline, frozen = (indices[pr][key] for pr in ("152", "153"))
        original = baseline["direct_rmsd_by_rank"]
        if (baseline["status"] != "success" or frozen["archived_dock_status"] != "success" or frozen["source"] != "152"
                or not 1 <= len(original) <= 9 or original != frozen["original_ranked_direct_rmsd"]
                or frozen["arm"] != "c128-s30" or any(not sha(baseline.get(field)) or baseline[field] != frozen.get(field)
                   for field in ("pose_file_sha256", "observed_coordinate_payload_sha256", "full_atom_payload_sha256"))):
            raise ValueError(f"archived list identity mismatch for {key}")
        out[key] = dict(original_ranked_rmsd=original, original_ranked_sha256=baseline["observed_coordinate_payload_sha256"],
                        original_full_atom_sha256=baseline["full_atom_payload_sha256"],
                        original_pose_file_sha256=baseline["pose_file_sha256"],
                        original_dock_receipt_sha256=baseline["dock_receipt_sha256"],
                        input_sha256=baseline["input_sha256"])
    return out


def endpoint(rmsds, rank):
    return min(rmsds[:rank]) <= 2


def rerank_attempt(raw, target, seed, original):
    payload, failure = receipt(raw / "rerank" / target / f"{seed}.json")
    rmsd = original["original_ranked_rmsd"]
    row = dict(target=target, seed=seed, **original, status=failure, reason=None,
               original_hits={str(k): endpoint(rmsd, k) for k in RANKS},
               full_pool_oracle_hit=min(rmsd) <= 2)
    if failure:
        return row
    status = payload.get("status")
    row["status"] = status if status in ("measured", "failure", "timeout") else "invalid_receipt"
    row["reason"] = label(payload.get("reason"))
    row["wall_seconds"] = scalar(payload.get("wall_seconds"))
    row["binary_sha256"] = sha(payload.get("binary_sha256"))
    if (payload.get("target"), payload.get("seed")) != (target, seed):
        row.update(status="invalid_receipt", reason="attempt_key")
        return row
    if row["status"] != "measured":
        return row
    expected = {
        "source_152_sha256": SOURCES["152"][1], "source_153_sha256": SOURCES["153"][1],
        "dock_receipt_sha256": original["original_dock_receipt_sha256"],
        "direct_rmsd_by_rank": rmsd, "observed_coordinate_payload_sha256": original["original_ranked_sha256"],
        "full_atom_payload_sha256": original["original_full_atom_sha256"], "pose_file_sha256": original["original_pose_file_sha256"],
        "input_sha256": original["input_sha256"], "pose_count": len(rmsd), "full_atom_identity_verified": True,
        "profile_id": "ferrum-s0-eff-ff-2.2-v1",
    }
    if any(payload.get(k) != value for k, value in expected.items()) or not row["binary_sha256"]:
        row.update(status="invalid_receipt", reason="frozen_pose_pool_identity")
        return row
    ranks = payload.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != len(rmsd):
        row.update(status="invalid_receipt", reason="rank_coverage")
        return row
    clean = []
    for idx, candidate in enumerate(ranks, 1):
        if (not isinstance(candidate, dict) or candidate.get("rank") != idx
                or candidate.get("direct_rmsd") != rmsd[idx-1]
                or any(scalar(candidate.get(term)) is None for term in TERMS)
                or not sha(candidate.get("full_atom_payload_sha256")) or not sha(candidate.get("heavy_coordinate_sha256"))
                or not math.isclose(sum(candidate[term] for term in TERMS[:-1]), candidate[TERMS[-1]],
                                    abs_tol=4e-12, rel_tol=1e-14)):
            row.update(status="invalid_receipt", reason="rank_geometry_or_scalar_score")
            return row
        clean.append({key: candidate[key] for key in ("rank", "direct_rmsd", "full_atom_payload_sha256",
                                                       "heavy_coordinate_sha256", *TERMS)})
    order = [r["rank"] for r in sorted(clean, key=lambda r: (r["ferrum_physical_score"], r["rank"]))]
    if payload.get("rank_order") != order:
        row.update(status="invalid_receipt", reason="rerank_order")
        return row
    reranked_rmsd = [rmsd[idx-1] for idx in order]
    row.update(ranks=clean, rank_order=order, ranked_rmsd_s0=reranked_rmsd,
               changed_ranks=[rank for rank, old_rank in enumerate(order, 1) if rank != old_rank],
               s0_winner_original_rank=order[0], original_winner_s0_rank=order.index(1)+1,
               reranked_hits={str(k): endpoint(reranked_rmsd, k) for k in RANKS})
    if row["reranked_hits"]["9"] != row["full_pool_oracle_hit"]:
        raise ValueError(f"full retained pool changed for {target}/{seed}")
    return row


def gpu_feasibility(raw, targets):
    rows = []
    for target in targets:
        for seed in SEEDS:
            payload, failure = receipt(raw / target / str(seed) / "receipt.json")
            if failure == "missing":
                continue
            status = payload.get("status")
            if not failure and ((payload.get("schema"), payload.get("target"), payload.get("seed")) != (
                    "fd-ferrum-s0-panel-attempt-v1", target, seed) or status not in ("success", "failure", "timeout")):
                failure = "invalid_receipt"
            row = dict(target=target, seed=seed, status=failure or status, reason=label(payload.get("reason")))
            # Preserve only operational evidence from the budget-limited pilot.
            for field in ("wall_seconds", "timeout_seconds"):
                value = scalar(payload.get(field))
                if value is not None and value >= 0:
                    row[field] = value
            rows.append(row)
    return rows


def tally(values):
    return ", ".join(f"{key} {value}" for key, value in sorted(Counter(values).items())) or "none"


def effects_text(rows, rank, draws):
    data = clustered(rows, rank, draws)
    if data is None:
        return "n/a"
    delta, low, high = data
    return f"{delta:+.2f} [{low:+.2f}, {high:+.2f}]"


def report(rows, targets, gpu, operations):
    rng = random.Random(BOOTSTRAP_SEED)
    draws = [rng.choices(targets, k=len(targets)) for _ in range(DRAWS)]
    valid = [row for row in rows if row["status"] == "measured"]
    total = len(rows)
    oracle = [
        dict(target=row["target"], original_hits=row["original_hits"],
             reranked_hits={"1": row["full_pool_oracle_hit"]})
        for row in rows
    ]
    oracle_delta, oracle_low, oracle_high = clustered(oracle, 1, draws)
    flips = sum(row["s0_winner_original_rank"] != 1 for row in valid)
    any_flips = sum(bool(row["changed_ranks"]) for row in valid)
    statuses = Counter(row["status"] for row in rows)
    reasons = Counter(row.get("reason") or row["status"] for row in rows if row["status"] != "measured")
    lines = [
        "# Fixed-coordinate FerrumScore S0 reranking on development targets", "",
        "The inputs are the exact #153 frozen ranked pose lists from FerrumDock’s internal CUDA Vina-profile"
        " resident-MC 128×30 runs in #152. All 24 development targets and seeds 42–51 were planned."
        " The CPU FP64 direct reranker scores the existing serialized PDBQT coordinates."
        " The pose lists and coordinates stay fixed. Held-out inputs were untouched.", "",
        "The sort key is ascending S0 physical total, with the original rank breaking ties at twelve decimal places."
        " This total combines intermolecular LJ repulsion and attraction, the intermolecular steric barrier,"
        " and variable intraligand LJ repulsion and attraction. It excludes the box penalty."
        " The S0 direct values and gradients are also implemented for a restricted CUDA chemistry subset."
        " The measured effect concerns ranking within FerrumDock’s frozen Vina-profile lists.", "",
        "## Planned denominators and valid-pool contrasts", "",
        f"Exact frozen-coordinate lists verified against #152 and #153: {total}/{total}."
        f" Complete S0 scoring: {len(valid)}/{total}. Unavailable: {total-len(valid)}/{total}.",
        "Scoring receipt statuses: " + tally(row["status"] for row in rows) + ".",
        "Unavailable reasons: " + (", ".join(f"{key} {n}" for key, n in sorted(reasons.items())) or "none") + ".",
        "", "| Endpoint | Original hits / planned | S0 scored hits / planned | S0 unavailable | Original hits in valid pairs | S0 hits in valid pairs | Gains / losses | Paired Δ pp [95% CI] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank in RANKS:
        key = str(rank)
        orig = sum(row["original_hits"][key] for row in rows)
        a, b = (sum(row[field][key] for row in valid) for field in ("original_hits", "reranked_hits"))
        gains = sum(row["reranked_hits"][key] and not row["original_hits"][key] for row in valid)
        losses = sum(row["original_hits"][key] and not row["reranked_hits"][key] for row in valid)
        lines.append(f"| Top-{rank} | {orig}/{total} | {b}/{total} | {total-len(valid)} | {a}/{len(valid)} | {b}/{len(valid)} |"
                     f" {gains} / {losses} | {effects_text(valid, rank, draws)} |")
    lines.extend([
        "", "Hit means direct receptor-frame heavy-atom RMSD ≤ 2 Å. Unscored lists stay in the planned denominator"
        " and cannot contribute S0 hits. They are separate from scored misses."
        f" Paired effects use only the same valid pose lists in both columns, with {DRAWS:,} target-cluster"
        f" bootstrap draws and seed {BOOTSTRAP_SEED}. Each draw resamples the 24 targets and divides the paired"
        " hit difference by its number of scorable keys.",
        "", "## Rank changes and existing-pool bounds", "",
        f"Original rank one changed in {flips}/{len(valid)} valid lists. At least one rank position changed in"
        f" {any_flips}/{len(valid)}. Both original and reranked orders are available in the scalar attempt evidence.",
        f"The original Top-3 oracle found {sum(row['original_hits']['3'] for row in rows)}/{total}, and"
        f" original Top-9 oracle found {sum(row['original_hits']['9'] for row in rows)}/{total} hit lists."
        f" The entire retained-list oracle is {sum(row['full_pool_oracle_hit'] for row in rows)}/{total},"
        f" for a Top-1 headroom of {oracle_delta:+.2f} percentage points"
        f" (95% CI [{oracle_low:+.2f}, {oracle_high:+.2f}])."
        " Lists contain at most nine poses. A rank-only permutation preserves the Top-9 hit status for every"
        " scorable pair and cannot recover a basin absent from the frozen list.",
        "", "| Target | Original Top-1/3/9 | S0 scored Top-1/3/9 | Scored / planned | Winner flips | Any rank flips |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for target in targets:
        attempts = [row for row in rows if row["target"] == target]
        scored = [row for row in attempts if row["status"] == "measured"]
        a = "/".join(str(sum(row["original_hits"][str(k)] for row in attempts)) for k in RANKS)
        b = "/".join(str(sum(row["reranked_hits"][str(k)] for row in scored)) for k in RANKS) if scored else "—"
        lines.append(f"| {target} | {a} | {b} | {len(scored)}/{len(attempts)} | "
                     f"{sum(row['s0_winner_original_rank'] != 1 for row in scored)} | "
                     f"{sum(bool(row['changed_ranks']) for row in scored)} |")
    lines.extend([
        "", "## Original CUDA docking feasibility", "",
        "These receipts record the feasibility limits of the original CUDA S0 host-MC plan.",
        f"Recorded {len(gpu)}/{total} GPU attempt receipts. Statuses: {tally(row['status'] for row in gpu)}."
        f" Unreported planned keys: {total-len(gpu)}.",
        "Observed target and outcome counts: "
        + tally(f"{row['target']} {row['reason'] or row['status']}" for row in gpu) + ".",
    ])
    for stage in operations:
        detail = ", ".join(f"{key} {value}" for key, value in sorted(stage.items())
                           if key not in ("stage", "status", "note"))
        lines.append(f"- {stage['stage']} ({stage['status']})"
                     + (f", {detail}" if detail else "") + (f". {stage['note']}" if stage.get("note") else "."))
    lines.extend([
        "", "## Parameter provenance", "",
        "FerrumScore’s ferrum-s0-eff-ff-2.2-v1 is a fixed-parameter physical profile. The independent"
        " Rust implementation adapts published formulas and constants from Apache-2.0 EFF-Dock revision"
        " bc77b3c126b1d383263bf5e5037ab99e0a3dbf87. The pinned EFF-FF 2.2.0 parameter file is Git blob"
        " bf1de935fc21783d105216441310a0cebf547058. The formulas document UFF and Bondi/Mantina/RDKit radius"
        " provenance. This uses no fitted calibration or learned rescoring. Code licenses and notices do not"
        " establish rights for separate calibration datasets.",
        "[Pinned formulas](../../../docs/ferrumscore-effdock.md#pinned-source) ·"
        " [Third-party notices](../../../THIRD_PARTY_NOTICES) · [Calibration plan](../../../docs/ferrumscore-calibration.md)",
        "", "## Conclusion", "",
        f"1. Fixed-coordinate S0 scoring covered {len(valid)}/{total} planned lists and changed the original winner in {flips}.",
        f"2. The paired Top-1 effect among scorable lists was {effects_text(valid, 1, draws)} percentage points.",
        f"3. The paired Top-3 effect was {effects_text(valid, 3, draws)} percentage points."
        " The full-list Top-9 endpoint is invariant to this reranking.",
        "4. Unscorable lists remain explicit. The separate CUDA feasibility pilot supplies no docking efficacy inference.",
        "5. Any promotion requires a fresh, controlled validation beyond this frozen development-pose pool.",
        "", "## Reproduction", "",
        "[CPU rerank launcher](rerank.sbatch) · [Rerank worker](rerank_worker.py) · [Analyzer](analyze.py) · [Scalar attempts](attempts.jsonl.xz) · [Environment](environment.json) · [Checksums](SHA256SUMS) · [Feasibility receipts](feasibility.json)",
        "", "```sh",
        'SUITE=benchmarks/results/ferrumscore_vs_vina_dev_2026-12-09',
        'sbatch "$SUITE/rerank.sbatch" "$PANEL" "$BINARY" "$RERANK_RAW" "$A_SETTING_ROOT" "$SEAL"',
        'python3 -B "$SUITE/analyze.py" --rerank-private "$RERANK_RAW" --gpu-private "$GPU_RAW" --operational-evidence "$SUITE/feasibility.json" --build-environment "$BUILD_ENV" --out-dir "$OUT"',
        "```", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerank-private", required=True, type=Path)
    parser.add_argument("--gpu-private", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--operational-evidence", type=Path)
    parser.add_argument("--build-environment", type=Path)
    args = parser.parse_args()
    target_path = HERE.parent / "external_comparator_2026-12-08/targets.txt"
    targets = target_path.read_text().split()
    expected = {(target, seed) for target in targets for seed in SEEDS}
    if len(targets) != 24 or len(expected) != 240:
        raise ValueError("unexpected development target roster")
    source = historical(expected)
    rows = [rerank_attempt(args.rerank_private, target, seed, source[target, seed])
            for target in targets for seed in SEEDS]
    gpu = gpu_feasibility(args.gpu_private, targets)
    operations = operational_evidence(args.operational_evidence) if args.operational_evidence else []
    meta = dict(schema="fd-fixed-coordinate-s0-analysis-v1", targets=targets, seeds=list(SEEDS),
                analyzer_sha256=digest(Path(__file__)), target_roster_sha256=digest(target_path),
                archive_sha256={key: record[1] for key, record in SOURCES.items()},
                bootstrap=dict(unit="target", seed=BOOTSTRAP_SEED, draws=DRAWS),
                cpu_reranking=environments(args.rerank_private), gpu_feasibility=environments(args.gpu_private),
                operational_evidence=operations)
    if args.build_environment:
        meta["build"] = metadata(args.build_environment)
        binary = meta["build"].get("ferrumdock_sha256", meta["build"].get("binary_sha256"))
        observed = {row["binary_sha256"] for row in rows if row.get("binary_sha256")}
        if not binary or observed and observed != {binary}:
            raise ValueError("build receipt does not identify CPU reranker")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with lzma.open(args.out_dir / "attempts.jsonl.xz", "wt", encoding="utf-8", newline="\n", preset=6) as stream:
        for kind, records in (("fixed_coordinate_pair", rows), ("cuda_feasibility", gpu)):
            for row in records:
                stream.write(json.dumps(dict(type=kind, **row), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    (args.out_dir / "environment.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "RESULTS.md").write_text(report(rows, targets, gpu, operations), encoding="utf-8")
    names = ("RESULTS.md", "attempts.jsonl.xz", "environment.json")
    (args.out_dir / "SHA256SUMS").write_text("".join(f"{digest(args.out_dir / name)}  {name}\n" for name in names),
                                           encoding="ascii")


if __name__ == "__main__":
    main()
