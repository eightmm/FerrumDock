#!/usr/bin/env python3
"""Deterministic run-matrix generator for FerrumDock CPU benchmark panel v1.

Reads benchmarks/panel_v1/manifest.json and emits an execution matrix across
selected splits, arms, seeds, and both equal-evaluation and equal-wall-time
budgets without invoking docking. Uses Python stdlib only.

Example:
    python3 benchmarks/panel_v1/run_matrix.py \
        --manifest benchmarks/panel_v1/manifest.json \
        --data-dir data/local/panel_v1 \
        --split dev \
        --arms mc,lga,csa \
        --seeds 42,43,44,45,46 \
        --cpu-threads 8 \
        --out /tmp/panel_v1_dev_matrix.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_ARMS = ("mc", "lga", "csa")
IMPLEMENTED_ARMS = frozenset(DEFAULT_ARMS)
PROPOSED_ARMS = frozenset({"rebh_swap", "rebh_noswap"})
ALLOWED_ARMS = IMPLEMENTED_ARMS
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_EVAL_CAPS = (8192, 32768)
DEFAULT_TIME_CAPS_MS = (500, 2000)
MAX_CPU_THREADS = 12
MIN_SEEDS = 5
MATRIX_SCHEMA = "fd-benchmark-panel-v1-matrix-1"
PILOT_FROZEN_SETTINGS = {
    "scoring": "cpu_fp64_vina_grid",
    "grid_spacing_angstrom": 0.375,
    "grid_threads": 1,
    "local_optimizer": "opt00_bfgs_armijo",
    "local_max_evaluations": 128,
    "local_max_iterations": 128,
    "initial_starts": 16,
    "max_init_retries": 0,
    "time_mode_safety_cap_evaluations": 4194304,
    "output_top_k": 9,
    "output_cluster_rmsd_angstrom": 2.0,
    "output_energy_window": None,
    "rmsd_metrics": ["retained_graph", "direct"],
    "pilot_cpu_affinity": "single_logical_cpu_for_timing_comparisons",
}


def parse_int_list(raw: str, label: str, minimum: int = 1) -> list[int]:
    values = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        try:
            val = int(item)
        except ValueError as exc:
            raise ValueError(f"{label}: invalid integer '{item}'") from exc
        if val < minimum:
            raise ValueError(f"{label}: {val} < {minimum}")
        values.append(val)
    if not values:
        raise ValueError(f"{label}: empty list")
    if len(set(values)) != len(values):
        raise ValueError(f"{label}: duplicate values are not allowed")
    return values


def parse_arms(raw: str, allow_custom: bool = False) -> list[str]:
    arms = [part.strip() for part in raw.split(",") if part.strip()]
    if not arms:
        raise ValueError("arms: empty list")
    if len(set(arms)) != len(arms):
        raise ValueError("arms: duplicate arm names are not allowed")
    if not allow_custom:
        proposed = [arm for arm in arms if arm in PROPOSED_ARMS]
        if proposed:
            raise ValueError(
                f"arms: proposed/unimplemented arm(s) {proposed} are not implemented in feat/benchmark-panel-v1; "
                f"default implemented arms are {list(DEFAULT_ARMS)} (pass --allow-custom-arms to emit proposed slots)"
            )
        unknown = [arm for arm in arms if arm not in ALLOWED_ARMS]
        if unknown:
            raise ValueError(
                f"arms: unsupported arm(s) {unknown}; expected subset of {list(DEFAULT_ARMS)} "
                "(pass --allow-custom-arms to override)"
            )
    return arms


def build_matrix(
    manifest: dict,
    data_dir: Path,
    split: str,
    arms: list[str],
    seeds: list[int],
    eval_caps: list[int],
    time_caps_ms: list[int],
    cpu_threads: int,
    repeats: int = 1,
    confirm_held_out: bool = False,
) -> dict:
    if manifest.get("schema") != "fd-benchmark-panel-v1":
        raise ValueError(f"unexpected panel manifest schema: {manifest.get('schema')}")
    if len(seeds) < MIN_SEEDS:
        raise ValueError(f"seeds: require at least {MIN_SEEDS} seeds, got {len(seeds)}")
    if not (1 <= cpu_threads <= MAX_CPU_THREADS):
        raise ValueError(f"cpu_threads: {cpu_threads} must be in 1..{MAX_CPU_THREADS}")
    if repeats < 1:
        raise ValueError(f"repeats: {repeats} must be >= 1")
    if split not in ("dev", "held_out", "all"):
        raise ValueError(f"split: invalid '{split}'")
    if split in ("held_out", "all") and not confirm_held_out:
        raise ValueError(
            f"split='{split}' includes confirmatory held_out targets; pass --confirm-held-out (confirm_held_out=True) explicitly"
        )

    targets = manifest["targets"]
    selected_ids = sorted(
        tid for tid, rec in targets.items() if split == "all" or rec.get("split") == split
    )
    if not selected_ids:
        raise ValueError(f"no targets matched split='{split}'")

    budgets = [("equal_evals", cap) for cap in eval_caps] + [
        ("equal_wall_ms", cap) for cap in time_caps_ms
    ]
    if not budgets:
        raise ValueError("must supply at least one eval_cap or time_cap_ms")

    runs = []
    run_idx = 0
    for t_idx, tid in enumerate(selected_ids):
        rec = targets[tid]
        tdir = data_dir / "targets" / tid
        inputs = {
            fname: {
                "path": str(tdir / fname),
                "sha256": meta["sha256"],
            }
            for fname, meta in sorted(rec["files"].items())
        }
        for s_idx, seed in enumerate(seeds):
            for b_idx, (budget_kind, budget_value) in enumerate(budgets):
                for rep in range(repeats):
                    shift = (t_idx + s_idx + b_idx + rep) % len(arms)
                    rotated_arms = arms[shift:] + arms[:shift]
                    for arm in rotated_arms:
                        run_idx += 1
                        runs.append({
                            "run_id": f"r{run_idx:06d}_{tid}_s{seed}_{budget_kind}_{budget_value}_{arm}_rep{rep + 1}",
                            "target_id": tid,
                            "pdb_id": rec["pdb_id"],
                            "split": rec["split"],
                            "torsion_stratum": rec["ligand"]["torsion_stratum"],
                            "active_torsions": rec["ligand"]["active_torsions"],
                            "pocket_type": rec["pocket"]["pocket_type"],
                            "formal_charge": rec["ligand"]["formal_charge"],
                            "chain_count": rec["receptor"]["chain_count"],
                            "metal_adjacent": rec["receptor"]["metal_adjacent"],
                            "seed": seed,
                            "budget_kind": budget_kind,
                            "budget_value": budget_value,
                            "repeat_index": rep + 1,
                            "arm": arm,
                            "cpu_threads_cap": cpu_threads,
                            "inputs": inputs,
                        })

    includes_held_out = split in ("held_out", "all")
    return {
        "schema": MATRIX_SCHEMA,
        "panel_schema": manifest["schema"],
        "split": split,
        "includes_held_out": includes_held_out,
        "held_out_confirmation": "CONFIRMATORY_HELD_OUT_ACKNOWLEDGED" if includes_held_out else "DEV_ONLY",
        "target_count": len(selected_ids),
        "arms": arms,
        "implemented_arms": [arm for arm in arms if arm in IMPLEMENTED_ARMS],
        "proposed_or_custom_arms": [arm for arm in arms if arm not in IMPLEMENTED_ARMS],
        "seeds": seeds,
        "eval_caps": eval_caps,
        "time_caps_ms": time_caps_ms,
        "repeats": repeats,
        "cpu_threads_cap": cpu_threads,
        "pilot_frozen_settings": dict(PILOT_FROZEN_SETTINGS),
        "total_runs": len(runs),
        "runs": runs,
    }


def write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="Path to benchmarks/panel_v1/manifest.json")
    parser.add_argument("--data-dir", type=Path, default=Path("data/local/panel_v1"), help="Path to prepared panel directory")
    parser.add_argument("--split", default="dev", choices=("dev", "held_out", "all"), help="Panel split (default: dev)")
    parser.add_argument("--confirm-held-out", action="store_true", help="Required explicit acknowledgement when --split is held_out or all")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS), help="Comma-separated arms list (default implemented: mc,lga,csa)")
    parser.add_argument("--allow-custom-arms", action="store_true", help="Allow proposed (rebh_swap, rebh_noswap) or custom arms")
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)), help="Comma-separated seeds (>=5 required)")
    parser.add_argument("--eval-caps", default=",".join(map(str, DEFAULT_EVAL_CAPS)), help="Equal-evaluation caps")
    parser.add_argument("--time-caps-ms", default=",".join(map(str, DEFAULT_TIME_CAPS_MS)), help="Equal-wall-time caps in ms")
    parser.add_argument("--repeats", type=int, default=1, help="Timing repeats per unit (default: 1)")
    parser.add_argument("--cpu-threads", type=int, default=8, help="CPU thread cap per run (1..12)")
    parser.add_argument("--out", required=True, type=Path, help="Exclusive output JSON path")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    arms = parse_arms(args.arms, allow_custom=args.allow_custom_arms)
    seeds = parse_int_list(args.seeds, "seeds", minimum=0)
    eval_caps = parse_int_list(args.eval_caps, "eval-caps", minimum=1) if args.eval_caps.strip() else []
    time_caps_ms = parse_int_list(args.time_caps_ms, "time-caps-ms", minimum=1) if args.time_caps_ms.strip() else []
    matrix = build_matrix(
        manifest=manifest,
        data_dir=args.data_dir,
        split=args.split,
        arms=arms,
        seeds=seeds,
        eval_caps=eval_caps,
        time_caps_ms=time_caps_ms,
        cpu_threads=args.cpu_threads,
        repeats=args.repeats,
        confirm_held_out=args.confirm_held_out,
    )
    write_exclusive(args.out, json.dumps(matrix, indent=2) + "\n")
    print(f"Wrote {matrix['total_runs']} runs across {matrix['target_count']} targets to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
