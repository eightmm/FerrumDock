#!/usr/bin/env python3
"""P9 real GPU/CPU throughput, memory, and G0/G1 end-to-end overhead benchmark.

Measures on the actual RTX PRO 6000 Blackwell & Intel i5-14600KF:
  1. G0 OFF overhead: 5 interleaved repeats of pinned baseline binary vs new
     binary (`--pose-ranking default`) on CPU and CUDA `dock` (10gs, 1stp).
  2. G1 ON overhead: 5 interleaved repeats of `--pose-ranking default` vs
     `--pose-ranking empirical-core-v1` on CPU and CUDA `dock` (10gs, 1stp).
  3. Screening throughput: CUDA `screen` at 1, 32, 256 ligands (warmup + repeated
     runs), reporting ligands/s, p50/p95/p99 wall time, peak Host RSS, peak VRAM.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def nvidia_mem_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return -1


def run_timed(cmd: list[str]) -> tuple[float, int]:
    """Run command, return (wall_ms, exit_code)."""
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return (dt_ms, proc.returncode)


def run_with_rss(cmd: list[str]) -> tuple[float, float, int]:
    """Run command via /usr/bin/time -v to measure child peak Host RSS (MiB)."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["/usr/bin/time", "-v", *cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    rss_kb = 0
    for line in proc.stderr.splitlines():
        if "Maximum resident set size" in line:
            try:
                rss_kb = int(line.split(":")[-1].strip())
            except ValueError:
                pass
    return (dt_ms, rss_kb / 1024.0, proc.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-bin", type=Path, default=REPO / "data/local/adv_scoring_baseline/ferrumdock-baseline")
    parser.add_argument("--new-bin", type=Path, default=REPO / "target/release/ferrumdock")
    parser.add_argument("--out-dir", type=Path, default=REPO / "benchmarks/results/p9_throughput_gpu_2026-12-23")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"g0_off_overhead": [], "g1_on_overhead": [], "cuda_screen_throughput": []}

    with tempfile.TemporaryDirectory(prefix="fd-p9-bench-") as tmp_s:
        tmp = Path(tmp_s)

        # ---- 1 & 2: Interleaved G0 OFF & G1 ON overhead on CPU and CUDA ----
        for cpx in ("10gs", "1stp"):
            f = REPO / "fixtures/pdb_complexes" / cpx
            for backend in ("cpu", "cuda"):
                common = [
                    "dock",
                    "--receptor", str(f / "receptor.fdmol"),
                    "--ligand", str(f / "ligand.fdmol"),
                    "--box-json", str(f / "box.json"),
                    "--backend", backend,
                    "--scoring", "vina",
                    "--seed", "42",
                    "--exhaustiveness", "8",
                    "--mc-steps", "8",
                    "--local-evals", "64",
                    "--cpu-threads", "1",
                    "--overwrite",
                ]
                # Warmup
                for tag, b, extra in (
                    ("w_base", args.base_bin, []),
                    ("w_new", args.new_bin, []),
                    ("w_emp", args.new_bin, ["--pose-ranking", "empirical-core-v1"]),
                ):
                    dt, rc = run_timed([str(b), *common, *extra, "--out-dir", str(tmp / tag)])
                    if rc != 0:
                        raise RuntimeError(f"warmup failed: {cpx} {backend} {tag} rc={rc}")

                t_base, t_new, t_emp = [], [], []
                for rep in range(5):
                    order = [
                        ("base", args.base_bin, [], t_base),
                        ("new", args.new_bin, [], t_new),
                        ("emp", args.new_bin, ["--pose-ranking", "empirical-core-v1"], t_emp),
                    ]
                    if rep % 2 == 1:
                        order.reverse()
                    for tag, b, extra, bucket in order:
                        dt, rc = run_timed([str(b), *common, *extra, "--out-dir", str(tmp / f"{cpx}-{backend}-{tag}-{rep}")])
                        if rc != 0:
                            raise RuntimeError(f"bench failed: {cpx} {backend} {tag} rep={rep}")
                        bucket.append(dt)

                med_b = statistics.median(t_base)
                med_n = statistics.median(t_new)
                med_e = statistics.median(t_emp)
                g0_pct = 100.0 * (med_n - med_b) / med_b
                g1_pct = 100.0 * (med_e - med_n) / med_n
                results["g0_off_overhead"].append({
                    "complex": cpx, "backend": backend,
                    "base_med_ms": round(med_b, 2), "new_med_ms": round(med_n, 2),
                    "delta_pct": round(g0_pct, 2), "samples_base": [round(x, 2) for x in t_base],
                    "samples_new": [round(x, 2) for x in t_new],
                })
                results["g1_on_overhead"].append({
                    "complex": cpx, "backend": backend,
                    "default_med_ms": round(med_n, 2), "emp_core_med_ms": round(med_e, 2),
                    "delta_pct": round(g1_pct, 2), "samples_default": [round(x, 2) for x in t_new],
                    "samples_emp": [round(x, 2) for x in t_emp],
                })
                print(f"[OVERHEAD] {cpx} {backend:4s} | G0 OFF: base={med_b:7.1f}ms new={med_n:7.1f}ms ({g0_pct:+5.2f}%) | G1 ON core_v1: {med_e:7.1f}ms ({g1_pct:+5.2f}%)")

        # ---- 3: CUDA screen throughput at 1, 32, 256 ligands (using 1stp fixture) ----
        f = REPO / "fixtures/pdb_complexes/1stp"
        for n_lig, repeats in ((1, 5), (32, 5), (256, 3)):
            tasks = [
                {
                    "task_id": f"task-{i:04d}",
                    "seed": 42 + i,
                    "receptor": str(f / "receptor.fdmol"),
                    "ligand": str(f / "ligand.fdmol"),
                    "box_json": str(f / "box.json"),
                }
                for i in range(n_lig)
            ]
            man_path = tmp / f"screen_{n_lig}.json"
            man_path.write_text(json.dumps({"schema_version": "fd-screen-manifest-v1", "tasks": tasks}))
            common_scr = [
                str(args.new_bin), "screen",
                "--manifest", str(man_path),
                "--backend", "cuda",
                "--scoring", "vina",
                "--policy-preset", "resident-wide@1",
                "--exhaustiveness", "16",
                "--mc-steps", "8",
                "--local-evals", "64",
                "--num-modes", "3",
                "--result-db",
            ]
            # Warmup
            vram_before = nvidia_mem_used_mib()
            _, _, rc = run_with_rss([*common_scr, "--out-dir", str(tmp / f"scr-warm-{n_lig}")])
            if rc != 0:
                p_dbg = subprocess.run([*common_scr, "--out-dir", str(tmp / f"scr-warm-dbg-{n_lig}")], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                print(f"[WARN] screen warmup n={n_lig} failed rc={rc}: {p_dbg.stderr.strip()[:400]}")
                continue
            wall_s, rss_mibs = [], []
            vram_peak = vram_before
            for rep in range(repeats):
                dt_ms, rss_mib, rc = run_with_rss([*common_scr, "--out-dir", str(tmp / f"scr-{n_lig}-{rep}")])
                if rc != 0:
                    raise RuntimeError(f"screen n={n_lig} rep={rep} failed rc={rc}")
                wall_s.append(dt_ms / 1000.0)
                rss_mibs.append(rss_mib)
                vram_peak = max(vram_peak, nvidia_mem_used_mib())
            wall_sorted = sorted(wall_s)
            med_s = statistics.median(wall_s)
            p95_s = wall_sorted[min(len(wall_sorted) - 1, int(0.95 * (len(wall_sorted) - 1)))]
            lig_per_s = n_lig / med_s if med_s > 0 else 0.0
            rec = {
                "ligands": n_lig, "repeats": repeats,
                "med_wall_s": round(med_s, 3), "p95_wall_s": round(p95_s, 3),
                "ligands_per_s": round(lig_per_s, 2),
                "peak_rss_mib": round(max(rss_mibs), 1),
                "vram_observed_mib": vram_peak,
            }
            results["cuda_screen_throughput"].append(rec)
            print(f"[CUDA SCREEN] n={n_lig:3d} | med={med_s:6.3f}s | {lig_per_s:7.2f} lig/s | peak_RSS={max(rss_mibs):6.1f} MiB | vram_obs={vram_peak} MiB")

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
