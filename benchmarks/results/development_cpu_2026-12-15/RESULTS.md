# CPU development statistics, 2026-12-15

This is the D03 CPU development result for the native `opt00` search on the 24 panel_v1 development targets. It records one complete run on Linux x86_64 with each process confined to one CPU core. The scoring profile is `vina`, which the harness fixes. It makes no speed claim and no generality claim.

## Metric

A pose is a hit when its direct receptor-frame heavy atom RMSD to the crystal ligand is at most 2 angstrom. Direct means the atoms are compared by serial number with no symmetry remapping and no superposition. The receptor frame is fixed.

Top-K is the fraction of attempts where any of the first K output poses is a hit. Each attempt writes 9 poses in output order. Recall beyond rank 9 was not measured.

## Completion

| Item | Value |
| --- | --- |
| Targets | 24 development targets |
| Seeds | 42 to 51 (10 per target) |
| Attempts complete | 240 of 240 |
| Output poses per attempt | 9 |
| Timeouts | 0 |

## Direct hit counts

| Rank | Hits of 240 | Rate | 95% target-cluster interval |
| --- | --- | --- | --- |
| Top-1 | 128 | 53.33% | 35.00 to 71.25% |
| Top-3 | 138 | 57.50% | 39.58 to 74.58% |
| Top-9 | 158 | 65.83% | 48.33 to 81.67% |

Hits are nested within an attempt, so the deeper ranks give paired gains over the same 240 attempts. Top-3 adds 10 hits over Top-1. Top-9 adds 20 hits over Top-3 and 30 hits over Top-1. The gains come from a few targets. Top-1 to Top-3 gains are on 10gs, 1hpx, 1hsg, 1if7, 1ppc and 1v0p. Top-3 to Top-9 gains are on 10gs, 1etr, 1hpx, 1if7, 1tlp and 1v0p. No interval was computed for the gains.

The intervals are percentile intervals from a target-cluster bootstrap. Each draw resamples the 24 targets with replacement and keeps all 10 seeds of each drawn target. The procedure is `bootstrap_target_cluster_ci` in `benchmarks/run_external_panel.py` with 10000 draws and seed 20261209. That seed is passed explicitly and is not the function default. The intervals were recomputed from `by_target.tsv` with that function and match the values above.

Per-target counts are in `by_target.tsv`. Nine targets have 10 of 10 direct hits at Top-1 and six targets (1elb, 1epr, 1h1p, 1h1q, 1k1i and 4er1) have no direct hit at any rank. The tracked table is the only per-target evidence in this directory.

## Secondary label graph counts

The label graph counts use the minimum RMSD over graph symmetry permutations of the prepared ligand. They are 130, 141 and 162 of 240 for Top-1, Top-3 and Top-9. The harness reads the effective `ligand.fdmol` of each target to enumerate the permutations. All 240 `graph_enumeration_complete` values are true and `graph_permutations` ranges from 1 to 384. The label graph counts are a diagnostic only. They include no stereo validation. They differ from the direct counts only on 10gs, 1if7 and 4er1. The direct counts are the headline metric.

## Pose and time statistics

| Statistic | Value |
| --- | --- |
| Median direct RMSD of the first pose | 1.911513 angstrom |
| Median best direct RMSD over 9 poses | 1.402835 angstrom |
| Median process wall time | 5.980590 s |
| Median search time | 5166.86 ms |
| Nearest-rank p95 process wall time | 17.651186 s |

Each median is taken over the 240 attempts and averages the central pair of values.

## Search effort and local solves

| Item | Value |
| --- | --- |
| Evaluations | 99,924,738 |
| Chains | 30,720 |
| Proposals | 921,600 |
| Local solves | 952,322 |
| Local solves converged | 15 |
| Local solves truncated | 952,145 |
| Local solves failed | 162 (across 61 jobs) |

Evaluations and local solves are the sums of `total_evaluations` and `total_local_solves` over the 240 dock manifests. `chains_completed` equals `chains_requested` and `mc_proposals_completed` equals `mc_proposals_requested`. The converged count is the total minus the truncated and failed counts, which is how `dock` computes `converged_local_solves`.

This result does not explain why solves were truncated or failed.

## Checks

All 2160 internal geometry checks passed (9 for each of the 240 attempts). They are internal consistency checks and are not external validity evidence. The 144 prepared input digests recorded in the run report (6 files for each of the 24 targets) match the panel_v1 manifest. The ligand and receptor `.fdmol` digests in all 240 dock manifests match the same entries. The 720 artifacts were checked separately. Each attempt contributed `poses.pdbqt`, `poses.sdf` and `scores.tsv`.

## Not measured

This result has no held-out comparison and no GPU comparison. It has no recall beyond rank 9. The timing figures come from one repeat per seed and support no speed claim. The 24 development targets support no claim about other targets.

## Reproduction

The run used the release executable (`ferrumdock`, from the `fd-cli` package) built from clean #307 revision `8e0152b5b1af85350e6cef8972fed9b7040d2bb7`. The tracked harness and panel manifest are unchanged between that revision and `d67312a`. The executable SHA-256 is `314815a739348a9e3c937079cc77b022d5627605a58e0c48bd6fbc899e8d47e9`. The platform was Linux x86_64 with Rust 1.100.1 and LLVM 23.1.5. The process was confined to one CPU core with an operating system affinity setting.

`benchmarks/compare_engines.py` reads inputs from the hard-coded `fixtures/pdb_complexes` directory. For this run, a read-only overlay in an isolated checkout supplied the panel_v1 copies of all 24 target directories at that path, including 10gs, 1hsg, 1stp and 3ptb. The tracked source was not altered. The tracked `ligand.fdmol` and `receptor.fdmol` of those four targets (eight files) differ in SHA-256 from the panel_v1 versions, and `dock` reads the `.fdmol` files. To reproduce the run, use the panel_v1 copies for all 24 targets and do not leave those tracked `.fdmol` files in the effective view. Check all six files of each target against the digests under `targets.<id>.files` in `benchmarks/panel_v1/manifest.json`, which has SHA-256 `1f40f4a923a8418e9337ab2abbcdd90924e592ce460b5fe0b0564187b2777c88`. The target set equals the `target` values in `benchmarks/results/snapshot_coverage_fixed_time_2026-12-09/environment.json`. The `fixed_deadline.panel_manifest_sha256` value in that file identifies the frozen panel_v2 manifest of that experiment. It identifies neither the panel_v1 manifest nor the currently tracked `benchmarks/panel_v2/manifest.json`.

All settings are explicit because the script defaults differ.

```sh
python3 benchmarks/compare_engines.py \
  --ferrumdock "$FD_CLI" \
  --out "$OUT" \
  --fd-backend cpu \
  --optimizers opt00 \
  --fd-chains 128 \
  --fd-steps 30 \
  --fd-local-evals 128 \
  --modes 9 \
  --repeats 1 \
  --timeout 150 \
  --seeds 42 43 44 45 46 47 48 49 50 51 \
  --cases 10gs 1az8 1c83 1c86 1elb 1epr 1etr 1h1p 1h1q 1hpx 1hsg 1if7 \
          1jla 1k1i 1ppc 1stp 1t5z 1tlp 1v0p 1x7j 1xow 2p16 3ptb 4er1
```

Run the command under a single-core CPU affinity. `$FD_CLI` is the executable above and `$OUT` is a new empty directory.

The run statistics come from two private sources that are not checked in.

- `$OUT/report.json` has SHA-256 `638634f944626510dff3faff87de6830b2403a89840c7bde1887dc4c37e4f6d5`. Its run records supply the direct and label graph counts, the RMSD medians, the process wall times and the rows of `by_target.tsv`.
- The 240 `$OUT/<case>-<seed>-0-fd-opt00/dock/manifest.json` files supply the search effort and local solve counts, the search time (`timing_ms.search_ms`) and the internal geometry checks.

The digest above covers only `report.json` and identifies the report of the original run. The report records paths and timings that vary between runs. The digest does not seal the dock manifests or the 720 artifacts.
