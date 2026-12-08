# Candidate diversity at fixed resident-MC search work

The cohort has 240 planned attempts on 24 frozen development targets and seeds 42–51, with 128 resident CUDA MC chains, 30 proposals per chain and an opt00 cap of 128 local evaluations per minimization. One RTX 5070 Ti run per key recorded the native candidate stream. Offline comparisons reuse that stream and perform selection only. The archived result and the new audit keep their own denominators. [CUDA sweep](../cuda_budget_sweep_2026-12-09/RESULTS.md) · [Frozen reranking](../frozen_candidate_rerank_2026-12-09/RESULTS.md)

The archive shows 120/240 top-1, 132/240 oracle top-3 and 147/240 oracle top-9. Each of the 93 attempts without a returned near-native filled nine slots. The original files identify returned geometry and aggregate work. Their rank and effort receipts leave preselection candidate identities and causes of loss unobserved.

The audit replayed 240/240 attempts with the new hidden, unsupported `--audit-resident-mc-candidates` diagnostic, which wrote a private stderr trace. Ranked heavy-coordinate identity agreed with #152 for 240/240, direct RMSDs for 240/240, and the full effort ledger for 240/240. Ingress and final trace serialization and stderr I/O are inside the reported `resident_candidate_time` span when stage profiling is enabled. Trace serialization and I/O also add command wall time. Command and stage timing parity were outside the comparison. Default rolling and final IDs were independently replayed and checked against every usable native trace. The final-only comparison uses one identical preselection bank. Other variants consume the same recorded ingress and effort while allowing their rolling banks to differ.

## Policy in the pinned CUDA resident-MC path

The device keeps per-chain best and current states. With nine requested modes and 128 chains, the host uses two one-proposal snapshots and a 28-proposal suffix. It extracts changed chain bests and the eligible current pose during a one-step acceptance. The host filters decoded candidates by finite coordinates and energy and the combined device and host box-feasibility checks. This is a feasibility-filtered host archive fed by device snapshots. Intermediate poses in the long suffix can escape observation.
[Snapshot schedule](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/dock.rs#L338-L390) · [Ingress and archive](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/dock.rs#L8373-L8534)

The CLI sets the rolling cap to the larger of 64 and the requested modes, a 2 Å direct RMSD cutoff and energy_window=None. These are command settings. SearchConfig has a separate library default energy window of 3 kcal/mol. The host compacts when the pool exceeds the cap, then selects at most nine output modes with the same cutoff. Ordering is ascending search objective with chain, proposal and candidate ID as the tie key. Greedy selection skips candidates strictly within the cutoff of a kept pose and stops once the cap is filled. [CLI settings](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/cpu_runtime.rs#L70-L89) · [Objective and tie key](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-optim/src/mc_search.rs#L769-L782) · [Greedy selector](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-optim/src/rmsd.rs#L1666-L1730) · [Final selection](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/dock.rs#L5824-L5833)

## Paired final selection

Oracle top-3 and top-9 use the best receptor-frame direct heavy-atom RMSD among up to the first three and nine ranked poses. Every hit uses RMSD ≤2 Å at PDBQT precision. The dedup comparator uses full trace precision. Failed or incomplete audited attempts contribute zero hits to every live policy. Confidence intervals resample the 24 targets with their ten seeds in 10,000 deterministic draws, seed 20261209. Deltas subtract the paired default count within every draw.

| Setting | Top-1 [95% CI, %] | Oracle top-3 [95% CI, %] | Oracle top-9 [95% CI, %] |
| --- | ---: | ---: | ---: |
| Archived | 120/240 (50.0%) [31.7, 68.8] | 132/240 (55.0%) [36.7, 72.9] | 147/240 (61.2%) [43.8, 78.3] |
| Default 2 Å, cap 64 | 120/240 (50.0%) [31.7, 68.8] | 132/240 (55.0%) [36.7, 72.9] | 147/240 (61.2%) [43.8, 78.3] |
| Final-only 1 Å | 120/240 (50.0%) [31.7, 68.8] | 132/240 (55.0%) [36.7, 72.9] | 147/240 (61.2%) [43.8, 78.3] |
| Rolling and final 1 Å | 120/240 (50.0%) [31.7, 68.8] | 130/240 (54.2%) [35.8, 72.1] | 148/240 (61.7%) [44.2, 78.3] |
| Rolling cap 128 | 120/240 (50.0%) [31.7, 68.8] | 132/240 (55.0%) [36.7, 72.9] | 147/240 (61.2%) [43.8, 78.3] |

| Replay variant | Top-1 paired delta, hits / pp [95% CI] | Top-3 paired delta | Top-9 paired delta | Top-9 gains / losses |
| --- | ---: | ---: | ---: | ---: |
| Final-only 1 Å | +0 / +0.0 [+0.0, +0.0] | +0 / +0.0 [+0.0, +0.0] | +0 / +0.0 [+0.0, +0.0] | 0 / 0 |
| Rolling and final 1 Å | +0 / +0.0 [+0.0, +0.0] | -2 / -0.8 [-2.1, +0.0] | +1 / +0.4 [-0.8, +1.7] | 3 / 2 |
| Rolling cap 128 | +0 / +0.0 [+0.0, +0.0] | +0 / +0.0 [+0.0, +0.0] | +0 / +0.0 [+0.0, +0.0] | 0 / 0 |

Changing the final cutoff on a fixed bank keeps the lowest-objective first pose. Observed first-pose identity changes were Final-only 1 Å 0, Rolling and final 1 Å 0, Rolling cap 128 0.

## Where observable near-native candidates leave the archive

Attempt categories are mutually exclusive. Returned hits are assigned first. For remaining attempts, the earliest observable boundary is absent exposed ingress, then absence from the rolling final bank. Rolling loss is split into merge, cap, or a mixture of those decisions across near-native candidate IDs. If the bank still contains a near-native, replaying final 2 Å selection through the whole bank separates final merging from presence beyond rank nine. An unavailable trace keeps its own category.

| Earliest observable boundary | Attempts |
| --- | ---: |
| Near-native returned | 147 |
| Absent from exposed feasible ingress | 73 |
| Rolling merge only | 5 |
| Rolling cap only | 0 |
| Both rolling decisions | 0 |
| Final merge in depth replay | 0 |
| Final rank beyond nine | 15 |
| Unavailable trace | 0 |

The occurrence ledger counts candidate IDs, including repeated observations of similar geometry. Its entries retain the first recorded departure of each near-native ID. A cap decision stops the native scan and leaves the later candidate's merge outcome unmeasured at that boundary. The attempt-level depth replay tests that distinction at final selection.

| Near-native ingress ID fate | IDs |
| --- | ---: |
| rolling_merge | 4693 |
| rolling_cap | 2 |
| final_merge | 0 |
| final_cap | 21 |
| retained | 160 |

At the original final 2 Å cutoff, the same-bank depth diagnostic found 15 additional near-natives beyond rank nine. The frozen first-hit rank counts were 1→120, 2→5, 3→7, 4→4, 5→6, 6→5, and 93 had none.

### Oracle at deeper output on the default bank

| Output depth | Near-native available [95% CI, %] | Added hits vs nine | Paired delta, pp [95% CI] |
| --- | ---: | ---: | ---: |
| 9 | 147/240 (61.2%) [43.8, 78.3] | +0 | +0.0 [+0.0, +0.0] |
| 16 | 157/240 (65.4%) [49.2, 80.8] | +10 | +4.2 [+0.0, +10.8] |
| 22 | 162/240 (67.5%) [51.2, 82.9] | +15 | +6.2 [+0.4, +15.4] |
| 32 | 162/240 (67.5%) [51.2, 82.9] | +15 | +6.2 [+0.4, +15.4] |
| All selected | 162/240 (67.5%) [51.2, 82.9] | +15 | +6.2 [+0.4, +15.4] |

Depth 22 was the smallest common depth that recovered all 15 additional near-natives in the observed banks. At 128 chains and 30 proposals per chain, the existing opt-in --num-modes setting can expose these alternatives. Positive depths through 64 keep the rolling capacity at 64 and the snapshot schedule at [1, 1, 28]. The depth replay supports testing a deeper downstream pool at this setting while retaining the default output and the top-nine comparison. These counts use the RMSD oracle at the stated depth. [Archive sizing](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/cpu_runtime.rs#L70-L89) · [Snapshot sizing](https://github.com/eightmm/FerrumDock/blob/e1854f4/crates/fd-cli/src/dock.rs#L348-L390)

Prioritize a fixed-work comparison of trajectory snapshot coverage or candidate generation. Final selection can act only on the observed bank. The absence of a near-native among exposed feasible candidates leaves its presence between snapshots unresolved.

## Reproduction and evidence

The opt-in build (3304) supplied audit array 3306. Run the candidate trace with the verified frozen development panel and collect its private terminal receipts. The flag is diagnostic-only and may be removed without notice. Its CLI guard pins single-seed CUDA resident MC with direct RMSD, Vina opt00, random starts, no direct refinement, no preconditioning or restraints, and device diversity disabled. It requires 128 chains, 30 proposals per chain, a cap of 128 local evaluations per minimization and nine modes. The archived baseline and live scalar artifacts carry the source and trace digests, selector outcomes and near-native lineage. [CLI audit entry](../../../docs/cli-and-artifacts.md#private-resident-mc-audit) · [Build](build.sbatch) · [Audit](audit.sbatch) · [Measurement worker](measure.py) · [Archived scalars](archived_attempts.jsonl.xz) · [Live scalars](live_attempts.jsonl.xz) · [Environment](environment.json) · [Checksums](SHA256SUMS)

~~~sh
DIAG=benchmarks/results/candidate_diversity_audit_2026-12-09
OUT=$(mktemp -d target/candidate-diversity-audit/analysis.XXXXXX)
PYTHONDONTWRITEBYTECODE=1 python3 "$DIAG/analyze.py" --private "$PRIVATE" --panel-root "$PANEL" --out-dir "$OUT"
~~~

- #152 attempt archive SHA-256 03871e9f70085e5ee874344a1b5ab1387434b21aabce415b1151bfd063ac3208.
- #153 attempt archive SHA-256 23c8ea67c764a9d8e48322158528e356843ed818d0b4df1a63f8b7f01bd4ff60.
