# Resident CUDA FerrumScore S0 development panel

Frozen #152 development boxes and inputs, 24 target blocks and seeds 42–51. Resident CUDA S0
used 128 chains × 30 steps, a 128-joint-evaluation local cap plus separate replay accounting,
up to nine poses, and one pinned host CPU and one assigned RTX 5070 Ti per target shard.
Success is direct receptor-frame heavy-atom RMSD ≤2 Å. Held-out inputs were untouched.

Terminal outcome counts: failure 30, success 210.
Terminal non-success reasons: unsupported_prepared_element_or_metal 30.
Terminal non-successes by target: 1IF7 10, 1TLP 10, 3PTB 10.

## Archived Vina-profile comparison

All 240 planned attempts per arm are included. Terminal chemistry failures and timeouts
contribute zero hits. The paired 95% CIs resample all 24 target blocks with all of their
ten seeds using 10,000 draws and seed 20261209. Vina profile refers to FerrumDock's
archived CUDA resident MC, with different scorer and work accounting.

| Endpoint | Archived hits /240 | Resident S0 hits /240 | Δ pp [95% CI] |
| --- | ---: | ---: | ---: |
| top1 | 120 | 101 | -7.92 [-22.08, +5.42] |
| top9 | 147 | 112 | -14.58 [-29.17, -0.83] |

## Partial archived host-S0 comparison

The cancelled #163 host panel has 74 terminal keys and 166 without a terminal receipt.
Only overlapping terminal keys enter this comparison. The successful subset also requires both
poses to be available. These are descriptive comparisons on selected keys without a host panel estimate.

| Subset | Pairs | Host top-1 / top-9 | Resident top-1 / top-9 |
| --- | ---: | ---: | ---: |
| Both terminal | 74 | 30 / 32 | 30 / 32 |
| Both successful | 64 | 30 / 32 | 30 / 32 |

All ranked RMSD values matched in 64/64 successful pairs. The four work counters shared by both archives matched in 64/64 pairs. The older host rows have no initialization-attempt, acceptance or iteration counters.

## Timing and scope

- Resident S0 median terminal command time 18.6671 s (240).
- Resident S0 median successful command time 20.0169 s (210).
- Archived Vina profile median terminal command time 0.9364 s (240).
- Archived Vina profile median successful command time 0.9364 s (240).
- Partial archived host S0 median terminal command time 51.0505 s (74).
- Partial archived host S0 median successful command time 62.7098 s (64).
- Host-overlap successful keys: median host 62.7098 s and resident 20.1925 s (64 each).

These command latencies are descriptive. Archived and resident engines differ in scoring or
work accounting and were measured in distinct jobs. The rows preserve native ledgers and stage timing.

## Conclusion

1. The resident panel uses frozen development targets and seed keys.
2. The reported pose endpoint uses direct receptor-frame RMSD.
3. Terminal failures are distinct from keys without receipts.
4. The cancelled host cohort supplies descriptive same-key counts only.
5. These operating points do not establish matched-effort or held-out performance.

[Scalar attempts](panel-attempts.jsonl.xz) · [Environment](panel-environment.json) · [Checksums](panel-SHA256SUMS)
