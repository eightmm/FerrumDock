# Flexible-ligand CUDA screen experiments

Panel v2, all 24 targets with ≥13 active torsions; this is an exploratory, previously examined subset. Hits are receptor-frame RMSD ≤2 Å; symmetry uses RDKit chiral substructure matching. Total process wall includes screen setup and outputs, not lock waits or offline RMSD analysis. Each process runs one arm and seed across the same 24 tasks. Use Vina, 9 modes, local cap 128, window 16, output worker, 15,360 requested MC proposals per target. Task completion does not imply convergence. Neither comparison measures PoseBusters validity.

## Search depth, ordered OPT-00

[Shared warp release](ORDERED_PAIRS.md) `f0a11d03985b667b580162d96670010050fa71c5ec82ce3d3a5fcbe0bc0793b6`, `--ordered-pair-gradients`, seeds 42–46, rotating arm order by seed. All 600 completed. Top-1 and Top-9 counts below are out of 120 per arm.

| Chains × steps | Sym 1/9 | Direct 1/9 | Wall s | Actual proposals | Evaluations | Failed solves |
|---|---:|---:|---:|---:|---:|---:|
| 1024×15 | 39/78 | 35/71 | 34.770 | 1,812,135 | 245,281,999 | 120,144 |
| 768×20 | 44/76 | 39/69 | 39.701 | 1,812,120 | 240,947,670 | 103,745 |
| 512×30 | 41/76 | 37/67 | 46.270 | 1,811,430 | 236,592,491 | 86,669 |
| 384×40 | 36/75 | 35/71 | 59.022 | 1,811,440 | 234,493,214 | 77,498 |
| 256×60 | 41/71 | 39/63 | 73.435 | 1,811,700 | 232,459,288 | 68,158 |

No gradient-converged solves. 768×20 gave the highest pooled symmetry Top-1 (+4.17 pp vs 1024×15; paired target bootstrap 95% interval +0.83 to +8.33 pp), but cost 14.2% more wall and lost two Top-9 hits (−1.67 pp, interval −7.50 to +4.17). Bootstrap uses NumPy default_rng(42), 10,000 resamples of 24 targets retaining all seeds. These are unadjusted intervals after multiple comparisons.

### New seeds, same 24 targets

Seeds 47–56, alternating order, 480/480 completed. The same target-level bootstrap retains ten seeds per target.

| Chains × steps | Sym 1/9 per 240 | Direct 1/9 | Wall s | Actual proposals | Evaluations | Failed solves |
|---|---:|---:|---:|---:|---:|---:|
| 1024×15 | 71/146 | 65/135 | 86.003 | 3,622,830 | 490,447,058 | 239,961 |
| 768×20 | 75/148 | 67/135 | 96.468 | 3,622,600 | 481,768,055 | 206,728 |

The Top-1 difference shrank to +1.67 pp [−1.25, +5.00]; Top-9 changed direction to +0.83 pp [−2.92, +4.17]. Neither interval excludes zero. 768×20 took 12.2% longer despite fewer evaluations. Absolute process times varied substantially between seeds. Neither schedule had gradient-converged solves. Across all 15 seeds, symmetry Top-1 was 110 vs 119/360, Top-9 tied at 224/360. This pooled view includes the selection seeds; it is not an independent test. Retain 1024×15 as the speed comparator and do not automatically switch flexible ligands to 768×20.

## Resident OPT-01 first trial, atomic gradients

Frozen release `eda2e816a730ec3bed22f254bc196c538705ed3a21a19e5e73fe77eb3a1f14f7` (before the later standalone guard and help changes), 1024×15, seeds 42 and 43, reverse arm order on seed 43. `--opt01-trial M` vs `--opt01-trial normalized-M` both force four warps per block. All 384 tasks completed. For each arm counts are out of 48, not 48 independent targets. A separate 3PTB one-iteration resident test matched an explicit first-step choice with two evaluations.

| History | Sym 1/9 plain → normalized | Direct 1/9 | Failed solves | Evaluations | Wall s |
|---|---:|---:|---:|---:|---:|
| 1 | 10/27 → 9/20 | 8/23 → 8/20 | 26,858 → 20,878 | 100,168,505 → 100,237,456 | 43.547 → 42.753 |
| 3 | 9/23 → 11/22 | 8/21 → 9/20 | 13,956 → 5,561 | 100,488,614 → 100,670,839 | 44.000 → 43.377 |
| 5 | 13/22 → 11/23 | 13/22 → 10/18 | 13,647 → 4,691 | 100,511,800 → 100,690,201 | 44.477 → 35.337 |
| 7 | 16/29 → 12/22 | 14/27 → 11/20 | 13,978 → 4,872 | 100,470,108 → 100,700,995 | 28.039 → 27.795 |

Summed over histories, failed solves declined from 68,439/3,162,656 to 36,002/3,151,743. All remaining solves were truncated; none met gradient tolerance. This counter combines failure causes. Normalization reduced pooled hits (Top-1 48→43, Top-9 101→87 per 192 runs). Plain m=7 had the highest observed hit counts; its normalized differences had target-bootstrap 95% intervals [−20.83,+4.17] and [−31.25,+2.08] pp respectively. Timing shifted markedly even within a single setting (plain m=1: 29.92 s vs 13.62 s); do not rank histories by these times or compare them directly to ordered OPT-00. No default change.
