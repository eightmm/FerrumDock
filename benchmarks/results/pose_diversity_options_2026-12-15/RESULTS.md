# Final pose-selection options, 2026-12-15

The fixture panel varied the final RMSD cutoff or the energy window at a
fixed search budget. CPU and CUDA used Vina, seed 42, opt00, 16 MC steps
per chain, a 128-evaluation cap per solve, a 0.375 Å grid, direct heavy-atom
RMSD and up to 16 poses. Each invocation used one pinned logical CPU.
The CUDA runs used resident MC on one RTX 5070 Ti.

The window is relative to the best candidate's grid search objective. The
RMSD cutoff is the minimum separation between selected representatives.
The comparison covers pose counts and the spread of their energies.

Candidate source `ebe10b0ee9ed23bebdab8bbe1dddd63bd050fbf0`. The comparison baseline was
`761f06c6ef203da81cf04cc45f2d68e98c883fbd`.

## Pose counts and grid objective spreads

Cells show pose count / search-objective spread in kcal/mol. The default
uses a 2 Å cutoff and disables the energy window.

### CPU

| Fixture / chains | Default | Cutoff 1 Å | Cutoff 3 Å | Window 1 | Window 3 | Window 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10GS / 8 | 16 / 2.593 | 16 / 2.474 | 16 / 3.775 | 2 / 0.899 | 16 / 2.593 | 16 / 2.593 |
| 10GS / 32 | 16 / 1.751 | 16 / 1.751 | 16 / 2.225 | 4 / 0.734 | 16 / 1.751 | 16 / 1.751 |
| 1HSG / 8 | 16 / 7.293 | 16 / 3.866 | 16 / 13.229 | 2 / 0.945 | 7 / 2.769 | 14 / 5.820 |
| 1HSG / 32 | 16 / 2.796 | 16 / 2.031 | 16 / 3.389 | 3 / 0.976 | 16 / 2.796 | 16 / 2.796 |
| 1STP / 8 | 16 / 5.498 | 16 / 4.853 | 16 / 6.941 | 1 / 0.000 | 2 / 2.066 | 16 / 5.498 |
| 1STP / 32 | 16 / 4.825 | 16 / 4.825 | 16 / 5.449 | 1 / 0.000 | 5 / 2.825 | 16 / 4.825 |
| 3PTB / 8 | 16 / 3.390 | 16 / 2.806 | 16 / 4.032 | 1 / 0.000 | 12 / 2.932 | 16 / 3.390 |
| 3PTB / 32 | 16 / 2.380 | 16 / 2.087 | 16 / 3.126 | 1 / 0.000 | 16 / 2.380 | 16 / 2.380 |

Slurm 4220 completed all 56 planned attempts.
All 8 same-backend baseline/default pairs wrote identical PDBQT,
SDF, and score-table bytes and matched their scientific manifests. The
manifest comparison excludes elapsed timings and build provenance.
All explicit comparisons matched baseline search effort for their
fixture and chain count.

The number of fixture/budget pairs with different selected poses was 6 for cutoff1, 8 for cutoff3, 8 for window1, 4 for window3, 1 for window6.

[Runs and artifact hashes](cpu/runs.jsonl) ·
[Parity checks](cpu/checks.json) · [Environment](cpu/environment.json)

### CUDA

| Fixture / chains | Default | Cutoff 1 Å | Cutoff 3 Å | Window 1 | Window 3 | Window 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10GS / 32 | 16 / 1.793 | 16 / 1.793 | 16 / 2.193 | 5 / 0.973 | 16 / 1.793 | 16 / 1.793 |
| 3PTB / 32 | 16 / 2.885 | 16 / 2.885 | 16 / 3.462 | 1 / 0.000 | 16 / 2.885 | 16 / 2.885 |

Slurm 4221 completed all 14 planned attempts.
All 2 same-backend baseline/default pairs wrote identical PDBQT,
SDF, and score-table bytes and matched their scientific manifests. The
manifest comparison excludes elapsed timings and build provenance.
All explicit comparisons matched baseline search effort for their
fixture and chain count.

The number of fixture/budget pairs with different selected poses was 0 for cutoff1, 2 for cutoff3, 2 for window1, 0 for window3, 0 for window6.

[Runs and artifact hashes](cuda/runs.jsonl) ·
[Parity checks](cuda/checks.json) · [Environment](cuda/environment.json)

## Fresh screening and pooled docking

In Slurm 4223, a fresh CPU screen of 3PTB and 10GS forwarded the cutoff
and window into both task manifests. Applying 3 Å and a zero grid
objective window changed 16 retained poses to one for each task while
matching realized search effort.

In Slurm 4225, both 3PTB seeds completed in each arm. The same controls
reduced the pooled list from eight poses to one with identical search
effort for each seed. The separate multi-pocket run recorded the 3 Å
cutoff, returned five poses in both arms, and matched the search and
direct ranking work ledger. A pocket energy window returned usage
exit 2 before creating its output directory.

[Fresh screen receipt](screen-smoke.json) · [Pooled docking receipt](pools-smoke.json)

## Reproduction

Build the pinned baseline and candidate with locked offline Rust 1.100.1
and embedded release source receipts. From the repository root, pass
their executable paths and a fresh output directory under `target/`
to the Slurm script for the lane.

[CPU script](run_cpu.sbatch) · [CUDA script](run_cuda.sbatch) ·
[Runner](run_evidence.py) · [SHA256SUMS](SHA256SUMS)

Slurm 4219 passed formatting, strict Clippy and locked offline workspace
tests (1,545 passed, 86 ignored), both Python suites, status, help and the
candidate release build. Slurm 4218 built the exact release baseline.
