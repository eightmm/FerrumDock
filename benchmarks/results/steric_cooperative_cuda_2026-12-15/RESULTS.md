# Resident CUDA MC and Steric Cooperative v1 on 82 development targets

On the same 32,768-evaluation cap, cooperative search won **45 more Top-1
attempts out of 820**. Its median command took **1.621 s versus 0.819 s**.
Returned modes were closer together. Keep the default unchanged. These
development results do not establish a win at equal wall time, a screening
rate or an improvement on unseen targets.

## What ran

Both arms ran FerrumDock with Vina scoring and opt00 on one NVIDIA RTX PRO
6000 Blackwell Max-Q, driver 580.178.04, Linux x86-64, Rust 1.100.1 release.
The control was independent resident MC inside FerrumDock. There was no
external AutoDock Vina run. All 82 development targets from the
[panel v2 manifest](../../panel_v2/manifest.json) ran with seeds 42–51,
one launch per arm and seed, alternating arm order, original inputs and
boxes, 0.375 Å spacing and a 150 s per-command limit. No held-out targets
entered the comparison. The runner launched a fresh process each time
with no separate warm-up trial. Driver cache state was uncontrolled.

The research binary ran FP32 resident search on compute capability 12.0.
The driver compiled bundled PTX 7.0 targeting sm_75. The device build used
Rust 1.99.1, cuda-oxide revision `32b93c104dc6e6445a9884f8e16f4862f2da951f`
and the CUDA 12.9.1 libdevice pinned by the
[kernel build script](../../../tools/build-kernels/build_rust_ptx.sh).
The PTX contains explicit FP32 FMA,
approximate operations and some FP64 FTZ instructions. No per-instruction
JIT trace or runtime toolkit version was recorded.

The experimental build used these shared `dock` options on each prepared
complex, with the same receptor, ligand, box and seed in each pair.

```text
--backend cuda --device-ordinal 0 --optimizer opt00 --scoring vina
--exhaustiveness 16 --search-evaluation-budget 32768 --local-evals 128 --num-modes 9
```

* MC used `--resident-mc --mc-steps 2048`.
* SC used `--policy-preset steric-cooperative-v1`. The CUDA binding was
  specific to the research builds listed below. CPU preset support alone
  does not provide this GPU path. Four walkers each at
  λ = 1, 0.8, 0.6 and 0.4 explored in two resident intervals. Softening
  affected intermolecular repulsion. A host checkpoint coordinated hard
  minimization, a 16-entry hard bank (2 Å cutoff) and restarts. Only hard
  candidates were eligible for final ranking. The search cap includes
  promotion and restart work.

## Pose quality

The primary endpoint was a direct receptor-frame heavy-atom RMSD ≤ 2 Å
at rank 1. No alignment or symmetry correction was applied. Top-3 and
Top-9 were secondary. All 820 pairs remain in every hit denominator.
Both arms finished all 820 commands with no timeout or process failure.

| Depth | MC | SC | SC wins / losses | Difference in percentage points (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 241 (29.39%) | 286 (34.88%) | 121 / 76 | +5.49 [1.71, 9.15] |
| 3 | 307 (37.44%) | 348 (42.44%) | 129 / 88 | +5.00 [1.10, 8.90] |
| 9 | 343 (41.83%) | 390 (47.56%) | 143 / 96 | +5.73 [1.83, 9.63] |

On the original 24 targets, Top-1 was 74/240 for MC and 80/240 for SC.
On the 58 additional development targets the counts were 167/580 and
206/580. Across ten seeds per target, SC recorded more Top-1 hits on
35 targets, tied on 32 and lost on 15. Median Top-1 RMSD was 4.169 vs
3.502 Å and median best returned RMSD was 2.500 vs 2.094 Å (MC vs SC).
The smaller original study with different search settings cannot serve
as a matched control here.

All intervals here use 10,000 paired target bootstrap draws, seed
20261209. Each resampled target carries its seeds together. Intervals are
pointwise. Secondary endpoints and subgroups are exploratory.

## Diversity of returned poses

Only pairs with nine modes in **both** files enter this analysis (812/820).
Eight MC and two SC outputs had fewer than nine modes, with the two SC
shortfalls overlapping MC shortfalls. The analysis averages over eligible
seeds within each target, then gives each of the 82 targets equal weight.
It measures pairwise distances between returned poses in the receptor
frame. The crystal pose does not enter the calculation.

| Measure at depth 9 | MC | SC | SC minus MC (95% CI) |
| --- | ---: | ---: | ---: |
| Mean nearest neighbor distance (Å) | 3.936 | 3.498 | −0.438 [−0.511, −0.369] |
| Mean pairwise distance (Å) | 6.919 | 6.457 | −0.462 [−0.549, −0.378] |
| Representatives at 2 Å | 9 | 9 | 0 [0, 0] |
| Representatives distinct from the other arm | 5.767 | 5.685 | −0.082 [−0.121, −0.044] |

In output order, a representative must be ≥ 2 Å from every previous
representative. A distinct representative must also be ≥ 2 Å from all
nine poses in the other arm. The representative count saturated in both
arms. The continuous distances indicate tighter packing under SC. These
files cannot establish internal archive diversity, lineage contributions,
or Top-10/20/50 recall.

[pose_diversity.py](../../pose_diversity.py) computes the per-file measure
from two ordered `poses.pdbqt` outputs. From the repository root, pass the
MC file first and the SC file second.

```python
from pathlib import Path
from benchmarks.pose_diversity import pose_diversity

result = pose_diversity(Path("/path/to/mc/poses.pdbqt"), Path("/path/to/sc/poses.pdbqt"))
```

Key `a` is the first file (MC) and key `b` is the second (SC). The metric is
the direct receptor-frame heavy-atom RMSD with no alignment, symmetry or
fitting. Two poses count as distinct at 2.0 Å inclusive (distance ≥ 2.0 Å).
Both files must supply at least nine modes and only the first nine enter.
To aggregate, run each seed pair that meets that requirement, average the
eligible seeds within a target, then weight each target equally. Report the
target and seed denominators. Do not substitute poses from other seeds or
pad shorter runs.

## Effort and latency

| Measure across 820 commands per arm | MC | SC |
| --- | ---: | ---: |
| Evaluations | 26,429,414 | 26,719,876 |
| Completed proposals | 199,067 | 181,500 |
| Local solves | 217,434 | 232,690 |
| Failed local solves | 12,947 | 12,308 |
| Median command wall (ms) | 818.566 | 1,620.706 |
| P95 command wall (ms) | 1,018.926 | 3,223.355 |
| Median search (ms) | 249.442 | 970.142 |
| Median grid build (ms) | 125.670 | 226.379 |

Wall time spans the child process including startup and output, excluding
the runner's subsequent pose validation. Phase medians are independent.
Each process was timed once. This is a matched cap with different realized
effort. Failed solves are part of that effort.

SC charged 1,924,302 evaluations to initialization, 20,600,789 to mutation,
172,280 to fresh restarts, 2,014,740 to checkpoint promotion and 2,007,765
to terminal promotion. Of 16,404 checkpoint attempts, 14,318 qualified.
Of 16,320 terminal attempts, 14,430 qualified. The run installed 1,631 bank
and 765 fresh restarts. These counts do not identify which component
caused the difference in Top-1.

SC transfer receipts had a median 263,808 bytes downloaded for resident
intervals, including 256,128 observation bytes. Median interval uploads
were 248 bytes and checkpoint uploads 2,096 bytes. These are scoped counters.
They exclude unrelated setup and output traffic. Device admission counted
a median 25,502,124 payload bytes. Peak VRAM, occupancy and total bus traffic
were not measured by this protocol.

## Separate experiment on hard promotion batching

The optimization grouped independent hard solves while preserving order
and each remaining budget. The gate required exact output and scientific
accounting agreement in **both arms** before continuing to the next group.

* Original 24 targets, 240 pairs. All 480 commands matched their original
  scientific records. Median SC hard-solve batch count fell from 42 to 8.
  Median SC wall fell from 1.795 to 1.118 s (37.7% lower). The median of
  paired wall changes was −701 ms [−1,052, −302]. The MC control medians
  were 818.572 and 818.624 ms, paired change −0.162 ms [−0.610, 0.061].
  This was a later replay, with possible temporal drift.
* Next 20 targets, 200 pairs. **Gate failed at 399/400.** All 200 SC records
  matched. For independent MC on `1mtv`, seed 44, proposals changed 250 → 251,
  solves 275 → 276 and failed solves 21 → 22. Both commands used 32,768
  evaluations and returned the same pose file. A targeted diagnostic with
  32 repeats per arm and binary did not reproduce the discrepancy. Its cause
  remains unknown. The failed run remains in the record. The exact matches
  in the first group cannot establish run-to-run determinism.
* The remaining 38 targets were not replayed. Timing is reported only for
  the complete first group. No panel-wide speed claim or adoption follows.

## Verification and scope

Run from the repository root with Python's standard library.

```sh
python3 -B benchmarks/results/steric_cooperative_cuda_2026-12-15/verify.py
```

[by_target.tsv](by_target.tsv) carries one row per target and seed.
`*_hit` is the first qualifying one-based rank, or zero. RMSDs are in
angstroms, rounded to six decimals after classification. Times are
microseconds. `sc_bank` and `sc_fresh` count installed restarts.
`replay_*` is `NA` outside the accepted 24-target replay.
[diversity.tsv](diversity.tsv) gives target means and paired seed counts.
The verifier checks table and panel hashes, target and seed coverage,
effort charges and endpoints, and recomputes the paired estimates.
No recorded value rounded to exactly 2.000000 Å. Such a value would need
the original unrounded measurement to verify its hit status.

A separate local validation checked 492 input digests, 1,640 outputs,
14,740 pose RMSDs and all 812 depth-nine comparisons against the source
artifacts. The original runner viewed the panel through a temporary
fixture mapping. The tables contain no structures. The verifier does
not rerun docking or authenticate external files. Full raw receipts,
prepared inputs and experimental GPU builds are outside this report.
The two runner files were experimental copies from independent source
trees. In particular, the comparator digest differs from the file in
the baseline checkout. The identifiers describe those snapshots. They do not
establish availability on a release or the current main branch.

| Component | Git tree or SHA-256 |
| --- | --- |
| Original GPU source tree | `7c686a93919e52e2dceb0e986e583b4433210eb1` |
| Original executable | `98262eb250c6f1f58ff610c958ea264a48f1bb990cfb0150a2d8c64903f655dc` |
| Batched GPU source tree | `1bed5ed5a8c047f5f7654c4cbd1bf3747e512e31` |
| Batched executable | `35db41279a20a6369a5780aa327057ab9518dbf17d46772509e1a0e68b2b3a70` |
| Shared bundled PTX | `80f4ecbaa919c07f8d6ff017956c0f1aa7a6e860f4b43055ae438eb3e5c9b3f4` |
| Experimental comparator tree | `9e418dc5513e1a1fe0ebddecb471faaaee7996ff` |
| Experimental compare_engines.py | `9ec8e8ef0f036ff0643b80d276942c1e2bd0d03e463906236de18cbe27eb2db9` |
| Experimental diversity tree | `b7ac56dd4234b291c694b630e7f93f4a6c50d3eb` |
| Experimental pose_diversity.py | `c1d437224ae8aac0f6240e1381964ab15c62cddf5b3f15c5304b139a3a1f6bfd` |
| Original report, 24 targets from 10gs | `eb88a50864e623ce3098682b9a7f0ce8dc58dfeee16d5618854a6edc79bacbe1` |
| Original report, 20 targets from 1add | `58250bdd3cc3b0aa6b62b13e754354fdc9afd6d0bbf5d57100a0f742c999bb2d` |
| Original report, 19 targets from 1tmn | `13a51bb75d9c5ec6f4b623609d98a7b89f9abf4524e8e9ccc799059b43a35115` |
| Original report, 19 targets from 3eqr | `bc91c2135ab75892ced1741a98ef4da8991e8155d93b348c8b42265b54f7e03f` |
| Accepted replay report, 24 targets | `f163406d23256280788fe241851e17fc1af51de6c2d3460734f06764ca1a7d5e` |
| Failed replay report, 20 targets | `e4995754cb4c11b9462567f0b58dd637832fe9a89fd9ee5406c86979b58f0d87` |
| Diagnostic, original build | `b9e941a80eeba72a5c015b7689fa08c50b981bb26c4a843858969c699f53d92f` |
| Diagnostic, batched build | `4f35e601c5d5482514634d21fc298747382f1f4c0c5bdab6331ab8423dc6bc88` |
