# Resident CUDA FerrumScore S0 pilot

The paired pilot used frozen #152 inputs for 10GS and 1STP, seed 42, and two budgets, 16×5 and 128×30.
Both paths used the same sealed optimized-host/resident binary, the same assigned GPU and one pinned
host CPU per target, direct S0, opt00, a 128-joint-evaluation local cap plus separate replay, up to nine
poses, and a 150-second command cap. The fixed physical score combines intermolecular LJ repulsion
and attraction, an intermolecular steric barrier, and intraligand LJ repulsion and attraction.

Initial pilot jobs #3671/#3673 stopped at the binary-seal path comparison before docking. The replacement
jobs #3675/#3677 verified the same SHA and file identity across path aliases.

## Timing and observed memory

Each cell lists host/resident in that order. Command time covers launch through exit or timeout.
The first 16×5 command can pay a fresh CUDA cache cost. Both 128×30 commands reuse that target's cache.
Arm order alternates across targets and budgets. Timing is descriptive, with no repeats or confidence
intervals. Sampled MiB is device-wide, includes other allocations and can miss brief peaks. A value with
zero samples is unavailable. Achieved occupancy and hardware counters were unmeasured.

| GPU | Target | Budget | Status | Command s | Search s | Peak MiB | Samples | Resident workspace bytes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5070 | 10gs | 16×5 | success / success | 18.546 / 6.578 | 18.205 / 6.289 | 236 / 236 | 19 / 7 | 1722692 |
| 5070 | 10gs | 128×30 | success / success | 106.436 / 63.090 | 106.131 / 62.769 | 240 / 252 | 107 / 64 | 16139716 |
| 5070 | 1stp | 16×5 | success / success | 1.923 / 12.988 | 1.659 / 12.732 | 236 / 236 | 2 / 13 | 938772 |
| 5070 | 1stp | 128×30 | success / success | 30.903 / 9.077 | 30.621 / 8.813 | 236 / 244 | 31 / 10 | 8855444 |
| 4070 | 10gs | 16×5 | success / success | 22.552 / 6.324 | 22.177 / 5.996 | 224 / 224 | 23 / 7 | 1722692 |
| 4070 | 10gs | 128×30 | success / success | 109.044 / 55.432 | 108.705 / 55.081 | 228 / 240 | 109 / 56 | 16139716 |
| 4070 | 1stp | 16×5 | success / success | 1.975 / 16.794 | 1.705 / 16.531 | 224 / 224 | 2 / 17 | 938772 |
| 4070 | 1stp | 128×30 | success / success | 31.557 / 8.428 | 31.293 / 8.140 | 224 / 232 | 32 / 9 | 8855444 |

The warm 128×30 command ratios below divide optimized host wall time by resident wall time
only for successful pairs with exact consumed work. Each ratio uses one paired seed.
- 5070 10gs: 1.69×.
- 5070 1stp: 3.40×.
- 4070 10gs: 1.97×.
- 4070 1stp: 3.74×.

Resident stages are native timings, separate from command latency.

| GPU | Target | Budget | Upload ms | Search kernel ms | Bank kernel ms | Download ms |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 5070 | 10gs | 16×5 | 0.336 | 6267.338 | 1.315 | 0.061 |
| 5070 | 10gs | 128×30 | 1.533 | 62373.441 | 372.957 | 0.206 |
| 5070 | 1stp | 16×5 | 0.299 | 1646.003 | 0.692 | 0.050 |
| 5070 | 1stp | 128×30 | 1.269 | 8573.552 | 216.137 | 0.174 |
| 4070 | 10gs | 16×5 | 0.427 | 5971.254 | 0.909 | 0.080 |
| 4070 | 10gs | 128×30 | 1.844 | 54860.910 | 193.348 | 0.324 |
| 4070 | 1stp | 16×5 | 0.362 | 1585.359 | 0.495 | 0.050 |
| 4070 | 1stp | 128×30 | 1.485 | 7999.102 | 114.028 | 0.258 |

## Scientific work gate

Deltas are resident minus optimized host. The first five columns describe consumed work.
Acceptances and iterations are retained separately as full-ledger diagnostics.

| GPU | Target | Budget | Initialized | Init attempts | Proposals | Joint evals | Replays | Accepted | Iterations | Exact consumed | Exact full |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 5070 | 10gs | 16×5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | True | True |
| 5070 | 10gs | 128×30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | True | True |
| 5070 | 1stp | 16×5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | True | True |
| 5070 | 1stp | 128×30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | True | True |
| 4070 | 10gs | 16×5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | True | True |
| 4070 | 10gs | 128×30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | True | True |
| 4070 | 1stp | 16×5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | True | True |
| 4070 | 1stp | 128×30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | True | True |

## Poses and energies

RMSD is direct receptor-frame heavy-atom RMSD to the frozen crystal. Physical S0, the
confinement penalty and search objective are distinct native quantities. Each score is evaluated
on the pose reported by its own arm. A single seed estimates neither equivalence nor uncertainty.

| GPU | Target | Budget | Top-1 Å H/R | Best of ≤9 Å H/R | Rank-1 physical H/R | Box H/R | Objective H/R |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5070 | 10gs | 16×5 | 7.876 / 7.876 | 5.985 / 5.985 | -35.237 / -35.237 | 0.000 / 0.000 | -35.237 / -35.237 |
| 5070 | 10gs | 128×30 | 7.718 / 7.718 | 3.734 / 3.734 | -39.369 / -39.369 | 0.000 / 0.000 | -39.369 / -39.369 |
| 5070 | 1stp | 16×5 | 7.578 / 7.578 | 7.296 / 7.296 | -21.929 / -21.929 | 0.000 / 0.000 | -21.929 / -21.929 |
| 5070 | 1stp | 128×30 | 0.962 / 0.962 | 0.962 / 0.962 | -25.741 / -25.741 | 0.000 / 0.000 | -25.741 / -25.741 |
| 4070 | 10gs | 16×5 | 7.876 / 7.876 | 5.985 / 5.985 | -35.237 / -35.237 | 0.000 / 0.000 | -35.237 / -35.237 |
| 4070 | 10gs | 128×30 | 7.718 / 7.718 | 3.734 / 3.734 | -39.369 / -39.369 | 0.000 / 0.000 | -39.369 / -39.369 |
| 4070 | 1stp | 16×5 | 7.578 / 7.578 | 7.296 / 7.296 | -21.929 / -21.929 | 0.000 / 0.000 | -21.929 / -21.929 |
| 4070 | 1stp | 128×30 | 0.962 / 0.962 | 0.962 / 0.962 | -25.741 / -25.741 | 0.000 / 0.000 | -25.741 / -25.741 |

Ordered heavy-pose hashes matched in 8/8 pairs. All ranked physical, box and search-objective scores matched exactly in 8/8 pairs at recorded precision.

Terminal non-success attempts: 0/16.

## Verification and provenance

Isolated generation jobs #3661/#3663 reproduced identical Preview D PTX and manifest bytes. Bundled PTX SHA-256 is `91731f27ee41807330e94443b37986b00a11270c359793f5616691bc69c228de`.
Offline sm_75 assembler resource fields are archived as static build evidence. They do not measure live occupancy.
Live CLI 16×5 and resident 2×1 compute-sanitizer memchecks passed on both GPU models in #3669/#3670, with zero memcheck errors.
Original full workspace gate #3668: failed.
Original full CUDA and CLI FP64 gate #3678: failed.
The original CPU and GPU suites hit the static FP64 instruction allowlist. Among the sealed qualification inputs, only that test changed for the reruns. The measured runtime source and bundled PTX stayed identical. The integrated host optimization is present at `4eab0e6` (#163).
Corrected full workspace gate #3680: passed.
Corrected full CUDA and single-GPU CLI gate #3681: passed.
- `workspace`: 1024 passed, 0 failed, 102 ignored.
- `optimizer-example`: 3 passed, 0 failed, 0 ignored.
- `fd-cuda`: 238 passed, 0 failed, 0 ignored.
- `cli-resident`: 1 passed, 0 failed, 0 ignored.
- `cli-fp64`: 1 passed, 0 failed, 0 ignored.
- `cli-integration`: 20 passed, 0 failed, 0 ignored.
The single-GPU CLI integration gate skips the explicit two-GPU screen test.
- Offline `fd_ferrum_s0_mc_search_f32`: 255 registers, 672 stack bytes, 16 shared bytes, 0 reported local bytes.
- Offline `fd_ferrum_s0_mc_bank_f64`: 128 registers, 0 stack bytes, 0 shared bytes, 0 reported local bytes.
Workspace failure: `rust_ptx_fp64_is_limited_to_grid_build_population_policy_and_cold_angles`.
The allowlist rejected `setp.le.f64` at PTX line 95867.

## Conclusion

1. Both S0 paths were attempted in 8 paired configurations.
2. Command timings and memory are descriptive observations on the assigned devices.
3. The pilot consumed-work gate passed; no development panel results are attached here.
4. Pose recovery and native energy values describe the paired pilot only.
5. No full-panel claim or estimate follows from this pilot.

[Pilot protocol](PILOT.md) · [Environment](environment.json) · [Scalar attempts](attempts.jsonl.xz) · [Checksums](SHA256SUMS)
