# WS02 [P0] — Close CR-08 CUDA Rust numerical and trajectory parity gates

Status: Draft implementation plan; no implementation or new test execution. Baseline: [209ee5d6](https://github.com/eightmm/FerrumDock/commit/209ee5d68b2d9070f3c08c3178e1e1556114f59d), inspected 2026-12-02. Scope: B01–B06. Dependencies: 01 baseline; 03/04 execution identity; 12 benchmark protocol; gate 05/08/09/10 device modifications.

## What already exists and what is missing

CR-00..07, device/fd-cuda-kernels, bundled Rust PTX and explicit dock --cuda-kernels cpp|rust already exist. Resident MC opts into Rust. Do not redo a compiler PoC or adopt cuTile. [CR-08 report](../benchmarks/cr08_rust_vs_cpp_report.md) is in benchmarks/cr08_rust_vs_cpp_report.md (relative path from this document: ../../benchmarks/cr08_rust_vs_cpp_report.md). Historical 4 complexes x 3 seeds x 2 scoring profiles x 2 optimizers yielded Rust BFGS wall ratios cpp/rust 1.265x (Vina) and 1.229x (Vinardo), but raw top-1 success was lower in those BFGS arms. Random-start local energies diverged by up to 197.13 kcal/mol; near-crystal tests pass tighter limits. No verified cause: exp/sincos/FMA/line-search behavior are hypotheses. Grid pose benchmark skipped Vinardo in recorded grid_eval stage. Retain C++/host MC/opt00 defaults.

## Incremental plan

| Task | Work | Primary files |
| --- | --- | --- |
| B01 | Independent scalar/vector math fixtures over actual domain incl exp tails, trigonometric angles, cancellation, FMA, singular/out-of-domain and cutoff boundary. Compare CPU FP64, C++ FP32, Rust FP32 at identical input bits and weights. Check actual PTX math instructions and artifact provenance. | device/fd-cuda-kernels/src/lib.rs, kernels/vina_*.cu, fd-cuda tests |
| B02 | Add opt-in bounded diagnostic trace for fixed selected starts, identical grid bits and fixed chart; stable iteration/trial ID, Cartesian coords, per-term energy/gradient, projected gradient, direction, alpha, Armijo RHS and comparison, curvature sTy, history/reset and status. Separate thread/warp; first divergent trial, not only final energy. Do not instrument production hot path by default. | local_opt.rs, device ABI/kernel, cr08 harness |
| B03 | Reduce trace discrepancy to a minimal test. Correct math or control mismatch based on evidence; isolate one fix at a time. Retain exact objective, rejection/status policy, local work count. No fast-math as a workaround; no bitwise trajectory requirement where FP32 rounding legitimately differs. | owning math/optimizer primitives, CPU oracle |
| B04 | Real device ABI/offset/strides, capacity, synchronization, zero/maximum dimensions, OOM, invalid pose/status; Compute Sanitizer memcheck/racecheck/initcheck/synccheck as applicable, Nsight resource and register/spill data. Test artifacts generated from pinned toolchain, no hand-edited PTX. | driver.rs, build-kernels, tests/cuda_rust_cr*.rs |
| B05 | Compare both profiles and opt00/01 on wider frozen cases with paired starts/seeds, matched evaluation/time and pose-quality frontier. Include warm/cold grid, small and saturated batch, direct symmetry-aware RMSD, validity, all failures. Use explicit backend selection, no silent fallback. | examples/cr08_rust_vs_cpp_bench.rs, WS12 evidence |
| B06 | Only after owner-reviewed CR-08 promotion: change default in one separate small PR, keep explicit C++ rollback for a release; retire C++ source/PTX separately after reproducible deployment, license and support gates. | docs/cuda-rust-migration.md, CLI defaults, kernel packaging |

Source map: crates/fd-cuda/src/{grid,local_opt,mc,resident_mc,driver}.rs; kernels/fd_cuda_abi.h; device/fd-cuda-kernels/src/{abi,lib}.rs; kernels/rust-ptx/manifest.json. Preserve context-affine handles, validated artifact loading, root Rust 1.85.1 offline CPU build, isolated cuda-oxide toolchain and actual driver compatibility. Do not merge unrelated score, preconditioner or population-search changes into the parity experiment.

## Acceptance

- Same input pose/grid and parameter bits for per-evaluation comparisons; independently checked energy/gradient (finite difference away from kinks), correct statuses, bounds, and exact work counters. Publish first-divergence trace and conclusion; if legitimately different paths remain, demonstrate robust quality/time equivalence rather than fabricate equality.
- Run tests/cuda_rust_cr01_pair_poc.rs, cr02 grid build/pose, cr05 local opt, cr06 cooperative, cr07 resident MC on actual supported device where applicable; Vinardo gaps receive explicit tests. CPU-only ignored is not hardware evidence.
- All existing baseline tests, actual source/PTX SHA, ABI and driver provenance recorded. Compute Sanitizer checks or explicit unavailable blocker; no false successful launch.
- CR-08 guardrail is the existing proposed <=5% median matched-work regression plus separately predeclared matched-quality noninferiority and uncertainty on representative cases. No default change if evidence is inconclusive; no claim Rust always faster.
- Coordinate shared device file ownership: 02 math/trace first, then 05 execution, 08 equivalent optimizations, 07/09 score-specific kernels and 10 optimizer variants, each independently measured.

## Review rule

Use existing FD/CR identifiers, recheck current main and active PRs before coding; no merge or default change is authorized by this design. Tests above are planned, not executed. This document-only PR changes only its own file. See WS01 coordination plan for shared file ownership (independently proposed in this series).
