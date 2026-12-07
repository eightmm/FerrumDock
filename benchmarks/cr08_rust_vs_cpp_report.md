# CR-08 Wave O7 CUDA benchmark report

On one RTX PRO 6000 Blackwell Max-Q, Wave O7 (`f19c3cd`) accelerated measured
high-DOF Rust resident-MC chunks by **1.93–2.13×** across the four CR-08
sweeps. In the separate `1hsg` auto-budget CLI test, CUDA resident MC took
**13.269 s** for seed 42 and **13.745 s** for 16 packed seeds, a **2.067×**
and **2.141×** speedup over `95da7a64` with matching effort and pose
artifacts. Host-controlled MC produced 19/48 direct top-1 successes for each
backend at both revisions. CR-08 promotion remains open. [Raw suites, provenance and verification](cr08_manifest.json) · [Promotion gates](../docs/cuda-rust-migration.md#5-scientific-regression-and-performance-promotion-gates)

## Build and device

| Item | Matched baseline | Wave O7 candidate |
|---|---|---|
| Production source revision | `95da7a641f00904a0b3696e6843003c4d6a0fc3d` | `f19c3cdca0ac9c1bab2ec28c38f17d136a35d820` |
| Rust PTX SHA-256 | `9d0ab81d5fdda2aa43992e095315b10545c52a813e215d2ffb03015257b29120` | `e28df409c7a62beae2cb45ad46fb70a0e9556712e2ef34e3bb8b27cac9a9d1c9` |
| Device source SHA-256 | `8487d5d1bea2b2c94624bf29c1327e8a2093caab78a81283c86ba00693472a8a` | `46d976b8aa75c3aeba3c3c7fa8294c398a42b437066c8d6f61bbf2ca2b09ceb6` |
| Rust PTX ISA, target and exports | 7.0, `sm_75`, 12 entries | 7.0, `sm_75`, 13 entries |

Device CC 12.0, 188 SMs, NVIDIA driver `580.178.04`, CUDA Driver API
`13000`. Clock snapshots differed between runs and describe only the
sampling instant. Release host builds use Rust 1.85.1. Two candidate
PTX builds used `cargo-oxide 0.5.0`, cuda-rust
`32b93c104dc6e6445a9884f8e16f4862f2da951f`, and Rust
`1.99.1 (58cf8f9c3 2026-10-13)`, and each printed the same PTX and source
hashes. The measured candidate binaries were built before the local commit
from production source equivalent to `f19c3cd`. Test assertion and
reporting-label corrections leave measured arithmetic unchanged. [PTX build manifest](../kernels/rust-ptx/manifest.json)

The bundled C++ grid and local-opt PTX stayed byte-identical (NVRTC
12.8.93, PTX 8.7, FMA contraction enabled, IEEE divide and square root,
FTZ disabled). The separate bundled pair module uses PTX 7.8. Rust keeps
FP64 grid accumulation with FP32 storage, FP32 search math with
`LOG2_E_HI+LO` and `ex2.approx.f32` for exponential, FP32
Cody–Waite/minimax sine and cosine, angle wrapping with cold FP64 guards,
and the existing warp dot/norm order. The manifest records fixture,
binary, PTX, source-file and measurement file hashes. [C++ kernel build contract](../kernels/README.md) · [Measured manifest](cr08_manifest.json)

## CR-08 host-controlled MC

Each revision ran `3ptb`, `1stp`, `1hsg` and `10gs` with seeds 42–44
for each profile and optimizer. Both PTX backends use thread-per-pose
local search under the same host controller, 8 chains × 16 MC steps,
128 local evaluations per solve, and a 0.375 Å grid. The wall timer covers
`run_mc_search` after warm-up, with ready grids and workspaces. It excludes
post-search reference RMSD. `opt00` is BFGS and `opt01` is L-BFGS.
[CR-08 harness](../crates/fd-cuda/examples/cr08_rust_vs_cpp_bench.rs)

| Profile | Optimizer | Before sum wall C++ / Rust (s) | O7 sum wall C++ / Rust (s) | Before C++ / Rust geomean / median | O7 C++ / Rust geomean / median | Before direct top-1 ≤2 Å C++ / Rust | O7 direct top-1 ≤2 Å C++ / Rust |
|---|---|---:|---:|---:|---:|---:|---:|
| vina | opt00 | 17.647 / 11.974 | 17.535 / 11.971 | 1.375× / 1.384× | 1.326× / 1.324× | 5/12 / 7/12 | 5/12 / 7/12 |
| vina | opt01 | 15.508 / 14.285 | 15.502 / 14.362 | 1.041× / 1.030× | 1.029× / 1.038× | 6/12 / 3/12 | 6/12 / 3/12 |
| vinardo | opt00 | 17.075 / 11.690 | 17.088 / 11.703 | 1.305× / 1.339× | 1.305× / 1.339× | 4/12 / 3/12 | 4/12 / 3/12 |
| vinardo | opt01 | 14.052 / 12.661 | 14.059 / 12.669 | 1.076× / 1.097× | 1.075× / 1.098× | 4/12 / 6/12 | 4/12 / 6/12 |

Each sweep has 12/12 completed pairs with zero case or run errors. Success
requires a feasible top-ranked pose at raw heavy-atom RMSD ≤2.0 Å in the
receptor frame. Denominators include all requested pairs. For each completed
pair with positive wall times, `r = C++ wall / Rust wall`. The geomean is
`exp(sum(ln(r)) / n)`. The median uses the middle sorted value, or the mean of
the middle two for even `n`. Summed columns add the 12 search walls per
backend. All four host sweeps favor Rust by the candidate geomean, while
before/after movement is small and varies by sweep. Individual quality
differences persist. For example, O7 Vina `opt01` has 3/12 Rust successes
and 6/12 C++ successes.

Candidate Vina standalone grid checks agree within `1.221e-4` kcal/mol
across 24 pairs. The harness skips that check for Vinardo. The largest
paired top-1 search-objective delta is 5.1823 kcal/mol, and the largest
random-start local-opt endpoint delta is 148.2851 kcal/mol. Endpoint
measurements leave the cause of the trajectory divergence unresolved.
[Pair results and energy diagnostics](cr08_manifest.json)

## CR-08 high-DOF Rust resident MC

The supplementary `rust_mc_chunk` field measures the warm
`GpuMcWorkspace` reinitialization plus one completed chunk. Workspace
creation happens before timing. This workload runs warp-per-chain local
optimization and device RNG, uses different starts from the host search,
and omits the host candidate archive and RMSD. The comparison below is
Rust resident MC before versus after O7 within the same workload.

| Complex | Profile | Optimizer | Before median wall (ms) | O7 median wall (ms) | Before/O7 medians | Median of paired speedups |
|---|---|---|---:|---:|---:|---:|
| 1hsg | vina | opt00 | 830.678 | 398.500 | 2.085× | 2.067× |
| 10gs | vina | opt00 | 564.207 | 290.570 | 1.942× | 1.950× |
| 1hsg | vina | opt01 | 883.389 | 422.330 | 2.092× | 2.096× |
| 10gs | vina | opt01 | 569.471 | 292.944 | 1.944× | 1.944× |
| 1hsg | vinardo | opt00 | 829.495 | 389.953 | 2.127× | 2.127× |
| 10gs | vinardo | opt00 | 544.466 | 276.256 | 1.971× | 1.971× |
| 1hsg | vinardo | opt01 | 836.946 | 402.224 | 2.081× | 2.064× |
| 10gs | vinardo | opt01 | 557.812 | 289.659 | 1.926× | 1.927× |

Each row has 3/3 matched seeds. Completed evaluation counts and best
feasible total energies match per seed across the two revisions for all
24 high-DOF rows. The median-of-pairs column takes the median of the
three per-seed before/O7 wall ratios. Evaluation counts, energies and all
48 CR-08 chunk timings per revision are in the manifest. [Raw CR-08 sweeps](cr08_manifest.json)

## Fixed-effort `1hsg` resident-MC scaling

The `95da7a64` resident baseline already uses **four 32-lane warps per
128-thread block**, one chain per warp, with global coordinate and gradient
scratch. The new entry supports 1, 2, 4 or 8 warps. For up to 64 atoms it
copies atom descriptors once per block, followed in shared memory by each
warp's coordinate and gradient scratch. A block barrier publishes the atom
copy before any tail warp exits. The tuned entry also drops a redundant
warp barrier after loading chain state. The allocation is
`atom_count × (32 + 32 × warps_per_block)` bytes and larger ligands use
global scratch. The baseline entry remains available as `legacy`.
With the environment variable unset, compute major 12, 32–64 atoms, at
least 8 active torsions and a positive chain count select two warps when
`ceil(active_chains / 4) < SM_count`. Other shapes use legacy. A Rust
resident-MC workspace reads `FD_CUDA_MC_WARPS_PER_BLOCK` once at creation.
Set `FD_CUDA_MC_WARPS_PER_BLOCK=legacy|1|2|4|8` to select one of the
supported modes. `legacy` uses the original four-warp entry. The numeric
values select the tuned entry with that many warps per block. Any other
value, including `auto` or an empty value, returns `InvalidInput`.
[Selection policy](../crates/fd-cuda/src/mc.rs) · [Shared layout and entry contracts](../device/fd-cuda-kernels/src/lib.rs)

Fixed Vina/BFGS workload, 49 ligand atoms, 14 torsions, eight chains per
seed, 16 proposals per chain and 128 evaluations per local solve. The
matched cap is `(16 + 1) × 128 = 2,176` per chain, including the initial
solve. An early 128-per-chain baseline exhausted the cap in initialization
and attempted zero proposals. The table uses the corrected matched run.
[Fixed-effort harness](../crates/fd-cuda/examples/fd_o7_resident_mc_bench.rs)

| Seeds | Completed evaluations | Before / O7 wall median (ms) | Before / O7 kernel event median (ms) | Before / O7 seeds/s | Wall speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 17,205 | 813.280 / 390.896 | 812.001 / 390.216 | 1.230 / 2.558 | 2.081× |
| 16 | 268,204 | 886.704 / 404.742 | 885.730 / 404.042 | 18.044 / 39.531 | 2.191× |

Each median uses three repeats after an untimed single-seed warm-up.
Wall begins at workspace creation and includes initialization, launch,
synchronization and chunk readback. Ready grids and generated start poses
are outside that interval. The original log labels the host upload-enqueue,
readback and chunk intervals as events. Kernel time uses CUDA events.
Measured chain rows and output digests match between revisions and across
explicit modes. The digest covers best-pose bits, score and effort counters.
The seed-42 chain summaries also match between single and packed layouts.
Packing throughput, `(16 / packed median) / (1 / solo median)`, changes from
14.675× to 15.453×.

The earlier explicit-mode calibration used the same fixed workload and the
same outputs. At the same four-warp width the shared entry reduced wall from
813.687 to 397.704 ms (solo) and from 883.290 to 408.474 ms (packed).
That comparison includes the scratch and synchronization changes. Two warps
gave the lowest measured wall medians for both widths. The final default replay is the O7 row above.

| Requested mode | 1 seed wall median (ms) | 16 seeds wall median (ms) |
|---|---:|---:|
| `legacy` | 813.687 | 883.290 |
| `1` | 413.094 | 426.603 |
| `2` | 390.657 | 405.078 |
| `4` | 397.704 | 408.474 |
| `8` | 400.831 | 414.174 |

## Auto-budget `1hsg` CLI

The CLI ran Vina `opt00` with eight chains per seed, 237 requested MC
steps per chain and at most 320 evaluations per solve
(`dof-scaled-v1`). Both builds completed 16/16 packed seeds in one
packed launch and wrote nine modes per seed. Command-internal wall covers
input handling, grid, search and per-seed artifact output. Packed internal
time is sampled before the enclosing summary files are written. Candidate
outer process wall includes command startup and exit. The baseline evidence
has command-internal wall only. Speedup divides the two internal wall times.

| Workload | Before command wall (s) | O7 command wall (s) | O7 process wall (s) | Before / O7 search kernel (s) | Wall speedup |
|---|---:|---:|---:|---:|---:|
| 42 solo | 27.432 | 13.269 | 13.40 | 27.128 / 12.992 | 2.067× |
| 42–57 packed | 29.435 | 13.745 | 13.99 | 28.988 / 13.292 | 2.141× |

Seed 42 uses 584,084 joint evaluations and the 16-seed run uses 9,092,358
in each build. Effort counters and PDBQT, SDF and score TSV hashes match
before/after for seed 42 solo and all 16 packed seeds. Candidate solo seeds
42–44 also match their packed outputs and effort. Using the seed-42 solo
wall as reference, packed seeds/s rises by 14.911× at baseline and 15.445×
at O7. The per-seed table applies to both packed builds, including the
three seeds that initialized seven chains. The raw legacy manifest field
`mc_steps_per_chain` shows the aggregate request of 1,896 proposals. The
CLI resolves 237 per chain. Its `chains_completed` and
`mc_proposals_completed` counters record initialized chains and attempted
proposals respectively. [CLI output accounting](../crates/fd-cli/src/dock.rs)

| Seed | Top-1 direct Å | Best direct Å | Poses ≤2 Å | Chains initialized / requested | Proposals attempted / requested | Evaluations | Failed local solves |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1.411 | 1.411 | 1/9 | 8/8 | 1,896/1,896 | 584,084 | 214 |
| 43 | 11.020 | 1.324 | 1/9 | 7/8 | 1,659/1,896 | 509,215 | 201 |
| 44 | 0.398 | 0.398 | 1/9 | 8/8 | 1,896/1,896 | 581,081 | 217 |
| 45 | 0.433 | 0.433 | 1/9 | 8/8 | 1,896/1,896 | 586,374 | 202 |
| 46 | 10.387 | 3.738 | 0/9 | 8/8 | 1,896/1,896 | 583,862 | 228 |
| 47 | 11.049 | 4.394 | 0/9 | 8/8 | 1,896/1,896 | 579,344 | 233 |
| 48 | 10.371 | 1.463 | 1/9 | 8/8 | 1,896/1,896 | 580,883 | 249 |
| 49 | 0.379 | 0.379 | 1/9 | 8/8 | 1,896/1,896 | 587,226 | 189 |
| 50 | 11.045 | 4.130 | 0/9 | 8/8 | 1,896/1,896 | 581,385 | 224 |
| 51 | 0.426 | 0.426 | 1/9 | 8/8 | 1,896/1,896 | 582,348 | 225 |
| 52 | 0.797 | 0.797 | 1/9 | 7/8 | 1,659/1,896 | 506,981 | 212 |
| 53 | 0.365 | 0.365 | 1/9 | 8/8 | 1,896/1,896 | 578,308 | 238 |
| 54 | 11.049 | 3.567 | 0/9 | 7/8 | 1,659/1,896 | 511,454 | 188 |
| 55 | 0.346 | 0.346 | 1/9 | 8/8 | 1,896/1,896 | 585,219 | 201 |
| 56 | 0.400 | 0.400 | 1/9 | 8/8 | 1,896/1,896 | 578,848 | 229 |
| 57 | 0.420 | 0.420 | 1/9 | 8/8 | 1,896/1,896 | 575,746 | 253 |

Packed quality is 10/16 seed top-1 successes and 12/16 seeds with at least
one successful pose (12/144 poses). The comparator loads the fixture
reference and checks PDBQT heavy-atom serial and label identity before
taking RMSD without alignment. Graph symmetry values in the JSON are
diagnostic. [Pose evaluation](compare_engines.py)

## Exploratory Uni-Dock 1.2.0 comparison

Three independent solo processes per engine on prepared `1hsg`, Vina
scoring, matching box, seeds 42–44 and nine output poses per seed.
Uni-Dock used its actual `--gpu_batch` interface with one ligand and
`--search_mode balance` (printed exhaustiveness 384). FerrumDock used the
auto-budget solo configuration above with 5,451 attempted proposals and
1,674,380 evaluations across the three seeds. Native search budgets, trajectories and ranking differ.

| Seed | O7 process s | O7 top-1 / best direct Å | O7 poses ≤2 Å | Uni-Dock process s | Uni-Dock top-1 / best direct Å | Uni-Dock poses ≤2 Å |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 13.400 | 1.411 / 1.411 | 1/9 | 3.326 | 10.667 / 1.537 | 1/9 |
| 43 | 13.440 | 11.020 / 1.324 | 1/9 | 2.970 | 4.246 / 1.314 | 3/9 |
| 44 | 13.440 | 0.398 / 0.398 | 1/9 | 2.970 | 1.632 / 1.632 | 1/9 |

| Engine | Completed seeds | Top-1 successes | Seeds with any success | Successful poses | Total process s | Successful poses/s |
|---|---:|---:|---:|---:|---:|---:|
| FerrumDock O7 auto | 3/3 | 2/3 | 3/3 | 3/27 | 40.280 | 0.07448 |
| Uni-Dock 1.2.0 balance | 3/3 | 1/3 | 3/3 | 5/27 | 9.266 | 0.53963 |

Uni-Dock produced 7.245× as many successful poses per process-second in
this sample. The rate divides all written poses at direct RMSD ≤2 Å by summed outer
process seconds across all requested runs, including startup and output
and excluding subsequent RMSD validation. This measures one prepared
ligand across three seeds at the engines' native settings. Broader
screening throughput and matched-effort or matched-quality superiority
require separate evidence.

## Static resources and direct-grid control

Offline `ptxas -v -arch=sm_120` reported the following for the resident
entries. Runtime measurements used the bundled PTX through the CUDA driver.
Spill bytes here are assembler reports. Nsight, L1 behavior and achieved
occupancy were unmeasured.

| Revision / entry | Registers/thread | Stack frame B | Spill stores B | Spill loads B | Barriers |
|---|---:|---:|---:|---:|---:|
| Baseline `fd_vina_mc_chunk_f32` | 255 | 1,288 | 340 | 428 | 0 |
| O7 `fd_vina_mc_chunk_f32` | 255 | 1,304 | 356 | 460 | 0 |
| O7 `fd_vina_mc_chunk_warp_f32` | 255 | 1,304 | 372 | 468 | 1 |

The candidate driver resource query reports theoretical limits of 2
resident blocks/SM for legacy and 8, 4, 2 and 1 for the tuned 1-, 2-, 4-
and 8-warp modes at 49 atoms. All five calculate a 16.7% maximum
resident-thread fraction per SM. Two warps distribute 8 or 128 chains over
4 or 64 blocks. Legacy uses 2 or 32 blocks for those chain counts. These are
launch geometry and resource limits. The timing data leave the relative
contributions of SM distribution, shared scratch and synchronization unresolved.
[Assembler and driver resource records](cr08_manifest.json)

Static PTX audit found 147 FP64 instructions in each of the two grid-build
entries in both builds. The cold angle-wrap and sine/cosine helpers have
11 and 37 respectively. Every other exported entry has zero, including
the new resident-MC entry. The audit counts instructions in the emitted
entry/helper bodies. It gives no runtime invocation count for the cold guards.

Selected FD-005 `1hsg` direct pose-grid rows used the same **bundled C++**
PTX in both runs, with 10 warm-ups and 100 timed iterations per row.
Kernel medians are nearly unchanged. Host-wall variation in this control
illustrates measurement noise.

| Pose count | Mapping | Before / O7 wall median (ms) | Before / O7 kernel median (ms) |
|---:|---|---:|---:|
| 1 | ThreadPerPose | 0.320329 / 0.319688 | 0.277760 / 0.277776 |
| 1 | WarpPerPose | 0.061890 / 0.061365 | 0.020032 / 0.019680 |
| 256 | ThreadPerPose | 1.122265 / 1.094682 | 0.990368 / 0.990368 |
| 256 | WarpPerPose | 0.152682 / 0.125685 | 0.023712 / 0.023712 |
| 16,384 | ThreadPerPose | 6.053757 / 5.657911 | 1.081872 / 1.072288 |
| 16,384 | WarpPerPose | 5.443497 / 4.915908 | 0.570528 / 0.570528 |

For Rust local optimization, thread-per-pose and warp-per-pose accumulate
contributing intramolecular pairs in different FP32 reduction orders.
Rounding can change near-equal energy comparisons, including line-search
acceptance and downstream candidate selection. The resident-MC bitwise
tests cover their selected fixtures and modes.

## Verification and scope

The recorded release lanes had 518 workspace passes and 45 ignored tests,
98 `fd-cuda` live-lane passes and 12 `fd-cli` live passes, with zero failures.
The final warp-mode bitwise check, including nonzero intramolecular pair
forces, passed individually. The shared-grid-module test verified that
allocations survive a forgotten pending handle and that abort releases them.
The dedicated forgotten-handle integration test also passed. The full CUDA
lane passed the grid-builder atomic nonfinite-overflow check. Strict rustfmt and Clippy passed.
[Verification evidence](cr08_manifest.json)

The experiment covers one physical Blackwell GPU and a small set of
prepared complexes. No new Compute Sanitizer, multi-GPU or cross-generation
profiling is recorded. The resource queries, clock snapshots and
wall timings leave attribution to individual changes unresolved. O7's evidence supports the
measured high-DOF Rust resident-MC path. Host-MC trajectory parity and
broader device coverage were still open at Wave O7. D-015 was unresolved at
that baseline, when CUDA C++ remained the validated default. [CR-08 migration contract](../docs/cuda-rust-migration.md)

## Reproduction

Use separate checkouts for the two production revisions and expose only the
assigned CUDA device for these single-device runs. Set `out` to a fresh artifact directory for each revision and
`device` to its visible ordinal. In the baseline checkout, supply the
same fixed-effort example source from `f19c3cd` as a benchmark-only
overlay. Leave default warp selection active except when calibrating.

```bash
export CARGO_TARGET_DIR=/tmp/fd-target-codex-o7 PYTHONDONTWRITEBYTECODE=1
set -o pipefail
unset FD_CUDA_MC_WARPS_PER_BLOCK FD_CUDA_COMPILE_NVCC
device=0
out=$(mktemp -d)
for profile in vina vinardo; do
  for optimizer in opt00 opt01; do
    flock /tmp/fd-gpu-bench.lock cargo run --release --locked --offline \
      -p fd-cuda --example cr08_rust_vs_cpp_bench -- \
      --device "$device" --cases 3ptb,1stp,1hsg,10gs --seeds 42,43,44 \
      --scoring "$profile" --optimizer "$optimizer" --chains 8 --steps 16 \
      --local-evals 128 --spacing 0.375 --include-mc-chunk \
      --json "$out/${profile}_${optimizer}.json"
  done
done
flock /tmp/fd-gpu-bench.lock cargo run --release --locked --offline \
  -p fd-cuda --example fd_o7_resident_mc_bench -- \
  --device "$device" --reps 3 | tee "$out/resident_mc_matched.log"
for warps in legacy 1 2 4 8; do
  flock /tmp/fd-gpu-bench.lock env FD_CUDA_MC_WARPS_PER_BLOCK="$warps" \
    cargo run --release --locked --offline \
    -p fd-cuda --example fd_o7_resident_mc_bench -- --device "$device" --reps 3
done
flock /tmp/fd-gpu-bench.lock cargo run --release --locked --offline \
  -p fd-cuda --example fd005_profile -- --json "$out/fd005.json"
```

Build FerrumDock with `cargo build --release --locked --offline -p fd-cli`.
Set `fd` and `uni` to the prebuilt FerrumDock and Uni-Dock executables.
Use `time` around the binaries so wall excludes Cargo and subsequent
pose evaluation. Use the baseline checkout for the seed-42 and packed
FerrumDock legs and the candidate checkout for all legs.

```bash
fixture=fixtures/pdb_complexes/1hsg
dock_args=(dock --receptor "$fixture/receptor.fdmol" --ligand "$fixture/ligand.fdmol"
  --box-json "$fixture/box.json" --backend cuda --device-ordinal "$device"
  --cuda-kernels rust --resident-mc --scoring vina --optimizer opt00
  --spacing 0.375 --exhaustiveness 8 --num-modes 9 --mc-steps auto --local-evals auto)
for seed in 42 43 44; do
  flock /tmp/fd-gpu-bench.lock /usr/bin/time -f %e -o "$out/fd-$seed.seconds" \
    "$fd" "${dock_args[@]}" --seed "$seed" --out-dir "$out/fd-$seed"
  mkdir -p "$out/uni-$seed"
  flock /tmp/fd-gpu-bench.lock /usr/bin/time -f %e -o "$out/uni-$seed.seconds" "$uni" \
    --receptor "$fixture/receptor.pdbqt" --scoring vina --seed "$seed" --num_modes 9 \
    --center_x 11.634 --center_y 22.47 --center_z 5.8585 \
    --size_x 22.854 --size_y 20.0 --size_z 20.0 \
    --gpu_batch "$fixture/ligand.pdbqt" --search_mode balance --dir "$out/uni-$seed"
done
flock /tmp/fd-gpu-bench.lock /usr/bin/time -f %e -o "$out/fd-packed.seconds" "$fd" "${dock_args[@]}" \
  --seeds 42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57 --out-dir "$out/fd-packed"
```

Use `load_case`, `graph_permutations` and `evaluate_poses` on the
resulting PDBQT files against the checked-in `1hsg` fixture. Use the
direct RMSD fields for the threshold and rate calculations.
[Comparator source](compare_engines.py)

Set and export `CARGO_OXIDE` to the pinned builder executable. Run it
twice from the candidate checkout. Compare the two PTX and provenance
files and assemble the same PTX for the static Blackwell resource report.

```bash
for run in 1 2; do
  flock /tmp/fd-gpu-bench.lock env CARGO_NET_OFFLINE=true bash tools/build-kernels/build_rust_ptx.sh
  cp kernels/rust-ptx/fd_cuda_kernels.ptx "$out/rust-ptx-$run.ptx"
  cp kernels/rust-ptx/manifest.json "$out/rust-ptx-$run.json"
done
cmp "$out/rust-ptx-1.ptx" "$out/rust-ptx-2.ptx"
cmp "$out/rust-ptx-1.json" "$out/rust-ptx-2.json"
sha256sum "$out/rust-ptx-1.ptx" "$out/rust-ptx-2.ptx"
ptxas -v -arch=sm_120 kernels/rust-ptx/fd_cuda_kernels.ptx -o "$out/fd_cuda_kernels.sm120.cubin"
```

The release verification commands use the candidate checkout and the pinned
host toolchain. Run the CUDA lanes serially on the assigned device.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
flock /tmp/fd-gpu-bench.lock cargo test --release --workspace --locked --offline
flock /tmp/fd-gpu-bench.lock cargo test --release -p fd-cuda --locked --offline -- --include-ignored --test-threads=1
flock /tmp/fd-gpu-bench.lock cargo test --release -p fd-cli --test dock_real_pdb --test screen_cli --locked --offline -- \
  --ignored --test-threads=1 --skip live_two_device_screen_preserves_task_identity
```

## Wave O6 Archive (95da7a6 / PTX 9d0ab81d)

### Grid Build & Atomic Readback (P3: Lattice-Extent Receptor Culling + 4-byte `nonfinite_flag`)

Measured in the same 48-run sweep recorded in [`cr08_manifest.json`](cr08_manifest.json) (showing `opt00` grid-build stage times; `opt01` grid-build measurements are recorded alongside in `sweeps` and match within ~0.3 ms):

| Profile | Complex | C++ Kernel (ms) | Rust Kernel (ms) | Speedup | C++ DtoH (ms) | Rust 4B Atomic DtoH (ms) |
|---|---|---:|---:|---:|---:|---:|
| `vina` | `3ptb` | 136.30 | 98.94 | **1.38x** | 4.015 | **0.018** |
| `vina` | `1stp` | 142.91 | 81.91 | **1.74x** | 1.876 | **0.025** |
| `vina` | `1hsg` | 138.52 | 99.68 | **1.39x** | 2.592 | **0.030** |
| `vina` | `10gs` | 234.95 | 95.23 | **2.47x** | 1.832 | **0.026** |
| `vinardo` | `3ptb` | 127.59 | 80.33 | **1.59x** | 3.783 | **0.028** |
| `vinardo` | `1stp` | 135.26 | 65.34 | **2.07x** | 2.260 | **0.034** |
| `vinardo` | `1hsg` | 130.29 | 82.23 | **1.58x** | 2.530 | **0.030** |
| `vinardo` | `10gs` | 227.45 | 79.54 | **2.86x** | 2.250 | **0.011** |

### Exploratory `expf` vs `ex2.approx.f32` Accuracy & Wall-Time Ablation

All variants below keep pure-FP32 Cody-Waite/minimax `sincos_f32` and FP32 `wrap_angle_pi_f32` (0 `.f64` ops in hot local-opt/MC PTX paths; `f64` retained only in `#[inline(never)]` cold fallbacks for `|x| > 105_615` / `|angle| > 12_800`). Earlier ablations were measured prior to final doc cleanup on the same `lib.rs` kernel math; the final `95da7a6` configuration is backed by [`cr08_manifest.json`](cr08_manifest.json):

| `exp_f32_ptx` variant | `vina opt00` Geomean | `vina opt01` Geomean | `vinardo opt00` Geomean | `vinardo opt01` Geomean | `cuda_rust_cr05_local_opt` (`Opt00` max vs C++) | `cuda_rust_cr06_coop_opt` (`1hsg/Opt00 b=16` mean diff) |
|---|---:|---:|---:|---:|---|---|
| Unreduced `ex2.approx.f32(x * LOG2_E)` | 1.357x | 1.068x | 1.319x | 1.101x | **FAIL** (`0.267 > 0.25`) | not run |
| Chebyshev degree-7 `expf` + 2 branches | 1.245x | 0.970x | not run | not run | **FAIL** (`0.260–0.261 > 0.25`) | PASS (`0.0967 < 0.1`) |
| 4-branch `LOG2_E_HI+LO + ex2.approx.f32` | 1.214x | 0.934x | 1.263x | 1.019x | PASS (`0.1126 < 0.25`) | **FAIL** (`0.1268 > 0.1`, before `vec_dot_warp` fix) |
| **Branchless `LOG2_E_HI+LO + ex2.approx.f32` + `run_lbfgs_thread::<false>` + sequential `vec_dot_warp`** (`95da7a6`, PTX `9d0ab81d`) | **1.327x** | **1.037x** | **1.299x** | **1.073x** | **PASS (`0.1126 < 0.25`)** | **PASS (`0.0762 < 0.1`)** |

## Supplementary Unmatched Resident-MC Timings (`GpuMcWorkspace::new_rust`)

These runs use the same receptor grid and `17k`-scale evaluation budget but are **not** a like-for-like isolation of host round-trip overhead: host MC runs `ThreadPerPose` local optimization, maintains a host `CandidateArchive`, and evaluates direct RMSD, whereas `rust_mc_chunk` runs cooperative `WarpPerPose` inside `fd_vina_mc_chunk_f32` (`mc.rs`), seeds chain RNG via `derive_chain_rng_seed`, omits host archive/RMSD tracking, and uses distinct initial poses.

| Scoring | Optimizer | Runs | Median `rust.wall_ms / mc_chunk.wall_ms` | `3ptb` `mc_chunk` range (ms) | `1hsg` `mc_chunk` range (ms) |
|---|---|---:|---:|---:|---:|
| `vina` | `opt00` | 12 | **2.466x** | 41.83–43.10 | 814.96–835.63 |
| `vina` | `opt01` | 12 | **2.667x** | 49.67–50.04 | 862.76–910.76 |
| `vinardo` | `opt00` | 12 | **2.380x** | 41.31–43.77 | 782.32–849.69 |
| `vinardo` | `opt01` | 12 | **2.479x** | 49.32–51.34 | 803.25–849.86 |

## Agreement, Diagnostics, and CR-08 Verdict

- **Grid evaluation parity (Vina, 24 runs):** Direct 8-pose grid energy evaluation between C++ and Rust PTX agreed to `0.000` on `3ptb` and `1stp`, and `<= 1.221e-4` on `1hsg` and `10gs`. (`cr08_rust_vs_cpp_bench` skips `grid_eval` on Vinardo.)
- **Near-crystal parity (`cuda_rust_cr05_local_opt`) & Cooperative Warp (`cuda_rust_cr06_coop_opt`):**
  - `cr05` (`3ptb`, 32 poses): 3-step `Opt00Bfgs` agrees to `max|E_rust-E_cpp|=2.384e-6`, `max_rmsd_cpp=1.458e-6 A`, `cpp_ms=0.897`, `rust_ms=0.474`; 150-iter passes all four variants (`Opt00` `0.1126`, `Opt01` `0.0819`, `Opt02` `0.0679`, `Opt03` `3.071e-4`).
  - `cr06` (`3ptb` & `1hsg`, `batch=16, 256`): all 3-step and full convergence checks pass (`1hsg batch=256 Opt00Bfgs` `6.81x` faster than C++ thread at `mean_thread=-19.3447` vs `mean_warp=-19.3436`; `Opt01Lbfgs` `3.29x` faster at `-20.4456` vs `-20.4604`; `3ptb batch=16/256 Opt01Lbfgs` `2.95x` / `2.75x`).
- **Colliding random-start trajectory divergence (observed evaluation-cap behavior & hypothesis):** Recorded in `local_evals_probe` of [`cr08_manifest.json`](cr08_manifest.json) (`3ptb,1stp s42`, `vina opt00`, `--local-evals 1,2,4,8,16`), `local_evals=1,2,4,8` showed `local_opt dE = 0.000` on both complexes (`grid_eval dE = 0.000`), while `mc` top-1 scores matched at `le=1,2,4` and diverged at `le=8` on `1stp` (`-3.6106` vs `-3.2056`) and at `le=16` on `3ptb` (`local_opt dE = 7.629e-6`, `top1` `-3.8125` vs `-4.1051`, growing up to `148.29 kcal/mol` on unconstrained 128-eval runs). Because `agreement_check` logs only final energy/pose deltas without intermediate gradients, Armijo decisions, or curvature resets, it remains a **hypothesis** that small FP32 rounding differences on colliding starts cross an Armijo or curvature-reset boundary between `8` and `16` evaluations.
- **Honest CR-08 verdict:** Wave O6 closes both the FP64 stall and grid-readback regressions: Rust PTX (`--cuda-kernels rust`) now finishes in less wall time than CUDA C++ bundled PTX across all four host-MC sweeps (`1.037x–1.327x` geomean, `1.032x–1.338x` median), ties `19/48` `success@2A`, speeds grid build up `1.38x–2.86x` (`0.011–0.034 ms` atomic readback), and passes `cr01`, `cr02`, `cr05`, `cr06`, `cr07`, and `dock_real_pdb`. Wave O6 recommended retaining CUDA C++ (`cpp`) as the validated default pending broader target diversity, Compute Sanitizer checks, and the then-unresolved D-015 licensing decision.

## Wave O11 · Rust PTX resource profile and launch-bound experiment

Reject the launch-bound candidate. All four matched seeds on each of
`3ptb` and `1hsg` took longer in both resident-chunk wall and kernel time
at identical evaluation counts and reported best energies. The O11
runtime and bundled PTX stay at the baseline. [Raw O11 evidence](cr08_manifest.json)

Baseline source `f5b1c2a78e839f2e6c0107d4c562abfe28b44bd5`, bundled
`kernels/rust-ptx/fd_cuda_kernels.ptx` SHA-256
`e28df409c7a62beae2cb45ad46fb70a0e9556712e2ef34e3bb8b27cac9a9d1c9`
(PTX ISA 7.0, target `sm_75`). The candidate is an uncommitted change
against that source revision. It changes `launch_bounds(256)` to
`launch_bounds(256, 2)` on `fd_vina_mc_chunk_warp_f32`. Two generator
runs produced identical output. Only `.minnctapersm 2` was added. PTX
instructions were identical and the audit found no new FP64.
Candidate PTX SHA-256
`76cd20d6d0f8f71721c5c6dd4b9b7c31f9f6e98adda15b0d9a6ef272d9d5e905`.

### Baseline resources and launch geometry

Driver JIT attributes below are from an RTX PRO 6000 Blackwell Max-Q
Workstation Edition (188 SMs, compute capability 12.0, driver 580.178.04,
Driver API 13000). The offline columns are from `ptxas` V13.5.37
(`-v -O3 -arch=sm_120`). Spill bytes are static assembler diagnostics
for the entry body. The manifest also records helper diagnostics.
No achieved occupancy or dynamic spill traffic was measured.

| Entry (omit `fd_vina_` and `_f32`) | JIT registers/thread | JIT static shared B/block | JIT local B/thread | Offline registers/thread | Offline stack B | Offline spill store / load B |
|---|---:|---:|---:|---:|---:|---:|
| `build_grid_checked` | 80 | 4,608 | 0 | 80 | 0 | 0 / 0 |
| `local_opt_bfgs_thread` | 206 | 0 | 0 | 206 | 0 | 0 / 0 |
| `local_opt_bfgs_warp` | 198 | 0 | 560 | 198 | 560 | 0 / 0 |
| `local_opt_lbfgs_thread` | 196 | 0 | 0 | 196 | 0 | 0 / 0 |
| `local_opt_lbfgs_warp` | 182 | 0 | 560 | 182 | 560 | 0 / 0 |
| `mc_chunk` | 255 | 0 | 1,304 | 255 | 1,304 | 356 / 460 |
| `mc_chunk_warp` | 255 | 0 | 1,304 | 255 | 1,304 | 372 / 468 |

| Fixture | GPU atoms | Active torsions / DOFs | Intra pairs | Atom + pair work units | Grid nodes per type (19 XS types, 0.375 Å spacing) |
|---|---:|---:|---:|---:|---|
| `3ptb` | 12 | 1 / 7 | 6 | 18 | 55 × 55 × 55 = 166,375 |
| `1hsg` | 49 | 14 / 20 | 786 | 835 | 62 × 55 × 55 = 187,550 |

The sample launch counts are 8 and 128 chains or local-opt poses, representing
one or 16 jobs of eight. The Driver occupancy API used each launch's block
size and dynamic shared bytes. Both fixtures give the same per-SM limits
below. Each SM supports up to 48 resident warps.

| Mapping | Threads/block | Blocks at 8 / 128 | Dynamic shared B/block, 3ptb / 1hsg | Resident blocks / warps per SM |
|---|---:|---:|---:|---:|
| MC legacy (4 chains/block) | 128 | 2 / 32 | 0 / 0 | 2 / 8 |
| MC tuned (1 chain/block) | 32 | 8 / 128 | 768 / 3,136 | 8 / 8 |
| MC tuned (2 chains/block) | 64 | 4 / 64 | 1,152 / 4,704 | 4 / 8 |
| MC tuned (4 chains/block) | 128 | 2 / 32 | 1,920 / 7,840 | 2 / 8 |
| MC tuned (8 chains/block) | 256 | 1 / 16 | 3,456 / 14,112 | 1 / 8 |
| BFGS or L-BFGS, thread per pose | 128 | 1 / 1 | 0 / 0 | 2 / 8 |
| BFGS or L-BFGS, warp per pose | 128 | 2 / 32 | 0 / 0 | 2 / 8 |

The checked grid builder uses 128 threads/block, zero dynamic shared, and
grid dimensions `(1300, 19, 1)` for `3ptb` or `(1466, 19, 1)` for
`1hsg`. Both calculate 6 blocks and 24 warps per SM (50%). MC and local
optimization calculate 8 warps per SM (16.7%). Those small launch grids
have fewer blocks than the device has SMs. At two warps per MC block,
4 or 64 blocks can cover at most 4 or 64 of 188 SMs, and the device-wide
resident warp upper bounds are about 0.089% and 1.418%. Changing MC
packing changes potential SM coverage even when the per-SM limit is
constant. Thread-per-pose and warp-per-pose also expose different amounts
of parallel work. These geometry examples compare resource limits only.

Offline, the candidate's tuned entry moves from 255 to 128 registers per
thread, 1,304 to 1,816 stack bytes, and 372 / 468 to 768 / 1,036 static
spill store / load bytes. The candidate Driver JIT reports 128 registers
per thread, zero static shared bytes per block and 1,816 local bytes per
thread for the tuned entry. With the
same block sizes and dynamic shared allocations above, the candidate
calculates 16, 8, 4 and 2 resident blocks/SM at 1, 2, 4 and 8 warps/block
on both fixtures. All four calculate 16 warps/SM (33.3%). The queried
block limits for both builds are the same with and without the sample
dynamic shared allocations. At the measured two-warp packing, both builds
launch four blocks for eight chains. The higher per-SM limit leaves the
grid coverage and device-wide resident warp bound at four SMs and 0.089%.

### Matched resident-MC timings

Vina/BFGS (`opt00`), two warps/block forced in both builds, eight chains,
16 proposals per chain and 128 local evaluations per solve. Seeds
42–45 alternate baseline-first and candidate-first. Cells give the median
[min–max] across the four seeds in milliseconds.

| Fixture | Baseline wall | Candidate wall | Baseline kernel | Candidate kernel |
|---|---:|---:|---:|---:|
| `3ptb` | 34.071 [33.803–34.926] | 35.355 [34.926–36.105] | 34.027 [33.765–34.818] | 35.307 [34.878–36.002] |
| `1hsg` | 401.707 [393.786–407.428] | 424.466 [414.819–431.942] | 401.622 [393.693–407.378] | 424.396 [414.715–431.866] |

Candidate median wall time increased by 3.77% on `3ptb` and 5.67% on
`1hsg`. Per-seed wall increases were 3.32–4.12% and 5.34–6.02%,
respectively. Kernel increases spanned 3.29–4.16% and 5.34–6.01%.
The equal outputs for each pair are listed below in seed order. Energies
are rounded here, with full recorded precision in the manifest.

| Fixture | Completed evaluations, seeds 42–45 | Best total energy, seeds 42–45 |
|---|---|---|
| `3ptb` | 16,823 / 16,921 / 16,916 / 17,106 | −6.324331 / −6.324496 / −6.322472 / −6.197032 |
| `1hsg` | 17,039 / 17,407 / 17,027 / 17,108 | −19.480021 / −17.886898 / −17.807648 / −18.739285 |

This experiment covers one GPU and two fixtures at eight chains. The
128-chain rows provide calculated residency only. Runtime attribution,
achieved occupancy, spill traffic and cross-device parity remain
unmeasured. CR-08 cutover remains open.

### Reproduction

Use separate checkouts for the baseline and candidate. In the candidate
checkout, apply the launch-bound change described above and run
`tools/build-kernels/build_rust_ptx.sh` with `CARGO_OXIDE` pointing to the
pinned executable. Use separate host build output directories for the two
bundles. The offline diagnostics assemble each checkout's generated PTX.

```bash
export CARGO_TARGET_DIR=/tmp/fd-target-o11 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d)
sha256sum kernels/rust-ptx/fd_cuda_kernels.ptx
ptxas -v -O3 -arch=sm_120 kernels/rust-ptx/fd_cuda_kernels.ptx -o "$out/sm120.cubin"
```

Run the Driver probe under `flock /tmp/fd-gpu-bench.lock`. Initialize the
assigned device with `cuInit`, `cuDeviceGet`, `cuDevicePrimaryCtxRetain` and
`cuCtxSetCurrent`. Load the bundled PTX with `cuModuleLoadDataEx` (zero JIT
options). Resolve the table entries with `cuModuleGetFunction`. Query
`NUM_REGS`, `SHARED_SIZE_BYTES` and `LOCAL_SIZE_BYTES` via
`cuFuncGetAttribute`. For each geometry call
`cuOccupancyMaxActiveBlocksPerMultiprocessor` with the thread count and
dynamic shared bytes above, then repeat with zero dynamic shared as a
control. Unload the module and release the primary context.

Build the release `fd-cuda` example with `cargo build --release --locked
--offline -p fd-cuda --example cr08_rust_vs_cpp_bench` in each checkout.
Set and export `baseline` and `candidate` to the resulting executables,
`device` to the assigned visible ordinal, and `out` to an existing
output directory. The lock covers the full alternating series.

```bash
flock /tmp/fd-gpu-bench.lock bash -euc '
  for seed in 42 43 44 45; do
    order=(baseline candidate)
    if (( seed % 2 )); then order=(candidate baseline); fi
    for variant in "${order[@]}"; do
      FD_CUDA_MC_WARPS_PER_BLOCK=2 "${!variant}" \
        --device "$device" --cases 3ptb,1hsg --scoring vina --optimizer opt00 \
        --chains 8 --steps 16 --local-evals 128 --spacing 0.375 \
        --include-mc-chunk --seeds "$seed" --json "$out/$seed-$variant.json"
    done
  done
'
```

Read `cases[].runs[].rust_mc_chunk` from each output. The harness warms up
one resident chunk, resets chain state, then reports wall time for
initialization plus chunk execution and the CUDA-event kernel time.

### O11 verification

On the O11 unchanged-runtime branch, workspace release tests had 537 passes
and 45 ignored tests. The `fd-cuda` release live lane had 98 passes and zero
ignored tests. Both lanes had zero failures. Workspace formatting, strict
Clippy, the three FD-009 example tests, the release CLI build, and CLI
`status` and `--help` passed. These totals are independent of the historical
O7 verification above. [O11 verification record](cr08_manifest.json)
