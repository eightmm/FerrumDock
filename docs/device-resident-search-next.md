# Next device search and heterogeneous execution increment

`fd-cuda::heterogeneous` provides kernel-language-neutral host packing of
independently typed ligands and their logical chains, with checked flat ranges,
local atom indices and task identity. The current validated CUDA C++ baseline
uses bundled `sm_75` PTX. It provides single-ligand reference launches
and a shared-grid solver that packs compatible identical-ligand requests.

Rust is the preferred future kernel source language under evaluation with
`cuda-oxide`, gated by CR-00 through CR-08. The new heterogeneous
cross-ligand and GPU-resident MC kernels take their language choice from the
CR-01 driver/ABI and CR-02 scoring/grid results. Rust-authored CUDA kernels
remain proposed. [CUDA Rust migration RFC](cuda-rust-migration.md),
[Kernel documentation](../kernels/README.md)

## Cross-ligand kernel

Use one grid/profile per first heterogeneous batch. Select by exact
grid/profile/optimizer/precision identity, not by counts alone. Each thread
or warp reads ChainOwner then the owning LigandRange, using local atom and
pair/joint indices plus explicit base offsets. The moving-list offset is
global. Use checked variable strides for atom work, torsion state, chart
vectors and optimizer auxiliary history. Never assume the first ligand's
dimensions or pivot. Keep one task's chain identity independent of physical
lane. Compare each batched output to individual calls before profiling.
The host estimate is only a planning number; derive exact device allocations
from finalized kernel layout, include grid/scratch/inflight/allocator margin
and query free capacity before submission.

## GPU-resident MC

Current fd-optim/mc_search.rs samples, mutates and accepts on host; CUDA
local_opt kernels already run complete local minimizations on device. First
extract shared device-callable local solve primitive (no nested kernel
launch and no copy of scoring formulas). Keep per-chain current/trial/best
pose, energy, RNG counter/state, proposals and evaluation ledger on device.
Implement bounded chunks preserving existing mutation distributions,
acceptance rule and budget, with explicit invalid trial status. Do not
reinitialize RNG at chunk boundaries or equate local-solve failure with
normal rejection. Start with deterministic injected proposal/random streams
to compare CPU and CUDA transitions, then version the device RNG policy.
Output per-chain candidate archive plus work counters; merge/rank/cluster
with existing host reference first. Long persistent kernels, global
candidate compression and alternative search schedules are later experiments.

## Validation / implementation sequence

1. Checked host packing and compatibility are implemented and tested in
   `heterogeneous.rs`.
2. After the CR-01 and CR-02 language decision, implement a single-receptor
   heterogeneous local-solve kernel with a checked C layout. Test numerical
   and pose parity against individual launches at mixed atom/torsion/pair sizes.
3. Generate PTX using the pinned toolchain and update ABI/build provenance;
   don't hand-edit bundled PTX or advertise a kernel without matching source.
4. Chunked MC on one ligand, injected random fixture, per-chain exact budget
   and current/best/acceptance trace, real GPU validation and error tests.
5. Connect hetero MC across ligands and per-device runtime, preserve
   deterministic identity and per-task output even on partial failure.
6. Measure 1/2/4 GPUs, one-complex and real many-ligand/paired workloads,
   occupancy, register/local-memory spills, grid traffic, H2D/D2H events,
   end-to-end wall time at matched docking quality. Then evaluate pinned
   double-buffering and CUDA Graphs; no blanket performance claim.

CUDA implementation, PTX generation and live device validation remain open.
[Prepared prefetch](prepared-prefetch.md), [Multi-device runtime](multi-device-runtime.md),
[Output worker](output-worker.md), [Raw preparation bridge](raw-preparation-bridge.md),
[External benchmark runner](external-benchmark-runner.md)
