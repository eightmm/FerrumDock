# Resident candidate and grid probes

Isolated copies of the working tree based on `ea330151`; not product features.
Control SHA-256 `9f0813737f754e5c7533a658e9a375e83ddf273e1abab186a1f336f3006ae6f0`.
Same RTX PRO 6000 Blackwell Max-Q, 32 submissions / window 32, device ceiling
8 GiB, Vina ordered FP32 OPT00, 1,024 chains × 15 steps, local cap 128,
seed 42, nine modes, output worker, shared 3PTB receptor as in
[the pair-table probes](STREAM_MEMORY.md). No change to the scientific budget.

* Geometry reuse: only share computed coordinates, world transform and box
  violation if the same chain just appended a feasible best and the current
  translation, quaternion and torsions match it bit for bit. Still emit both
  admissions with their own energy, IDs, proposal and feasibility metadata.
* Terminal archive: only on the last scheduled chunk without final-current
  admission or an archive audit, stop a required greedy archive reduction
  at `min(archive_capacity,num_modes)`. No intermediate or audited trim is
  shortened. The final pass uses the same cutoff, energy window, order and
  metric. This is a CPU change, not GPU clustering.
* Compact suffix: ordered chunks longer than one step with no audit or
  final-current admission read states and best poses, leaving current poses
  on device. Missing currents are explicit, never stale pinned data. Keep the
  two one-step current snapshots. With 4,358 prepared BRANCH records in
  1,024 inputs, three full snapshots cost an estimated 654.14 MiB of payload;
  skipping just the last current saves 49.02 MiB (7.49%). This is buffer-size
  arithmetic, not a PCIe trace. The prototype changes snapshot types and is
  not API-compatible with ordinary consumers.
* Grid: use one flat 32-bit cell index with row/plane offsets in the local
  sampler, preserving corner order. Restricted to small device-built grids
  in this experiment. General host-uploaded grids do not have the same size
  cap; a production implementation would require checked dispatch or a wide
  index fallback.

Each arm gets one excluded warm-up per cohort followed by four timed runs
(128 ordinary, 44 flexible) or two (1,024 distinct), reversing order each
round. Compare to the control from the same run. Report tasks divided by
median external process wall, not a kernel-event sum. Python timeout waits
can add up to about 50 ms. Verify PTX per arm and compare the ordered task
IDs, effort and PDBQT hashes within cohort. Timing-only: not a redocking
accuracy or matched-quality benchmark.

### Coordinate reuse

26 processes, 7,864/7,864 tasks including warm-ups, no pose or effort digest
mismatch. On 1,024 inputs, median accumulated candidate processing fell
2,982.5 → 2,517.4 ms (−15.6%), but wall throughput was 37.16 → 36.94/s.
Flexible 44: 336.2 → 266.0 ms, 11.66 → 11.66/s. The 128-input control
varied from 3.97 to 11.14 s, so discard that cohort for speed conclusions.
A focused test verified distinct candidate metadata and signed-zero handling.
Do not adopt: lower accumulated host time did not yield a consistent wall gain.

### Compact suffix

26 processes, 7,864/7,864 tasks including warm-ups with matching digests.
Control → compact rates: 128 ordinary 33.72 → 33.94/s, flexible 44
11.67 → 11.75/s, 1,024 unique 37.151 → 37.215/s (+0.17%). In the last
cohort the summed snapshot CUDA intervals decreased 3,977 → 3,302 ms,
but median external wall only fell by 47 ms; one pair differed by less
than 1 ms. Overlapping intervals include stream scheduling and are not
transfer-only wall time. Do not change the public snapshot API on this evidence.

### Terminal archive and grid indexing

39 processes, 11,796/11,796 tasks including warm-ups, matching effort and pose digests. Grid PTX `b12bdb018ccffa33140efd5ebfc296a7a596f591d328b48b267fa038e8e7ab04`.

| Inputs | Control/s | Terminal prefix/s | Flat grid/s |
|---|---:|---:|---:|
|128|33.72|33.94|33.06|
|44 flexible|11.67|11.67|11.52|
|1,024|36.50|36.72|36.34|

On 1,024 inputs the prefix changed wall by +48 ms then −385 ms. The +0.60% aggregate throughput difference did not hold in both pairs; the flat grid did not improve any cohort median. Neither adopted. All four probes together covered 27,524 task executions, not distinct molecules. None implemented GPU-side clustering.
