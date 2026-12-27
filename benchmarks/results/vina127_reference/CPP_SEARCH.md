# CPU Vina 1.2.7 search arithmetic audit

`ea330151` working tree; release example SHA-256
`acb3e982fd768272de5f4b431bf2218b13c7a7e397ca3486a6e61578d293a5a8`.
Linux x86-64, Rust 1.100.1, CPU FP64. This is a separate **opt-in** audit,
not a change to analytic scoring, `--cpp-order`, the default reference,
production `dock`/`screen` or CUDA. See [stream protocol](STREAM.md),
[stock comparison](DIRECT.md) and [box policy](FINALIZE.md).

```sh
cargo build --release --locked --offline -p fd-cli --example vina127_reference
b=target/release/examples/vina127_reference
python3 benchmarks/vina127_reference.py --binary "$b" --cpp-search
p=fixtures/pdb_complexes/3ptb
"$b" "$p" --cpp-search --vina-finalize --seed 42 --chains 8 --steps 16 \
  --grid-threads 8 --trace-prefix 2>rust.trace
python3 benchmarks/vina127_trace.py compare --require-prefix cpp.trace rust.trace
"$b" "$p" --cpp-search --vina-finalize --seed 42 --chains 8 \
  --grid-threads 8 --cpu-workers 8 --dock-only
```

The first Python command requires the external comparator environment;
`cpp.trace` is the instrumented single-worker C++ trace, not wheel output.
`--cpp-search` is mutually exclusive with CUDA and `--cpp-order`.
`--vina-finalize` remains independent. Use the latter for docking comparisons.

## Arithmetic that changed the trajectory

- Form the optimal distance by adding both XS radii first. For each Gaussian
  use `r − (optimal + offset)`, not `(r − optimal) − offset`. This changes
  rounding without changing weights or adding new terms.
- For evaluation traverse the enclosing rigid body before descendants and
  insert the immobile endpoint after its parent. Remap private site and pair
  iteration and heavy RMSD/gyration sums, not the external atom order.
- During search and direct refinement keep the upstream absolute root origin;
  avoid a pivot subtraction and re-addition after each BFGS trial. Public poses
  and observer translations remain relative to the kinematic pivot.
- Use the earlier `--cpp-order` frame, grid, quaternion and Hessian arithmetic.
  Each worker shares immutable traversal data; start and merge order stay fixed.

In an isolated instrumented GCC 13.3 `cache::populate`, record `affinities[j]`
as doubles at each assignment to the requested channel, converting x/y/z/site
iteration to ascending XS channel, z, y, x storage. With both distance fixes,
3,974,850 active map values on these four fixtures agreed exactly with the
Rust diagnostic. The 3PTB regression hashes four channels `[0,1,3,5]` in
little-endian f64 order. These are platform-specific results, not a portable
bitwise guarantee. The maximum observed pre-fix map error was only 1.78e−14.

## Independent checks

Seed 42, 8 chains, 16 proposals per prefix. At pose delta <1e−5 and equal
cumulative calls, 46/512 Hunt matches with `--cpp-order` became 502/512
with table, origin and site/pair ordering, then 512/512 after also ordering
the heavy sums. The integrated stricter check matches stage, exact cumulative
calls and energy for every init/trial/hunt/conditional save, with pose delta
≤1e−12 after quaternion sign and torsion wrap equivalence. The four targets
matched 1,429 events (max 1.78e−15). Seeds 7 and 314159 on 3PTB matched a
further 726 events. The earlier `--cpp-order` 3PTB trace fails this check.

Full schedule, seed 42, eight independent chains, separate CPU comparisons:

| target | instrumented C++ and Rust search calls | wheel ranks matched | atom records matched |
|---|---:|---:|---:|
| 3PTB | 3,346,509 | 9/9 | 108/108 |
| 1STP | 7,303,637 | 9/9 | 171/171 |
| 1HSG | 15,701,361 | 9/9 | 441/441 |
| 10GS | 12,511,410 | 9/9 | 351/351 |

Sum 38,862,917 search evaluations. Compare all atom serials without fitting
or symmetry swaps, in rank order against unmodified PyPI 1.2.7 PDBQT. Maximum
absolute axis error 0.000499935 Å and score error 0.00047363 kcal/mol, both
within the half-unit of three-decimal output. Fixed score, map and optimize
terms separately matched 36/36 at three decimals. Matching counts, sampled
prefixes and final ranks do **not** prove equality of every intervening step.

3PTB full search seeds 42–105: all 64 per-seed search counts matched the
[shared-grid C++ comparator](DIRECT.md), 211,350,677 calls. All 576 scores
and 6,912 atom records matched serialized precision. These are independent
seeds of one ligand, not 64 distinct ligands. Other panel runs overlapped;
do not use the concurrent wall times to claim a speedup.

## Strict CPU follow-up (2026-12-27)

On the same frozen seed-42 panel (eight chains, full search, `--cpp-search
--vina-finalize --grid-threads 8 --cpu-workers 8 --dock-only`), lower-plus-span
endpoints and per-axis inverse steps (`24aaf6d3`) increased all-rank matches
from 89 to 107. Ordering sibling torsions stably by attachment atom and moving
whole subtrees (`67b6d019`) reached **137/139**, 1,232 matching ranks, no lost
baseline matches. Both changes are confined to strict reference use and were
integrated as `fd19f443` and `dbc0c390`. `full139-order1` completed all 139
but exited 3: `5SB2_1K2` and `7VBU_6I4` still differ at rank one. Both have
pair exclusions differing from the upstream topology probe. Matching serialized
ranks alone does not prove identical internal trajectories or effort.

### Three-membered ring exclusions

`full139-combined1` repeated the full schedule with one additional strict-only
scoring mask: omit the uniquely longest edge in a covalent triangle when
checking whether a variable 1–4 pair remains excluded. Preserve ties and
never change the chemical graph, typing, or production exclusions. Only the
two previously mismatched targets changed output hashes vs `full139-integrated1`.
All 139 counts and 1,250 emitted ranks matched the archived wheel at the fixed
serialization limits. Rust recorded 25,415,880 proposals, 1,237,801,853 search
calls and 57,850 refinement calls. This is a frozen-panel result, not a proof
of general bond inference, bitwise trajectories or production parity.

## Full PB2 pocket comparison

Same 139/308 prepared pocket inputs and seed 42 settings as [DIRECT](DIRECT.md).
Both completed 139/139. Symmetry RMSD ≤2 Å, not joint PoseBusters validity:

| arm | Top-1 | Top-3 | Top-9 |
|---|---:|---:|---:|
| stock wheel | 79 | 100 | 112 |
| cpp-order + vina-finalize | 77 | 99 | 109 |
| cpp-search + vina-finalize | 81 | 101 | 110 |

Relative to stock, Top-1 gained 6YYO_Q1K and 7F5D_EUO without losses;
Top-3 gained 6YYO_Q1K. Top-9 gained 7LT0_ONJ and lost 7VKZ_NOJ,
7WCF_ACP and 8G6P_API. Paired target bootstrap (seed 42, 10,000 draws),
95% intervals for percentage point differences: Top-1 [0, +3.60], Top-3
[0, +2.16], Top-9 [−4.32, +1.44]. No superiority or equivalence claim.

Only 89/139 targets matched every output rank and count. 801 ranks matched
both affinity and every atom axis at wheel PDBQT precision; stock emitted
1,250 ranks, Rust 1,249. Investigate the remaining 50 targets before promotion.
Rust recorded 1,237,813,398 search calls and 782.28 s summed wall (median
2.912 s), overlapping other workloads. Do not infer isolated throughput.
