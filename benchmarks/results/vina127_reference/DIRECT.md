# Stock Vina, matched proposals and latency

The question here is whether native Rust or the resident kernel actually
beats **stock** Vina. A kernel event, a shortened probe, success on one
seed, or an improvement over an earlier Rust build cannot establish this.
Research example only (`ea330151` working tree); neither production preset
nor box acceptance changed.

## Controls

- Stock means PyPI Vina 1.2.7, `Vina(cpu=8,seed=42,verbosity=0)`, receptor
  and ligand PDBQT, `compute_vina_maps(center=...,box_size=...)`, `dock` with
  `exhaustiveness=8,n_poses=9`, then `poses(n_poses=9,energy_range=100)`.
  `OPENBLAS_NUM_THREADS=1`. Stock does **not** expose global steps per chain.
  Its Python process includes import and pose extraction; the timed `dock()`
  excludes setup and extraction. Do not substitute `max_evals` for steps.
- C++ budget control: local copy of the PyPI source, SHA-256 of sdist
  `79e5288d10207b85f20adac3dd6f4708eac761c2d8070fbad76ff997cf48e4f9`.
  [Generator](../../vina127_budget.py) exposes a positive global-step override,
  counts calls at chain end and restores the initial model between seeds.
  `0` keeps upstream's size heuristic. This is an instrumented build, not the
  unmodified wheel. It keeps local iterations, mutation, search, merge, direct
  refinement and scoring in upstream code. Seed 43 alone reproduced the
  second seed of a 3PTB 42–43 batch (eight chains × 32, counters and PDBQT).
  Full 3PTB seed 42 recovered the instrumented 3,346,509 calls and −6.190.
- Rust CPU: eight map workers and eight chain workers, `--cpp-order`.
  CUDA: FP64 warp backend with eight host grid/refinement workers. Same
  inputs, proposal count and seed policy, **not** identical evaluation counts,
  force reduction, trajectories or final box handling. See [CPU](CPU.md) and
  [CUDA](LANES.md). `--dock-only` skips the unrelated fixed-pose score and
  optimization probes. The randomized search, CPU replay of device results,
  direct refinement and strict final rejection are unchanged. Setup ends
  after constructing the host grid. Rust `dock_and_output_s` includes device
  initialization if requested, transfers, synchronization and printing.
- Local hardware Intel i5-14600KF and NVIDIA RTX PRO 6000 Blackwell Max-Q.
  Rust 1.100.1 binary `71c852c68b75f8d9fb7552e43cff0bd20d69f629b4c34caf653b2872a54e8adb`;
  GCC 13.3 budget control `73a56be3f8389ec6134887d86b64e832762a4b69591f2c9a90cdfa3c0e45d7a4`.

```sh
# External comparison only: use a verified extracted PyPI tree, Boost 1.82
# headers and the matching wheel's absolute vina.libs directory.
python3 benchmarks/vina127_budget.py "$VINA_SRC/lib" "$NEW"
(cd "$NEW" && g++ -O2 -DNDEBUG -std=c++17 -pthread -I"$BOOST" -I. -c *.cpp && \
 g++ -pthread *.o -Wl,--disable-new-dtags,-rpath,"$LIBS" "$LIBS"/*.so.* -o budget)
# arguments: fixture center[3] size[3] seed count exhaustiveness steps cpu
"$NEW/budget" fixtures/pdb_complexes/3ptb -1.8555 14.366 16.748 20 20 20 42 1 8 0 8
cargo build --release --locked --offline -p fd-cli --example vina127_reference
b=target/release/examples/vina127_reference
args=(fixtures/pdb_complexes/3ptb --chains 8 --grid-threads 8 --seed 42 --dock-only)
"$b" "${args[@]}" --cpu-workers 8 --cpp-order
"$b" "${args[@]}" --resident-cuda 0
```

## Stock full search

Single fixture, seed 42. One warm-up then median of three alternating
whole-process measurements per CPU implementation. Times in seconds.
Stock `dock()` does not include output; Rust search does. The winner RMSD
is symmetry-corrected, not the direct RMSD in earlier reports.

| input | stock wall / dock | Rust CPU wall / search | winner RMSD Å stock / CPU |
|---|---:|---:|---:|
| 3PTB | 0.675 / 0.272 | 0.326 / 0.253 | 1.133 / 1.126 |
| 1STP | 1.919 / 1.459 | 1.510 / 1.426 | 0.990 / 0.986 |
| 1HSG | 19.669 / 18.802 | 18.951 / 18.874 | 0.500 / 0.506 |
| 10GS | 10.333 / 9.629 | 8.468 / 8.380 | 5.651 / 3.496 |

Both hit 3/4 at rank one. Best-nine hits were 3/4 stock, 4/4 Rust CPU.
The small 1HSG wall difference is not evidence of a faster search loop.

### 64 independent full 3PTB searches

One timed batch per implementation, seeds 42–105, 8 chains × 13,860
proposals each. One stock Python process, new Vina object and grid per seed
(the wheel does not expose reseeding). C++ with step override disabled shares
one grid; all 7,488 ATOM and VINA RESULT lines matched the stock wheel. Rust
also shares the grid. `--seed-count 64` with no `--steps`. All completed
seeds hit at rank one. No assertions of equivalent output for Rust.

| implementation | wall s | search s | calls | completed | completed/s |
|---|---:|---:|---:|---:|---:|
| stock wheel | 34.551 | 17.431 | not exposed | 64 | 1.85 |
| C++ shared | 17.688 | 17.311 | 211350677 | 64 | 3.62 |
| Rust CPU | 16.092 | 16.009 | 210926436 | 62 | 3.85 |
| Rust GPU | 11.361 | 11.286 | 210926613 | 60 | 5.28 |

The GPU completed 1.46× as many seeds/s as the shared C++ control, not a
3× improvement in search. CPU failed seeds 81,86; GPU failed 54,63,71,104.
Both Rust batches exited nonzero. The GPU processed 512 chains in roughly
the same wall time as eight: a throughput opportunity, not low latency.

## Single-job GPU latency

One process each, full search, seed 42, nine modes returned per target.
The two larger runs overlapped a separate CPU panel, so their wall times
are not isolated. Ratios use the stock process medians above.

| target | wall s | kernel s | wall / stock | search calls | score | Top-1 / best-nine symmetry RMSD Å |
|---|---:|---:|---:|---:|---:|---:|
| 3PTB | 10.65 | 10.360 | 15.8× | 3319079 | −6.185 | 1.132 / 1.129 |
| 1STP | 45.59 | 45.337 | 23.8× | 7608824 | −8.072 | 0.329 / 0.329 |
| 1HSG | 582.936 | 582.586 | 29.6× | 15258146 | −11.574 | 0.508 / 0.508 |
| 10GS | 192.621 | 192.302 | 18.6× | 12546141 | −7.990 | 7.366 / 1.456 |

None is competitive with stock. The kernel itself dominates, not process
startup. There are only eight warps for 188 SMs and dependent line-search
trials within each chain.
No timing gain from doing more independent work can solve that latency gap.

## Matched-proposal batch control (not stock)

One process per batch, one warm-up then median of three alternating runs.
Maps shared in all three arms. 3PTB: 128 seeds starting at 42, 16 chains ×
256 proposals each. 1HSG: 32 seeds starting at 42, 64 chains × 32 proposals.
The Rust flag `--seed-count` and C++ count argument identify independent
searches. Work and rankings reproduced within each arm across all repeats.
Wall includes setup and output. Hits here and below count failures as misses.

| input | arm | calls | wall s | completed | symmetry hits Top-1/3/9 |
|---|---|---:|---:|---:|---:|
| 3PTB | C++ | 18625217 | 3.328 | 128/128 | 128/128/128 |
| 3PTB | CPU | 18686577 | 2.966 | 123/128 | 123/123/123 |
| 3PTB | GPU | 18664475 | 1.243 | 118/128 | 118/118/118 |
| 1HSG | C++ | 10303424 | 12.394 | 32/32 | 10/14/16 |
| 1HSG | CPU | 10259252 | 12.226 | 32/32 | 8/13/17 |
| 1HSG | GPU | 10239387 | 3.880 | 32/32 | 7/12/16 |

1HSG GPU wall was 3.19× faster than step-controlled C++, but Top-1 was
7 vs 10. 3PTB had failed Rust batches (one or more positive final wall
penalties). These are not full-length stock or matched-quality speedups.
Unlike [the previous direct RMSD table](LANES.md), hits here use RDKit
chiral symmetry. PDBQT uses 3-decimal coordinates; Rust prints FP64.

## PB2 protocol

Prepared `meeko_pocket_v1` subset of the final panel: 139 prepared, 169
unprepared out of 308. All 139 input conformers have at least one atom outside
the supplied box. These are valid randomized docking inputs, not fixed-pose
score probes. Use `--dock-only` for every Rust arm. Check each prepared SHA
against the manifest. The 64 atom / 16 torsion resident limits exclude eight
prepared inputs; count them in the denominator. Short probes use eight chains,
32 steps each and seed 42. The full size heuristic here is 12,390–48,825
steps per chain; do not equate short-probe accuracy to stock docking. Report
chiral RDKit symmetry RMSD ≤2 Å in the fixed receptor frame, no alignment or
PoseBusters validity. Crystal coordinates are used only after rank selection.

One process per target and arm, alternating order. Sums include setup and
failed runs; median wall across all prepared inputs. Distinct from repeated
searches on a single grid. The stock 8-chain heuristic would take 25,415,880
proposals on this subset instead of 35,584 at 32 steps.

| 8 × 32 | completed / 139 | Top-1/3/9 | wall sum s | median s | search calls |
|---|---:|---:|---:|---:|---:|
| C++ budget | 139 | 35/42/42 | 81.69 | 0.535 | 3824318 |
| CPU | 134 | 38/46/47 | 19.67 | 0.131 | 3814991 |
| GPU | 128 | 35/43/47 | 83.81 | 0.495 | 3367302 |

On the 125 common completions, summed wall times were 68.94/16.81/77.75 s
and Top-1/9 hits 32/39, 38/47, 32/44. Median setup on these targets was
0.483/0.101/0.099 s; median search including output 0.022/0.026/0.423 s.
The CPU wall advantage is largely setup, not a faster MC loop. GPU failed
8 shape checks and 3 strict final box checks; CPU failed 5 box checks. Each
box failure involved just one of nine modes and a zero-penalty winner, not
a license to ignore the rejected tail or change the reporting formula.

Paired bootstrap on all 139 targets (10,000 resamples, Python `Random(42)`,
sorted target IDs, 250th and 9750th order statistics), percentage-point
differences vs step-controlled C++: CPU Top-1 +2.16 [−5.04, 9.35], Top-9
+3.60 [−4.32, 11.51]; GPU Top-1 0.00 [−5.76, 5.76], Top-9 +3.60
[−2.88, 10.07]. No demonstrated accuracy advantage. The panel was used
in development and is not a blind holdout.

### Full PB2 CPU comparison, unmodified wheel

Same 139 inputs, seed 42, eight CPU workers, full ligand-size schedule,
nine modes, energy range 100, one process each in alternating order. The
larger single-job GPU measurements ran concurrently for part of this test.
These are not the historical one-thread results with three timeouts.

| arm | completed | Top-1/3/9 hits | median wall s | wall sum s |
|---|---:|---:|---:|---:|
| PyPI 1.2.7 | 139 | 79/100/112 | 3.257 | 892.47 |
| Rust CPU audit | 136 | 74/96/106 | 2.590 | 667.01 |

On the 136 common completions Top-1/9 were 76/109 vs 74/106. Total Rust
search calls 1,234,528,101; actual stock calls unavailable. One positive
wall penalty among nine modes, not the winner, failed each of 7LZD_YHY,
7V43_C4O and 8AEM_LVF. With all failures included, paired bootstrap as above:
Top-1 −3.60 pp [−8.63, 0.72], Top-9 −4.32 [−9.35, 0.72]. Lower aggregate
latency does not establish quality equivalence. Full-panel GPU not measured.

### Paired Top-1 diagnosis (same full CPU runs)

71 both hit, 8 wheel only, 3 audit only, 57 neither. Of the eight:

- Three rejected banks were replayed diagnostically with identical Work
  counters. Top-1 symmetry RMSD was 0.612/0.488/0.487 Å for 7LZD_YHY,
  7V43_C4O and 8AEM_LVF. Only rank nine had a positive penalty; maximum
  heavy-axis excursions were 1.17325e−4, 1.38726e−5 and 2.66764e−7 Å.
  Upstream's 1e−4 Å `within` controls refinement retries, not whole-bank
  rejection. These are not reclassified as successes.
- 6YT6_PKE and 7R9N_F97 retained hits at ranks 4 and 2 (1.667 and 1.360 Å).
- 7C0U_FGO, 7T0D_FPP and 8DP2_UMA had best-nine RMSD 4.064, 8.040 and
  2.189 Å. Pre-merge vs refinement losses cannot be inferred from final poses.

For the five completed misses, reranking the fixed nine via PyPI 1.2.7
`score(unbound_energy=0.0)` at PDBQT precision kept the Rust winner in
all five. This does not test search gradients or missing candidates.

### Different receptors in the same GPU launch

Sort supported inputs by atoms × (1 + torsions), then map size and ID;
pack up to 16 fixtures and 64 Mi uncompressed lattice values per process via
`--also`. Nine batches, 131 inputs, 128 completions. Three processes failed
one task each, and all 131 printed counters and rankings (including missing
rankings) matched solo. GPU total 20.839 s (6.071 s kernel) vs 81.652 s solo
on exactly those 131, 3.92× faster. The corresponding solo C++ and Rust CPU
sums were 72.315 and 17.717 s. GPU batching still lost to Rust CPU on these
short searches. Excludes the eight unsupported shapes from all timings here.
