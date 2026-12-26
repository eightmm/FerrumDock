# Vina 1.2.7 CPU: reuse vs arithmetic changes

Research example, Linux x86_64, Rust 1.100.1, working tree based on `ea330151`.
No change to the product `dock` preset or to the CUDA kernels. See
[stream setup and instrumented C++](STREAM.md) and [worker baseline](WARP.md).

```sh
cargo build -p fd-cli --release --locked --offline --example vina127_reference
b=target/release/examples/vina127_reference
$b fixtures/pdb_complexes/3ptb --seed 42 --chains 8 --grid-threads 8 --cpu-workers 8
$b fixtures/pdb_complexes/3ptb --seed 42 --chains 8 --grid-threads 8 --steps 32 --cpp-order --trace-prefix 2>rust.trace
python3 benchmarks/vina127_trace.py compare cpp.trace rust.trace
# In the optional chemistry environment, repeat with --cpp-order or --cuda-device 0
python3 benchmarks/vina127_reference.py --binary "$b"
```

## Unchanged numerical policy

Reuse trial pose, coordinate, atomic force and derivative buffers, allocate
BFGS vectors with the matrix, skip first identity multiply and unused last
update. Pre-resolve intra pair atom indices and tables, preserving order,
and accumulate consecutive rows locally. No reduced limits or precision.

| fixture | Rust before s | Rust after s | Rust calls | PyPI process s | PyPI setup + dock s | PyPI dock s |
|---|---:|---:|---:|---:|---:|---:|
| 3PTB | 0.518 | 0.490 | 3275060 | 0.692 | 0.623 | 0.282 |
| 1STP | 2.544 | 2.578 | 7512104 | 1.960 | 1.892 | 1.501 |
| 1HSG | 42.535 | 31.267 | 19490342 | 20.658 | 20.570 | 19.790 |
| 10GS | 14.001 | 13.636 | 12597343 | 10.264 | 10.177 | 9.545 |

Eight chains/workers, seed 42, nine modes, full heuristic. Rust process wall
includes maps, score and optimize probes, search, finalization and output.
After one warm-up: before median of three; after midpoint of two measured
runs. 10GS ran in 11.862 and 15.409 s; concurrent checks overlapped the
last run. Do not infer an improvement on 10GS or 1STP from this table.
12/12 after runs matched archived Rust stdout bytewise excluding only the
worker-count line (including printed coordinates, scores and all work counts).
This checks the output precision, not raw FP64 memory. The 42,874,849 Rust
search calls differ from 38,862,917 in instrumented C++; proposal counts
match, trajectories and quality are not equivalent.

PyPI Vina 1.2.7, `cpu=8`, `exhaustiveness=8`, `n_poses=9`, same PDBQT and
box, `OPENBLAS_NUM_THREADS=1`. One warm-up then one observation except 3PTB
(median of three). Process includes Python startup and extracting poses;
setup + dock starts before Vina construction and ends at `dock()` return.
Neither column measures a matched-work speedup.

Alternating shortened runs (one warm-up pair, three measured pairs, eight
workers), steps per chain 3072/1024/256/512 respectively: medians
0.1792→0.1733, 0.2188→0.2085, 0.5195→0.4633, 0.4048→0.3629 s. All 32
outputs matched within fixture. A separate reuse-only pilot without local
row accumulation took 0.487/2.360/31.286/11.952 s full (one run each);
no independent gain established for row grouping.

Before SHA-256 `148ab1058b3a2d02fac0b65c2c2201df7a397ba914d389497d84d3eac4ed4fa4`;
after `3d96bdc7ae88ee2acb9b1583500d806a937baf305949bec28905fa2bcfd3569f`.
The latter preceded extra rejection guards for malformed branch ownership
and CPU audit starts sent to the resident API.

## Separate CPU-only arithmetic audit

`--cpp-order` changes trajectories. It uses parent-relative frame matrices,
child force/torque reduction, upstream angle reduction and quaternion
rounding, corner-first interpolation, per-site wall accumulation and the
upper-triangular BFGS update in terms of direction and step length. This is
not a replacement for the existing CPU or GPU arithmetic.

Seed 42, 32 chains across the four targets, instrumented upstream: first
Hunt pose within 1e-5 (root, quaternion modulo sign, wrapped torsions)
27→30; pose **and** same calls 13→21 (6/4/1/2 → 7/7/4/3). With only frame,
map and increment changes, the count was still 13. For 3PTB chain zero the
combined change recovers 36 calls and 54.73157419941198 instead of 47 calls
and 42.3300421616. No chain maintained pose and call agreement through all
16 observed Hunts. Even a matching first solve can be a rollback. Absolute
anchor round trips, ordering of atoms and pairs, map and table generation,
mutation radii and final box acceptance still need independent checks.

Full `--cpp-order`, eight workers and grid threads, seed 42. Direct RMSD
uses retained heavy-atom serials in the original receptor frame, not
symmetry correction or PoseBusters. Nine modes each, no box penalty.

| fixture | search calls | Top-1 affinity | Top-1 / best-nine RMSD Å | median wall s (range) |
|---|---:|---:|---:|---:|
| 3PTB | 3316805 | -6.194 | 1.126 / 1.126 | 0.336 (0.333–0.340) |
| 1STP | 7590290 | -8.062 | 0.986 / 0.986 | 1.602 (1.529–1.708) |
| 1HSG | 15568740 | -11.576 | 0.506 / 0.506 | 21.263 (19.717–21.448) |
| 10GS | 12549728 | -7.330 | 3.496 / 1.587 | 8.719 (8.641–9.203) |

Three additional whole processes per fixture using the same frozen after
binary. All 12 stdout streams matched their respective initial audit run
byte for byte, not the default Rust or upstream trajectories. The upstream
1HSG observation lies inside the measured Rust range.

39,025,563 calls in aggregate (+0.42% vs upstream) does not imply equal
work per target. In particular, 1HSG now performs about 20% fewer calls than
the earlier Rust path, without changing its 251,160 proposals. For 10GS the
upstream winner scored -7.566 and none of its nine modes hit 2 Å; the audit
is not an exact reproduction even when its best-nine RMSD is lower.

The guarded build `ef23f80d27f0e6e435b6648d440ae44cbb3c019038f5bedadc8586c94e627a6b`
passed 36/36 PyPI three-decimal score probes separately for default CPU,
CPU audit and CUDA-map hybrid. On additional 3PTB seeds 7 and 314159 the
CPU audit matched first Hunt pose and calls on 8/8 chains each. This does
not establish full search parity or change the strict box rule.
