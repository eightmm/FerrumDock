# Wide resident searches, 2026-12-19

Exploratory single-GPU measurements, not product defaults. Base `ea330151`
plus local changes. RTX PRO 6000 Blackwell Max-Q (188 SM), driver 580.178.04,
host Rust 1.100.1; same device Rust 1.99.1, cuda-oxide, libdevice and build
flags as [LATENCY](LATENCY.md). Seeds 42–44, one process per fixture, policy
and seed, shuffled policy order within seed. All runs included. Times include
setup and publication, but not external RMSD evaluation. Shared workstation;
not a controlled saturation or end-to-end library screening study.

## Matched nominal proposals

`fixtures/pdb_complexes/{3ptb,1stp,10gs,1hsg}`, supplied box, seed, 9 modes,
100 kcal/mol range. Each arm completed 12/12. FerrumDock uses the research
example, not product `dock`. Width changes both the population of initial
poses and the number of sequential mutations per chain. No common-prefix
or equality claim across widths. Uni-Dock 1.2.0 `--gpu_batch` with **one**
ligand per invocation, `--search_mode balance --scoring vina`, binary
`481275b0593dba25fc2d8ea712ba2f1c75603e29d514d467fa5e6bfae03d50ff`.
[Mode settings](https://github.com/dptech-corp/Uni-Dock/blob/1.2.0/unidock/src/main/main.cpp#L645-L660).
Search caps are 15,360 proposals, not matched energy evaluations. Top-k
means any RDKit chiral symmetry RMSD ≤2 Å in the first k, no alignment,
not PoseBusters validity. Do not infer general superiority from four fixtures.

| width × depth | 3PTB | 1STP | 10GS | 1HSG | sum s | search calls | Top-1/9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 × 120 | .374 | .700 | 3.220 | 4.372 | 26.620 | 13,747,452 | 8/9 |
| 384 × 40 | .290 | .436 | 1.691 | 2.204 | 13.595 | 18,302,924 | 10/10 |
| 512 × 30 | .257 | .396 | 1.375 | 1.688 | 11.215 | 19,542,492 | 10/10 |
| 1024 × 15 | .267 | .352 | .911 | 1.204 | 8.267 | 22,084,731 | 9/9 |
| Uni-Dock 384 × 40 | .808 | .932 | 1.941 | 2.782 | 19.555 | unavailable | 7/9 |

Per-target entries are medians across seeds in seconds. 10GS lost its seed-42
hit at width 1024. Uni-Dock's internal GPU time was lower at width 384 on
all four targets (different timing boundaries); wall advantage here is not
kernel superiority. No full-schedule CPU comparison at this shorter budget.

```sh
cargo build --release --offline --locked -p fd-cli --example vina127_reference
b=target/release/examples/vina127_reference
for n in 128 384 512 1024; do
  "$b" fixtures/pdb_complexes/3ptb --seed 42 --resident-cuda 0 --mapping warp32 \
    --grid-threads 8 --dock-only --vina-finalize --chains "$n" --steps $((15360/n))
done
```

## CPU policy control

The same final executable and inputs, `--cpp-search --cpu-workers 8` instead
of CUDA, reached 10/11 Top-1/9 at 384 × 40 (18,320,990 calls; 13.338 s total)
and 9/10 at 1024 × 15 (22,113,068 calls; 15.893 s total). Per-target median
wall s in table order: .106/.314/1.432/2.484 and .130/.358/1.734/3.030.
Separate pass with other testing on the host, not paired wall-time evidence.
Wider schedules were not faster on CPU. Small singles remain CPU-favorable;
these are not the full-size upstream heuristic.

## Native FP32 control

Separate pass with product `dock --backend cuda --resident-mc --search-strategy mc
--optimizer opt00 --scoring vina --local-evals 128 --num-modes 9`, matching
`--exhaustiveness` × `--mc-steps` **ceilings**. This is a different analytic
objective, MC policy and finalizer, not an FP32 version of the reference.
All 24 processes completed. Totals from native manifests:

| width × depth | 3PTB | 1STP | 10GS | 1HSG | sum s | proposals / 184,320 | evaluations | Top-1/9 of 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 × 40 | .465 | .725 | 1.112 | 1.372 | 11.269 | 182,080 | 23,487,524 | 9/11 |
| 1024 × 15 | .442 | .512 | 1.020 | 1.323 | 10.118 | 181,890 | 24,507,003 | 9/12 |

The native solver reported 180,026 truncated and 8,397 failed local solves
out of 188,423 at width 384; 186,430 truncated and 12,513 failed out of
198,943 at 1024. Terminal task success is not local convergence. Investigate
termination codes before increasing width further. Native binary SHA-256
`4f9bbcafc028c6d5f51b3d70bf350d5769ede56d066f58f9e66096c51143587c`.

## Native panel comparison

The following is a separate single-ligand execution study, not the reference
kernel or a multi-ligand throughput comparison. Prepared `panel_v2`, seed 42,
individual subprocesses, all targets, default single-ligand benchmark output
settings. One pass per arm in arm order, sharing the GPU lock. Concurrent
host activity and changing clocks can influence times. RDKit emitted warnings
but every development row used `rdkit_chiral_substruct`. Report direct and
symmetry Top-1/Top-9 counts separately, each at 2 Å. No PB-valid evaluation.

```sh
python benchmarks/run_external_panel.py --manifest benchmarks/panel_v2/manifest.json \
  --targets-dir data/local/panel_v2/targets --split dev --seeds 42 \
  --ferrumdock "$fd" --unidock "$ud" \
  --arms fd_cuda_rmc_384x40,fd_cuda_rmc_1024x15,unidock_gpu_balance \
  --out-jsonl dev.jsonl --summary-json dev.json --summary-md dev.md
```

| development arm | completed | direct 1/9 | symmetry 1/9 | wall sum / median s | calls |
|---|---:|---:|---:|---:|---:|
| native 384 × 40 | 82/82 | 48/68 | 51/70 | 84.524 / .981 | 160,146,135 |
| native 1024 × 15 | 82/82 | 48/66 | 52/68 | 63.500 / .720 | 167,372,736 |
| Uni-Dock balance | 82/82 | 45/59 | 47/62 | 129.093 / 1.446 | unknown |

Native minus Uni-Dock, paired bootstrap on targets (10,000 draws, seed 42),
percentage points: 384 Top-1 +4.88 [−3.66, 13.41], Top-9 +9.76 [2.44, 18.29];
1024 Top-1 +6.10 [−2.44, 14.63], Top-9 +7.32 [0, 15.85]. Exploratory,
no adjustment for multiple arms. On the 16 targets with ≥13 torsions,
symmetry 1/9 counts were 3/10, 5/8 and 3/8 respectively. Native completed
1,238,320 and 1,238,610 proposals out of 1,259,520; neither engine's
nominal schedule guarantees equal work. Keep the historical split; past use
of this panel means it is not a blind test.

### Separate 39-target split

Repeat with `--split held_out` and fresh output paths. Same binary, seed
and policies. All 117 records used RDKit chiral symmetry. These targets
were used in older studies, so this is not a new blind validation.

| arm | completed | direct 1/9 | symmetry 1/9 | wall sum / median s | calls |
|---|---:|---:|---:|---:|---:|
| native 384 × 40 | 39/39 | 24/33 | 25/33 | 41.449 / 1.025 | 75,782,768 |
| native 1024 × 15 | 39/39 | 25/34 | 27/35 | 30.742 / .731 | 79,199,639 |
| Uni-Dock balance | 39/39 | 24/29 | 27/32 | 60.282 / 1.335 | unknown |

At 1024 × 15 the total-wall ratio was 1.96×, but the paired symmetry
Top-1 difference was 0 pp [−12.82, 12.82] and Top-9 +7.69 [−5.13, 20.51].
Across the disjoint 82+39 sets, 1024 × 15 reached 79/103 vs 74/94 hits
for Uni-Dock, taking 94.241 vs 189.375 summed process seconds. This is one
seed, not an equivalence test or evidence for high-throughput screening.

## Archive experiment

The first sweep used executable `23e8fd3e925a3eb5c3f85b07bcd6770578f828f57d9d07faf5a2dfe6b6c4d626`
with [previous PTX](LATENCY.md). The new `--best-only` policy shortens the
chain archive to one and skips Save unless Hunt appears better. Keep the
minimum **after** Save, not necessarily the latest pose. This changes MC
state and future work. All retained minima still undergo independent FP64
replay, ordinary merge, direct refinement and final scoring. Bank allocation
is unchanged. Reference mode replayed all 24 width-384/1024 printed rank,
work, validation and finalization records exactly across builds.

| width | archive | calls | Save solves | rows | sum s | Top-1/9 of 12 |
|---|---|---:|---:|---:|---:|---:|
| 384 | reference | 18,302,924 | 107,534 | 35,072 | 13.572 | 10/10 |
| 384 | one | 16,562,903 | 65,543 | 4,608 | 13.384 | 9/10 |
| 1024 | reference | 22,084,731 | 132,226 | 60,553 | 8.268 | 9/9 |
| 1024 | one | 20,669,406 | 96,158 | 12,288 | 7.968 | 9/9 |

Driver profile (registers/local bytes/shared bytes): warp32 212/808/10208,
cooperative entry 236/952/28912. Block ceilings for warp32/trials64/combo192
were 8/3/1 per SM. Fresh offline PTX and manifest matched byte for byte.

Separate passes, not interleaved; do not interpret small time differences as
stable gains. The 384-wide one-pose experiment lost the 10GS seed-42 Top-1
hit. Leave reference retention enabled. No automatic policy selection.

- Executable `14b251ac4a886440c86a388afee45061bc8e71a9db43737b202da443b9a5cdfa`
- Source `109e2caa81c657818e24aae347c93051bdc44c52717993b78f8248786bfc1147`
- PTX `745c1d0da22b1c132fcfabb50b58e187ec53af29921265a8690378dcf8038bfc`
- Manifest `3af8405d5fc8479bf76d1edaaeed433c81b2e1d52b2075bbed40b91f45d5e214`
