# Cooperative Vina 1.2.7 GPU search experiments

Working tree based on `ea330151`, research example only. Production presets
and the Vina reference's default `warp32` mapping are unchanged. See
[stock and CPU baselines](DIRECT.md) and [previous warp implementation](LANES.md).

```sh
cargo build --locked --offline -p fd-cli --release --example vina127_reference
b=target/release/examples/vina127_reference
for m in warp32 pairs256 trials64 combo192; do
  "$b" fixtures/pdb_complexes/1hsg --chains 8 --seed 42 --steps 32 --dock-only \
    --grid-threads 8 --resident-cuda 0 --mapping "$m"
done
# Omit --steps for full search. --mixed-maps rounds only map storage to FP32.
cargo test --locked --offline -p fd-cli --example vina127_reference -- \
  --include-ignored --test-threads=1
```

## What changed

All policies use one block per chain, a single MT stream and one BFGS
controller. They do not increase the number of proposals per chain. The
host still builds the lattice, initializes starts, validates the first Hunt
and saved banks, merges results, refines and scores. The GPU remains in a
single long launch; no mid-launch cancellation or CPU fallback.

| mapping | threads | trial evaluations | force evaluation |
|---|---:|---|---|
| `warp32` | 32 | serial | one warp, atom adjacency in input order |
| `pairs256` | 256 | serial | one grid warp and seven disjoint neighbor stripes |
| `trials64` | 64 | two Armijo scales at a time | one warp for each trial |
| `combo192` | 192 | two Armijo scales at a time | one grid warp and two neighbor stripes per trial |

Stripes gather endpoint forces independently, count pair energy once at the
lower atom index and reduce partial contributions in fixed warp order. This
changes floating-point order and can change trajectories. Trial groups have
distinct geometry/force scratch. Block commands communicate when to stop,
retry or save; all helpers participate in the required barriers, including
when a second scale is not needed for the initial evaluation. Warp zero
alone owns acceptance, the inverse Hessian, the RNG and bank publication.

Speculation tries α and α/2 concurrently, always taking the first passing
scale in serial order. It keeps the ten-scale limit and the upstream failed
last-trial update convention. This is **not** an equal-evaluation optimization.
For each chain the driver checks `physical = completed + saves + 2*speculative`
for the speculative variants; `unused ≤ speculative`. `search_calls` includes
discarded work; `consumed = physical − unused`. `unused` is the count of
second trials for which the first was sufficient. Mixed precision is opt-in,
not a different optimizer. No tolerance changes, no new stock parity claim.

## Build and resource limits

Host Rust 1.100.1, device Rust 1.99.1, cuda-oxide `32b93c1`, pinned CUDA
12.9.1 libdevice, standard builder flags, PTX 7.0 sm_75. Six pointers and a
u32 count as before, but both entry points now require the extended `Bank`
layout. Original device MC entry points and their bank layouts are unrelated.

- Source `758f6f6e521f5893410be6d58e0dae7f45eabad83861755074184f749276c2da`
- PTX `ef841c4b9d17f008a6f644a1b2c83906ad2fcc12dadba3e49616bec01df148e9`
- Manifest `c918845dc34b1df3a25e830b51a48a39b035c2168a3cc5a581c674350f31491d`

NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 188 SMs, driver
580.178.04. Driver-reported limits, **not measured utilization**:

| mapping | registers/thread | local B/thread | shared B/block | blocks/SM max | warp occupancy ceiling |
|---|---:|---:|---:|---:|---:|
| warp32 | 194 | 520 | 24032 | 4 | 8.33% |
| pairs256 | 254 | 376 | 42736 | 1 | 16.67% |
| trials64 | 254 | 376 | 42736 | 2 | 8.33% |
| combo192 | 254 | 376 | 42736 | 1 | 12.50% |

Separate secondary buffers avoid reducing the warp32 active-block ceiling
from four to three. Eight chains still use at most eight SMs at once, not
all 188. Increasing per-chain parallelism cannot by itself fix low device
utilization, and each accepted BFGS step still depends on the previous one.

## Verification

A separate same-host offline regeneration matched the PTX and manifest
byte for byte. Formatting, workspace Clippy with warnings denied, release
build and CLI status/help passed. The workspace plus selected examples
excluding ignored tests recorded 1,133 passed, 0 failed and 89 ignored.
These figures do not include the device-only qualification. Both ignored live
example tests subsequently passed, including mixed/batched identity, CPU
replay and equality of trial-only banks and consumed counts to warp32 on
the 3PTB/1STP test workload.

## Full single-target measurements

Binary `f7b35d09884a563bcdec95b04eee337140c4990defe718d54e69465156566020`.
One full FP64 `combo192` run per fixture, strict finalization, seed 42,
eight chains and eight grid threads, after the short four-repeat sweep.
Wall includes startup, validated CPU finalization and output. Event spans
the search launch only. See [DIRECT](DIRECT.md) for the separate stock
process medians; no repeated full timing claim.

| target | wall s | event s | physical | speculative | discarded | Top-1 / best-nine symmetry Å |
|---|---:|---:|---:|---:|---:|---:|
| 3PTB | 8.05 | 7.79 | 4250259 | 2069505 | 1010909 | 1.133 / 1.130 |
| 1STP | 23.74 | 23.47 | 9060901 | 4450813 | 1529200 | 0.984 / 0.984 |
| 1HSG | 169.07 | 168.77 | 19573542 | 9660786 | 4645476 | 0.414 / 0.414 |
| 10GS | 97.57 | 97.29 | 16729756 | 8234873 | 4263029 | 6.238 / 1.421 |

Faster than the prior GPU run but still slower than stock CPU. Neither
reduction order nor work is identical to the previous warp. No promotion.

A subsequent isolated 8 × 32 pilot specialized the cooperative entry for
constant block widths, then tested two-neighbor loop unrolling. Same GPU,
one warmup and three timed repeats per condition. Median 1HSG combo event
500.11 → 488.60 → 478.56 ms; 10GS 311.47 → 305.54 → 307.54 ms. 1HSG pairs
616.13 → 576.76 → 606.02 ms. Unrolling was not uniformly better. Isolated
PTX `46b85f60ff717dcf0f8092b189f54936097d89cc69dff0dcef441ad7527fbaec`
then `0f41d72cfb821ea7e14461daef9f914939188a8f9e6afdf1f709c00bee1b63f7`;
combo registers 248/238, local 520 B, shared 42736 B, one block/SM. Neither
replaced the bundle. No end-to-end or full-search speed claim.
