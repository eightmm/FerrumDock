# Counted CUDA replay on 1mtv, seed 44

On 2026-12-16, the first recorded proposal interval differed on 15 of 16
chains when switching between the ordinary lattice boundary and the physical
search box. Repeats within each arm matched. The separate one-off 250 → 251
proposal difference in [the earlier report](../steric_cooperative_cuda_2026-12-15/RESULTS.md)
remains unresolved.

| Projection | Evaluations | Proposals | Initial attempts | Solves | Failed solves | Truncated | Poses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lattice | 32,768 | 252 | 20 | 272 | 17 | 255 | 9 |
| Search box | 32,768 | 250 | 25 | 275 | 21 | 254 | 9 |

Both arms use the same prepared files, binary, device, 16 independent chains,
FP32 Vina and opt00. Each arm ran once without the trace and twice with it.
The two traced attempts in each arm had identical snapshots including
proposal counts, RNG states, and pose and energy digests. Each attempt
matched its own arm's control effort and three artifact hashes. All three
artifact hashes differ across arms. Timings include diagnostic I/O and are
excluded from performance comparisons.

## Where the difference first becomes visible

Each chain had a quota of 2,048 evaluations. The first completed interval
includes initialization and one proposal. The zero-based chain 0 snapshots
matched at this boundary. Chain 1 had these cumulative counters.

| Projection | Evaluations | Failed local | Accepted | Metropolis rejects | Iterations |
|---|---:|---:|---:|---:|---:|
| Lattice | 256 | 0 | 1 | 0 | 89 |
| Search box | 317 | 1 | 0 | 1 | 140 |

Chain 1 in both arms used stream increment `d75b2f6e615fc1af`.
Every proposal contributes one acceptance, one Metropolis rejection or one
local failure. The projected run's only proposal was Metropolis-rejected,
so its local failure necessarily occurred during initialization. Its
successful initial solve therefore followed one failed start. The trace
does not identify the first differing floating-point operation or line search.
Chain numbers describe output order. GPU execution can proceed in a different order.

The projected run matches the earlier 250 proposals, 275 solves and 21
failed solves. The lattice run gives 252, 272 and 17 respectively. Those
counts alone cannot identify a historical executable or its configuration.
Neither arm reproduced the extra proposal, solve and failure reported for
the other run of the earlier binary. Keep that discrepancy open.

## Reproduction and scope

The tested development tree was `f49925e5c22754644dc137536be1f59683011fd1` on
`26ab06cec4f59c664fb9dd5b959231e4ffbc445d`, including the device changes in
`bb426f77058b3f2be81326fb778d48401cdcf3fb` and the opt-in CUDA CLI integration.
The latter is a separate development change. The benchmark switch requires
that integration. This report does not imply it is available in a released
binary. See [comparison.json](comparison.json) for both configuration
identities, executable and PTX hashes, device information, terminal counts,
artifact hashes and the first observable divergence. The build used Rust
1.100.1 release on Linux x86-64 with NVIDIA driver 580.178.04. The CUDA
driver API reports 13000. Only one assigned device was used.

## Offline checks

Run `python3 -B benchmarks/results/steric_replay_cuda_2026-12-16/verify.py check`
to verify both 48-row snapshots, recompute the counter totals and locate
the first observed difference. [Lattice](lattice.jsonl) and
[projected](projected.jsonl) contain the per-interval counters, RNG and
state hashes from the first traced run of each arm. The second traces were
byte-identical. The archive omits raw manifests, pose files and stderr.
Rechecking binary identity, output hashes and within-arm replay requires
the six run directories.

## Fresh comparison

The prepared development fixture is external. Set `CASE` to its 1mtv
directory, `FD` to the release executable and `OUT` to a fresh empty
directory. Run on a single assigned CUDA device visible at ordinal 0.
The box file SHA-256 was
`bdd3daa011c1f83a4bb855367fd8fc9b4ed2b71d53b728184e5c0640b0fe68e6`.
The checker pins both FDMOL digests and the decoded box.

```bash
set -euo pipefail
for arm in lattice projected; do
    mkdir "$OUT/$arm"
    options=()
    if [[ $arm == projected ]]; then options+=(--benchmark-steric-control); fi
    for run in control first second; do
        audit=()
        if [[ $run != control ]]; then audit+=(--audit-resident-mc-work); fi
        "$FD" dock --receptor "$CASE/receptor.fdmol" --ligand "$CASE/ligand.fdmol" \
            --box-json "$CASE/box.json" --out-dir "$OUT/$arm/$run" \
            --backend cuda --optimizer opt00 --scoring vina --seed 44 \
            --exhaustiveness 16 --mc-steps 2048 --resident-mc "${options[@]}" \
            --device-ordinal 0 --search-evaluation-budget 32768 --local-evals 128 \
            --num-modes 9 "${audit[@]}" 2>"$OUT/$arm/$run.stderr"
    done
done
python3 -B benchmarks/results/steric_replay_cuda_2026-12-16/verify.py \
    "$OUT/lattice" "$OUT/projected"
```

This is a narrow check of completed, fully initialized runs that exhausted
the registered 1mtv quota. A failure, missing trace, unused quota or wrong
identity stops the comparison. Keep failed run directories for diagnosis.
This single example supplies neither panel-level accuracy nor evidence of
determinism for other inputs.
