# One-checkpoint MC restart comparison

The experiment tests whether a diverse set of earlier hard-objective minima helps
the last third of an MC run. Use four CPU FP64 Vina-grid arms and the existing
opt00 local solver. All four start from the same ordered 16 poses and keep the
same hard objective, temperature, slot budgets, proposal kernel and output
selection. The intervention occurs at the first dispatch boundary at or after
two thirds of the joint-call cap (evaluation lane) or search allowance (time
lane). The boundary can overshoot or go unreached. Record both the measured
prefix and the work remaining.

| Arm suffix | Slots 0–11 | Slots 12–13 | Slots 14–15 |
| --- | --- | --- | --- |
| `continue` (A) | Continue | Continue | Continue |
| `fresh` (B) | Continue | Fresh random start | Fresh random start |
| `energy` (C) | Continue | Lowest-energy parents | Fresh random start |
| `csa` (D) | Continue | Lowest-energy parents from the diverse bank | Fresh random start |

Both banks hold up to 16 eligible hard minima drawn from the same pre-checkpoint
MC stream, including eligible Metropolis rejections. C ranks by energy.
D uses the CSA bank's near-neighbor replacement at a fixed 2 Å cutoff.
Fixing the cutoff isolates diversity in D−C. Copying a qualified parent reuses
its measured hard energy. A fresh pose consumes a counted local solve.
Output selection has its own pool. Crystal RMSD enters only after search.

## Run and audit

From the repository root, build the benchmark and use an unused output path.

```sh
cargo build --release --locked -p fd-cli --example search_policy_bench
bench=target/release/examples/search_policy_bench
arms=mc_checkpoint_continue,mc_checkpoint_fresh,mc_checkpoint_energy,mc_checkpoint_csa
rev=$(git rev-parse HEAD)
"$bench" --complexes 3ptb --seeds 42 --repeats 2 --local-evals 32 \
  --budgets 4096 --arms "$arms" --source-revision "$rev" --output smoke.jsonl
python3 benchmarks/search_policy_comparison.py smoke.jsonl --markdown smoke.md
```

For the development comparison use the **24 development targets in the
checked-in panel v1 manifest**, seeds 42–51 and 393,216 maximum joint
evaluations. One repeat gives 960 planned runs. Measure a separate time lane
with the same targets, seeds and arms. The 2,000 ms example below uses the
earlier CPU pilot allowance. Freeze a site-specific allowance before inspecting
quality if running on different hardware. Record CPU model, affinity, compiler,
revision, command and load. Repeat timing runs under the same affinity. A
shared cap permits different actual call counts, especially at deadlines.

```sh
panel=data/local/panel_v1
python3 benchmarks/panel_v1/prepare_panel.py --verify-only \
  --manifest benchmarks/panel_v1/manifest.json --data-dir "$panel"
targets=$(python3 -c 'import json; t=json.load(open("benchmarks/panel_v1/manifest.json"))["targets"]; print(",".join(sorted(k for k,v in t.items() if v["split"]=="dev")))')
seeds=42,43,44,45,46,47,48,49,50,51
"$bench" --fixtures "$panel/targets" --complexes "$targets" --seeds "$seeds" \
  --arms "$arms" --repeats 1 --budgets 393216 --local-evals 128 --grid-threads 1 \
  --source-revision "$rev" --output dev-evals.jsonl
"$bench" --fixtures "$panel/targets" --complexes "$targets" --seeds "$seeds" \
  --arms "$arms" --repeats 1 --time-budgets-ms 2000 --time-eval-cap 4194304 \
  --local-evals 128 --grid-threads 1 --source-revision "$rev" --output dev-time.jsonl
for lane in evals time; do
  python3 benchmarks/search_policy_comparison.py "dev-$lane.jsonl" \
    --summary-json "dev-$lane-summary.json" --markdown "dev-$lane.md"
done
```

For fixed evaluations on a multi-core Linux allocation, run targets concurrently.
Every target keeps its single CPU search, grid, seeds and arm rotation. The
launcher bounds workers by the requested count and the process CPU affinity.
Give workers enough memory for one grid, candidate pool and search per active
target. The output is a single JSONL in the requested target order, published
only after every target process returns and its result stream is complete.

```sh
python3 benchmarks/panel_v1/run_checkpoint_parallel.py --benchmark "$bench" \
  --complexes "$targets" --jobs 4 --output dev-evals-parallel.jsonl -- \
  --fixtures "$panel/targets" --seeds "$seeds" --repeats 1 --budgets 393216 \
  --local-evals 128 --source-revision "$rev"
python3 benchmarks/search_policy_comparison.py dev-evals-parallel.jsonl \
  --summary-json dev-evals-parallel-summary.json --markdown dev-evals-parallel.md
```

Use the serial command for the time lane. Concurrent targets share CPU and memory
bandwidth, which can affect the amount of work finished before a deadline.
The process wall time of the parallel command measures panel throughput. The
per-arm CPU timings used for latency comparisons come from the serial run.

The four repository fixtures work for a smoke run. Panel inputs are separately
prepared and hash-bound. The manifest includes the preparation and
redistribution details. [Panel v1](panel_v1/README.md)

## Decide whether to continue

- **D−C** estimates the added value of the diversity rule. **D−B** compares
  the bank to uniform restarts. **D−A** includes the opportunity cost of
  interrupting four ongoing chains. **B−A** tests restarts themselves.
- Use direct receptor-frame Top-1 success at 2 Å as the primary endpoint and
  Top-9 as a sampling endpoint. Review retained-graph RMSD, validity, failure
  rates, post-checkpoint work, realized fresh/parent installations and elapsed
  search plus common selection. Keep failed runs in the denominator. Report
  missing interventions separately. Native retention is a secondary view.
- Average paired differences across seeds within each target, then average
  over targets. The auditor gives per-target differences and descriptive 95%
  percentile intervals from 10,000 paired target resamples (seed 42). Timing
  repeats do not increase target count. One-target smokes have no interval.
- Advance the diverse bank if D improves over the restart and energy controls
  on development targets and retains a practical quality/time benefit over A.
  If only Top-9 improves, evaluate common reranking on identical saved poses.
  If C and D are indistinguishable, the results do not support a diversity
  advantage. Freeze the selected policy and decision margins before a
  held-out comparison; record uncertainty when the panel cannot resolve it.
  A moving cutoff, short MC trajectories from CSA parents, and R2 soft slots
  each need a separate comparison.

CPU and native CUDA implementations expose different candidate pools.
Use matched initial poses and observable retention for any later GPU
qualification. A CPU search-time deadline does not measure GPU throughput.

## CPU timing and output parity

The release comparison uses Rust 1.85.1 and one logical CPU on a shared AMD
EPYC 9V74 host. All four arms use seed 42 and 128 joint evaluations per local
solve. Inputs come from `fixtures/pdb_complexes`. Repeat each before/after pair
three times, alternating the binary order. The search column is the median
across four arms and three repetitions per target. The diagnostic column times
the full-pool distinct-basin calculation after search. These measurements use
one seed to verify speed and numerical parity.

| Target | Joint-call cap per arm | Search before / after (ms) | Basin diagnostics before / after (ms) |
| --- | ---: | ---: | ---: |
| 3PTB | 32,768 | 64.6 / 61.2 | 0.82 / 0.12 |
| 1STP | 32,768 | 227.3 / 219.9 | 1.65 / 0.16 |
| 1HSG | 32,768 | 1,696.6 / 1,623.8 | 6.57 / 5.86 |
| 10GS | 32,768 | 1,051.7 / 1,045.0 | 7.45 / 1.15 |

The 16-run serial process, including setup and output, took a median **17.87 s
before and 17.54 s after**. On 3PTB at the development cap of 393,216 calls,
the four-arm process took **4.35 s before and 4.14 s after**. The old and new
binaries agree in all 60 paired runs on the auditor's deterministic outcome
signature, including work and every common/native selected candidate.

The optimized Linux launcher completed the 16-run panel in **18.33 s with one
worker and 8.24 s with four** (three repeats, shared four-CPU affinity). All six
merged artifacts passed the scientific audit and matched the serial signature.
A target keeps one worker for the duration of its search. Wall time therefore
depends on the longest target as well as the number of workers. For equal-time
quality comparisons keep the serial benchmark.

Build each runtime revision with the command above. To reproduce the selected
workload, use `--complexes 1hsg,10gs,1stp,3ptb --seeds 42 --local-evals 128
--budgets 32768 --repeats 1` with the four checkpoint arms, and a fresh output
path each time. The JSON receipt also records a production CLI check using
`dock --backend cpu --cpu-threads 1 --seed 42 --exhaustiveness 8 --mc-steps 32
--local-evals 128 --rmsd-metric symmetry` for MC and CSA. It includes binary
hashes, paired timings and deterministic signature hashes.
[CPU measurements](results/mc_checkpoint_cpu_performance.json)

For the production CLI, 3PTB CSA took 1.225 s before and 1.292 s after in
the three-repeat measurement above. Its median grid construction time was
1.157 s and 1.220 s respectively, with search at 57.6 ms and 58.6 ms.
1HSG CSA took 2.702 s and 2.683 s. The short CPU runs therefore give mixed
end-to-end timings. All 12 CLI pairs produced byte-identical PDBQT, SDF and
score TSV files and identical manifests after omitting the timing section.
