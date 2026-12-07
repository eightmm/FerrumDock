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
